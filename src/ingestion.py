"""Document loading, chunking, embedding, and FAISS indexing."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LINE_END_KEY,
    LINE_START_KEY,
    PAGE_KEY,
    SOURCE_KEY,
    TEXT_CONTENT_KEY,
    VECTORSTORE_DIR,
    VECTORSTORE_INDEX_NAME,
)


def load_document(file: BinaryIO, filename: str) -> list[Document]:
    """Load a PDF or text document into LangChain documents.

    Args:
        file: File-like object from Streamlit's uploader.
        filename: Original uploaded file name.

    Returns:
        Loaded LangChain documents with source metadata.

    Raises:
        ValueError: If the file is empty or has an unsupported extension.
    """
    suffix = Path(filename).suffix.lower()
    content = file.read()

    if not content:
        raise ValueError("Uploaded file is empty.")

    if suffix == ".txt":
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError("Uploaded text file is empty.")
        return _load_text_document(text=text, filename=filename)

    if suffix == ".pdf":
        return _load_pdf_document(content=content, filename=filename)

    raise ValueError("Unsupported file type. Upload a PDF or .txt file.")


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split loaded documents into overlapping chunks.

    Args:
        documents: Loaded LangChain documents.

    Returns:
        Chunked documents ready for embedding.

    Raises:
        ValueError: If no chunkable content is found.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    non_empty_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]

    if not non_empty_chunks:
        raise ValueError("No readable text could be extracted from the document.")

    for chunk in non_empty_chunks:
        _apply_text_line_range(chunk)

    return non_empty_chunks


def build_or_update_vectorstore(chunks: list[Document]) -> FAISS:
    """Create or update the persisted FAISS vector store.

    Args:
        chunks: Chunked documents to embed and index.

    Returns:
        Updated FAISS vector store.

    Raises:
        ValueError: If no chunks are supplied.
    """
    if not chunks:
        raise ValueError("Cannot build a vector store without chunks.")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    if _vectorstore_exists():
        vectorstore = FAISS.load_local(
            folder_path=str(VECTORSTORE_DIR),
            embeddings=embeddings,
            index_name=VECTORSTORE_INDEX_NAME,
            allow_dangerous_deserialization=True,
        )
        vectorstore.add_documents(chunks)
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)

    save_vectorstore(vectorstore)
    return vectorstore


def load_vectorstore() -> FAISS | None:
    """Load the persisted FAISS vector store if it exists.

    Args:
        None.

    Returns:
        A FAISS vector store, or None when no persisted index is present.

    Raises:
        None.
    """
    if not _vectorstore_exists():
        return None

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.load_local(
        folder_path=str(VECTORSTORE_DIR),
        embeddings=embeddings,
        index_name=VECTORSTORE_INDEX_NAME,
        allow_dangerous_deserialization=True,
    )


def save_vectorstore(vectorstore: FAISS) -> None:
    """Persist a FAISS vector store to disk.

    Args:
        vectorstore: FAISS vector store to save.

    Returns:
        None.

    Raises:
        OSError: If the vector store directory cannot be created or written.
    """
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(
        folder_path=str(VECTORSTORE_DIR),
        index_name=VECTORSTORE_INDEX_NAME,
    )


def ingest_uploaded_file(file: BinaryIO, filename: str) -> tuple[FAISS, int]:
    """Load, chunk, embed, and persist an uploaded file.

    Args:
        file: File-like object from Streamlit's uploader.
        filename: Original uploaded file name.

    Returns:
        Tuple containing the updated vector store and number of chunks added.

    Raises:
        ValueError: If loading or chunking fails.
    """
    documents = load_document(file=file, filename=filename)
    chunks = chunk_documents(documents)
    vectorstore = build_or_update_vectorstore(chunks)
    return vectorstore, len(chunks)


def _load_text_document(text: str, filename: str) -> list[Document]:
    """Create line-aware LangChain documents from a text file.

    Args:
        text: Decoded text content.
        filename: Original uploaded file name.

    Returns:
        A single LangChain document with line range metadata.

    Raises:
        None.
    """
    line_count = len(text.splitlines()) or 1
    return [
        Document(
            page_content=text,
            metadata={
                SOURCE_KEY: filename,
                LINE_START_KEY: 1,
                LINE_END_KEY: line_count,
                TEXT_CONTENT_KEY: text,
            },
        )
    ]


def _load_pdf_document(content: bytes, filename: str) -> list[Document]:
    """Load a PDF document through a temporary file.

    Args:
        content: Raw PDF bytes.
        filename: Original uploaded file name.

    Returns:
        Loaded PDF page documents with source and page metadata.

    Raises:
        ValueError: If no text can be extracted from the PDF.
    """
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as temp_file:
        temp_file.write(content)
        temp_file.flush()
        documents = PyPDFLoader(temp_file.name).load()

    for document in documents:
        document.metadata[SOURCE_KEY] = filename
        if PAGE_KEY in document.metadata:
            document.metadata[PAGE_KEY] = int(document.metadata[PAGE_KEY]) + 1

    if not any(document.page_content.strip() for document in documents):
        raise ValueError("No readable text could be extracted from the PDF.")

    return documents


def _vectorstore_exists() -> bool:
    """Check whether the persisted FAISS index is present on disk.

    Args:
        None.

    Returns:
        True when FAISS index and metadata files exist, otherwise False.

    Raises:
        None.
    """
    faiss_file = VECTORSTORE_DIR / f"{VECTORSTORE_INDEX_NAME}.faiss"
    pickle_file = VECTORSTORE_DIR / f"{VECTORSTORE_INDEX_NAME}.pkl"
    return faiss_file.exists() and pickle_file.exists()


def _apply_text_line_range(chunk: Document) -> None:
    """Update text chunk metadata with the chunk-specific line range.

    Args:
        chunk: Chunked text document to annotate.

    Returns:
        None.

    Raises:
        None.
    """
    full_text = chunk.metadata.get(TEXT_CONTENT_KEY)
    start_index = chunk.metadata.get("start_index")

    if not isinstance(full_text, str) or not isinstance(start_index, int):
        return

    chunk_text = chunk.page_content
    line_start = full_text.count("\n", 0, start_index) + 1
    line_end = line_start + chunk_text.count("\n")
    chunk.metadata[LINE_START_KEY] = line_start
    chunk.metadata[LINE_END_KEY] = max(line_start, line_end)
    chunk.metadata.pop(TEXT_CONTENT_KEY, None)
