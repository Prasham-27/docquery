"""Retrieval and citation helpers for docquery."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import (
    ANSWER_HUMAN_PROMPT,
    ANSWER_SYSTEM_PROMPT,
    CHAT_MODEL,
    CONTENT_KEY,
    LINE_END_KEY,
    LINE_START_KEY,
    MAX_CHAT_HISTORY_TURNS,
    NO_PRIOR_CONVERSATION,
    NO_RELEVANT_CONTEXT,
    PAGE_KEY,
    RETRIEVER_K,
    ROLE_KEY,
    SOURCE_KEY,
    UNKNOWN_SOURCE,
    USER_ROLE,
)


@dataclass(frozen=True)
class RetrievalAnswer:
    """Structured response returned by the retrieval pipeline."""

    answer: str
    citations: list[str]
    source_documents: list[Document]


def answer_question(
    question: str,
    vectorstore: FAISS,
    chat_history: list[dict[str, str]],
) -> RetrievalAnswer:
    """Answer a question using retrieved context and recent chat history.

    Args:
        question: User question.
        vectorstore: FAISS vector store containing document chunks.
        chat_history: Prior user and assistant messages.

    Returns:
        RetrievalAnswer containing answer text, citations, and source chunks.

    Raises:
        ValueError: If the question is empty.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    docs = vectorstore.similarity_search(question, k=RETRIEVER_K)
    context = format_documents_for_context(docs)
    history = format_chat_history(chat_history)
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    messages = [
        SystemMessage(content=ANSWER_SYSTEM_PROMPT),
        HumanMessage(
            content=ANSWER_HUMAN_PROMPT.format(
                chat_history=history,
                question=question,
                context=context,
            )
        ),
    ]
    response = llm.invoke(messages)
    citations = extract_citations(docs)
    answer = f"{response.content}\n\nSources: {', '.join(citations)}"

    return RetrievalAnswer(
        answer=answer,
        citations=citations,
        source_documents=docs,
    )


def format_chat_history(chat_history: list[dict[str, str]]) -> str:
    """Format the last configured turns of chat history for the prompt.

    Args:
        chat_history: Prior chat messages with role and content keys.

    Returns:
        Prompt-ready chat history.

    Raises:
        None.
    """
    recent_messages = chat_history[-MAX_CHAT_HISTORY_TURNS * 2 :]
    if not recent_messages:
        return NO_PRIOR_CONVERSATION

    return "\n".join(
        f"{message.get(ROLE_KEY, USER_ROLE)}: {message.get(CONTENT_KEY, '')}"
        for message in recent_messages
    )


def format_documents_for_context(documents: list[Document]) -> str:
    """Format retrieved documents for the generation prompt.

    Args:
        documents: Retrieved LangChain documents.

    Returns:
        A prompt-ready context block with citation labels.

    Raises:
        None.
    """
    if not documents:
        return NO_RELEVANT_CONTEXT

    return "\n\n".join(
        f"[{citation_for_document(document)}]\n{document.page_content}"
        for document in documents
    )


def extract_citations(documents: list[Document]) -> list[str]:
    """Extract unique human-readable citations from retrieved documents.

    Args:
        documents: Retrieved LangChain documents.

    Returns:
        Unique citation labels in retrieval order.

    Raises:
        None.
    """
    citations: list[str] = []
    for document in documents:
        citation = citation_for_document(document)
        if citation not in citations:
            citations.append(citation)
    return citations


def citation_for_document(document: Document) -> str:
    """Build a citation label for a retrieved document chunk.

    Args:
        document: Retrieved LangChain document.

    Returns:
        Citation label containing source and page or line range.

    Raises:
        None.
    """
    metadata = document.metadata
    source = metadata.get(SOURCE_KEY, UNKNOWN_SOURCE)

    if PAGE_KEY in metadata:
        return f"{source}, page {metadata[PAGE_KEY]}"

    if LINE_START_KEY in metadata and LINE_END_KEY in metadata:
        return f"{source}, lines {metadata[LINE_START_KEY]}-{metadata[LINE_END_KEY]}"

    return str(source)
