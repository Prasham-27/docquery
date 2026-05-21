"""Application configuration constants for docquery."""

from pathlib import Path

APP_TITLE = "docquery"
APP_TAGLINE = "Ask natural-language questions about your documents."

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
UPLOAD_DIR = DATA_DIR / "uploads"

SUPPORTED_FILE_TYPES = ["pdf", "txt"]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

RETRIEVER_K = 4
MAX_CHAT_HISTORY_TURNS = 5

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

VECTORSTORE_INDEX_NAME = "docquery_faiss"
SOURCE_KEY = "source"
PAGE_KEY = "page"
LINE_START_KEY = "line_start"
LINE_END_KEY = "line_end"

ANSWER_SYSTEM_PROMPT = (
    "You are docquery, a careful document Q&A assistant. Answer only from the "
    "provided context. If the context does not contain the answer, say you do "
    "not know. Keep answers concise and cite the source passages you used."
)

ANSWER_HUMAN_PROMPT = (
    "Chat history:\n{chat_history}\n\n"
    "Question:\n{question}\n\n"
    "Retrieved context:\n{context}\n\n"
    "Answer with a short explanation and include citations."
)

NO_DOCUMENT_WARNING = "Upload a PDF or text file before asking questions."
NO_API_KEY_ERROR = (
    "OpenAI API key not found. Add OPENAI_API_KEY to your environment or .env file."
)
CLEAR_CONVERSATION_LABEL = "Clear conversation"
UPLOAD_LABEL = "Upload a PDF or text document"
CHAT_INPUT_PLACEHOLDER = "Ask a question about the uploaded document..."
INDEXING_SPINNER = "Indexing document..."
INDEX_SUCCESS_MESSAGE = "Document indexed successfully."
INDEX_ERROR_PREFIX = "Could not index document"
ANSWER_SPINNER = "Reading the most relevant chunks..."
ANSWER_ERROR_PREFIX = "Sorry, I could not answer that question"
CURRENT_DOCUMENT_LABEL = "Current document"
NO_DOCUMENT_LABEL = "None uploaded"
CHUNK_COUNT_LABEL = "Chunk count"
EMBEDDING_MODEL_LABEL = "Embedding model"
NO_PRIOR_CONVERSATION = "No prior conversation."
NO_RELEVANT_CONTEXT = "No relevant context retrieved."
UNKNOWN_SOURCE = "Unknown source"
USER_ROLE = "user"
ASSISTANT_ROLE = "assistant"
ROLE_KEY = "role"
CONTENT_KEY = "content"
TEXT_CONTENT_KEY = "_full_text"
