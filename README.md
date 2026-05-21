# docquery

*A polished RAG-powered Q&A app for asking natural-language questions about PDFs and text documents.*

## Demo

```text
PDF → Chunker → Embedder → FAISS → Retriever → GPT-4o-mini → Answer + Citations
```

Upload a document, let docquery index it locally, then ask questions in a Streamlit chat interface. Answers are generated from retrieved document chunks and include source citations so reviewers can see exactly where the answer came from.

## Features

- Upload PDF or `.txt` documents from the browser
- Chunk documents with `RecursiveCharacterTextSplitter`
- Embed chunks with OpenAI `text-embedding-3-small`
- Store and reload vectors locally with FAISS
- Ask conversational questions through `st.chat_message()`
- Keep the last five conversation turns in context
- Cite retrieved page numbers or text line ranges
- Clear the conversation without re-indexing the document

## Architecture

docquery loads an uploaded PDF or text file, extracts text and metadata, then splits it into overlapping chunks sized for retrieval. Each chunk is embedded with OpenAI embeddings and stored in a local FAISS index so the app can retrieve semantically relevant passages without an external database. When a user asks a question, the retriever selects the best chunks, formats them with citation labels, and sends them with recent chat history to `gpt-4o-mini`. The final answer is grounded in those chunks and includes source references for recruiter-friendly transparency.

## Tech Stack

| Component | Technology | Why |
| --- | --- | --- |
| UI | Streamlit | Fast, clean Python-native interface for document upload and chat |
| Document loading | LangChain loaders | Reliable parsing for PDFs and text files with metadata |
| Chunking | RecursiveCharacterTextSplitter | Preserves local context while keeping chunks embedding-friendly |
| Embeddings | OpenAI `text-embedding-3-small` | Strong retrieval quality at a practical cost |
| Vector store | FAISS | Local, fast, and simple to run without managed infrastructure |
| Generation | OpenAI `gpt-4o-mini` | Low-latency model for grounded Q&A responses |
| Config | python-dotenv | Keeps secrets and environment-specific settings out of source |

## Getting Started

1. Clone the repository:

   ```bash
   git clone <your-repo-url>
   cd docquery
   ```

2. Create a virtual environment:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy the environment template:

   ```bash
   cp .env.example .env
   ```

5. Add your OpenAI API key to `.env`:

   ```text
   OPENAI_API_KEY=your_key_here
   ```

6. Run the app:

   ```bash
   streamlit run app.py
   ```

## Project Structure

```text
docquery/
├── app.py                  # Streamlit entry point with upload and chat UI
├── src/
│   ├── __init__.py         # Package marker for application modules
│   ├── ingestion.py        # Document loading, chunking, embedding, and FAISS persistence
│   ├── retrieval.py        # Retrieval pipeline, chat-history formatting, and citation extraction
│   └── config.py           # Central constants for models, paths, prompts, and UI strings
├── data/
│   └── vectorstore/        # Persisted FAISS index generated at runtime
├── .env.example            # Template for local OpenAI API configuration
├── .gitignore              # Keeps secrets, cache files, and local vector data out of Git
├── requirements.txt        # Pinned Python dependencies
└── README.md               # Recruiter-facing project documentation
```

## Running Tests

```bash
pytest tests/ -v
```

## Design Decisions

- FAISS keeps the MVP self-contained and easy to evaluate locally, avoiding the setup overhead of a hosted vector database.
- `RecursiveCharacterTextSplitter` balances semantic continuity and retrieval precision through overlapping chunks.
- `gpt-4o-mini` is used for generation because it offers strong answer quality with fast latency and portfolio-friendly operating cost.

Built by [Your Name] · Part of an AI engineering portfolio
