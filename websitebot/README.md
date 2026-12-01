# PDF RAG Chatbot (Gemini + ChromaDB)

A basic Retrieval-Augmented Generation (RAG) website chatbot built with FastAPI, `pypdf`, Gemini embeddings/chat (`google-genai`), and ChromaDB.

## Core RAG Steps

1. **PDF Loader** (`rag.py` → `load_pdf_pages`): Extracts text page-by-page using `pypdf`.
2. **Chunking** (`rag.py` → `chunk_text`): Splits text into overlapping character chunks (`chunk_size=800`, `chunk_overlap=150`).
3. **Embeddings** (`rag.py` → `embed_texts`): Generates embeddings using `gemini-embedding-001`.
4. **Vector DB** (`rag.py` → `index_pdf`): Stores chunks, metadata (`source`, `page`), and embeddings in a local persistent ChromaDB collection (`./chroma_db`).
5. **Retrieval & Answer Generation** (`rag.py` → `ask_question`): Embeds the user's question, retrieves the top matching chunks from ChromaDB, and asks Gemini (`gemini-3.5-flash` with fallback) to answer using only that context.

## Setup & Run

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY in .env
uvicorn app:app --reload
```

Then open <http://127.0.0.1:8000>.
