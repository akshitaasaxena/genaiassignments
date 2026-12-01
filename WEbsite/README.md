# AI Tutor

A beginner-friendly chatbot that answers questions using your PDF and TXT study
materials. It demonstrates the main Retrieval-Augmented Generation (RAG) steps:
loading, cleaning, chunking, embedding, vector search, and grounded answer
generation.

## Features

- Upload multiple PDF and TXT study documents.
- Clean and split text into overlapping chunks while retaining source metadata.
- Store embeddings persistently in Chroma and avoid duplicate chunks.
- Ask questions in a conversational chat and inspect the retrieved passages.
- See source filenames and PDF page numbers alongside answers.
- Get a fixed response when the answer is not in the uploaded material.

## Technology stack

- Python and FastAPI (with a responsive HTML/CSS/JS web interface)
- Streamlit (optional alternate interface via `app.py`)
- LangChain document loaders and text splitters
- Google Gemini for embeddings and answer generation
- ChromaDB for persistent vector storage
- PyPDF for PDF extraction and python-dotenv for local API-key configuration

## RAG architecture

```text
PDF/TXT upload
    -> load text and metadata
    -> clean text and split into 500-character chunks (100-character overlap)
    -> Google embeddings
    -> persistent Chroma collection

Question + recent conversation
    -> question embedding and top-3 similarity search
    -> retrieved chunks + question sent to Gemini
    -> grounded answer with source labels
```

## Project structure

- `server.py` — FastAPI web server serving the website chatbot UI and `/api/*` endpoints.
- `static/` — HTML, CSS, and JavaScript frontend (`index.html`, `styles.css`, `app.js`).
- `rag_pipeline.py` — shared document ingestion, listing, deletion, and question-answering orchestration.
- `app.py` — optional Streamlit interface, upload handling, and orchestration of the RAG
  steps.
- `load.py` — reads PDF pages and TXT files, retaining the source filename and
  PDF page metadata.
- `preprocess.py` — removes unwanted control characters, normalizes whitespace,
  skips empty text, and creates overlapping text chunks.
- `embeddings.py` — creates Google's embedding client using the API key from
  `.env`.
- `vector_store.py` — opens persistent Chroma storage and avoids duplicate
  chunks when documents are processed again.
- `retriever.py` — searches Chroma for the three chunks most similar to a
  question.
- `chatbot.py` — sends retrieved context and recent chat history to Gemini with
  instructions to stay grounded in the uploaded material.
- `data/uploaded_documents/` — local copies of uploaded PDF and TXT files.
- `chroma_db/` — persistent local vector database. Both local-data folders are
  excluded from Git.

## Screenshots

No screenshots have been added yet. Place application images in a `screenshots/`
folder and embed them in this section, for example:

```markdown
![AI Tutor chat interface](screenshots/ai-tutor-chat.png)
```

## Setup

1. Install Python 3.10 or newer.
2. From this project directory, create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows PowerShell, activate it with:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a Gemini API key in Google AI Studio. Copy `.env.example` to `.env`
   and replace the example value:

   ```bash
   cp .env.example .env
   ```

   Set `GOOGLE_API_KEY` in `.env` to your own key. Do not commit `.env` or share
   the key.

5. Start the website chatbot:

   ```bash
   uvicorn server:app --reload
   ```

   Open `http://127.0.0.1:8000` in your browser.

   (Optional) You can also launch the original Streamlit UI instead:

   ```bash
   streamlit run app.py
   ```

## Using the tutor

1. Choose one or more PDF or TXT files in the sidebar.
2. Select **Process Documents**. The app saves the files locally, loads their
   text, cleans it, and splits it into 500-character chunks with 100 characters
   of overlap.
3. Google turns each chunk into an embedding: a vector representation that
   places text with similar meaning near each other. Chroma stores the vectors
   and chunk metadata on disk.
4. Ask a question in the chat. The same embedding model turns the question into
   a vector, and Chroma retrieves the three nearest chunks.
5. Gemini receives those chunks and the recent conversation, then answers
   using the retrieved material. If the context does not contain the answer,
   the tutor uses the specified not-found response.
6. Expand **Inspect retrieved study material** to see the chunks used for an
   answer. Source filenames and PDF page numbers appear below the answer.

The chat can use earlier messages to understand a follow-up, but those messages
are not treated as factual evidence. Uploaded files and the Chroma collection
remain on disk when Streamlit restarts, so previously indexed material is
available again automatically. Processing a file again will not add duplicate
chunks.

## How the modules work together

`app.py` coordinates the pipeline but keeps the work in separate modules. On
upload it calls `load.py`, then `preprocess.py`, and passes the resulting
chunks to `vector_store.py`. When a question arrives, it gets the same
embedding setup and persistent collection, asks `retriever.py` for relevant
chunks, and sends those chunks plus the conversation context to `chatbot.py`.

The embedding model makes semantic matching possible: a question can find a
relevant passage even when it does not use exactly the same words. Chroma
performs that similarity search and persists the vectors locally. Gemini
generates the natural-language response from the retrieved evidence; it does
not replace the retrieval step.
