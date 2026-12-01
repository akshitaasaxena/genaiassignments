"""FastAPI web server for the AI Tutor website chatbot."""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from embeddings import get_embeddings
from rag_pipeline import (
    CHROMA_DIR,
    PROJECT_DIR,
    UPLOAD_DIR,
    answer_question,
    delete_document,
    ingest_uploaded_file,
    list_documents,
)
from vector_store import get_vector_store


STATIC_DIR = PROJECT_DIR / "static"

app = FastAPI(title="AI Tutor Website Chatbot", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatHistoryMessage(BaseModel):
    """One prior turn in the active chat conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Incoming chat question and recent history from the web client."""

    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=20)


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the standalone web chatbot single-page interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    """Report server status, Gemini API key availability, and indexed counts."""
    load_dotenv()
    documents = list_documents(upload_dir=UPLOAD_DIR, chroma_dir=CHROMA_DIR)
    total_chunks = sum(doc["chunks"] for doc in documents)
    return {
        "status": "ok",
        "api_key_configured": bool(os.getenv("GOOGLE_API_KEY")),
        "document_count": len(documents),
        "chunk_count": total_chunks,
    }


@app.get("/api/documents")
def get_documents() -> dict:
    """Return all study materials currently indexed or stored on disk."""
    documents = list_documents(upload_dir=UPLOAD_DIR, chroma_dir=CHROMA_DIR)
    return {"documents": documents}


@app.post("/api/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict:
    """Upload one or more PDF/TXT study documents, chunk them, and store embeddings."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF or TXT file.")

    file_payloads: list[tuple[str, bytes]] = []
    for upload in files:
        filename = upload.filename or ""
        content = await upload.read()
        file_payloads.append((filename, content))

    def _process_batch() -> list[dict]:
        try:
            embeddings = get_embeddings()
            store = get_vector_store(embeddings, CHROMA_DIR)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(
                status_code=500, detail=f"Could not prepare document processing: {error}"
            ) from error

        results: list[dict] = []
        for filename, content in file_payloads:
            try:
                results.append(
                    ingest_uploaded_file(
                        filename=filename,
                        file_bytes=content,
                        upload_dir=UPLOAD_DIR,
                        chroma_dir=CHROMA_DIR,
                        store=store,
                    )
                )
            except ValueError as error:
                results.append(
                    {
                        "filename": Path(filename or "unknown").name,
                        "status": "error",
                        "added_chunks": 0,
                        "total_chunks": 0,
                        "message": str(error),
                    }
                )
            except Exception as error:
                results.append(
                    {
                        "filename": Path(filename or "unknown").name,
                        "status": "error",
                        "added_chunks": 0,
                        "total_chunks": 0,
                        "message": f"Could not process {filename}: {error}",
                    }
                )
        return results

    results = await run_in_threadpool(_process_batch)
    documents = await run_in_threadpool(list_documents, UPLOAD_DIR, CHROMA_DIR)
    return {"results": results, "documents": documents}


@app.delete("/api/documents/{filename}")
def remove_document(filename: str) -> dict:
    """Delete a study document from both the Chroma vector store and disk."""
    try:
        outcome = delete_document(filename, upload_dir=UPLOAD_DIR, chroma_dir=CHROMA_DIR)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if outcome["removed_chunks"] == 0 and not outcome["removed_file"]:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' was not found.")

    documents = list_documents(upload_dir=UPLOAD_DIR, chroma_dir=CHROMA_DIR)
    return {"deleted": outcome, "documents": documents}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    """Answer a question grounded in the uploaded study materials."""
    history = [item.model_dump() for item in request.history]
    try:
        return answer_question(
            question=request.question,
            chat_history=history,
            top_k=3,
            chroma_dir=CHROMA_DIR,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not answer this question: {error}"
        ) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
