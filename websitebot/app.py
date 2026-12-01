from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Index any existing PDF in the workspace folder once if ChromaDB is empty
    status = rag.list_documents()
    if status["total_chunks"] == 0:
        for pdf_path in sorted(BASE_DIR.glob("*.pdf")):
            try:
                rag.index_pdf(pdf_path.read_bytes(), pdf_path.name)
            except Exception as exc:
                print(f"Skipping startup PDF '{pdf_path.name}': {exc}")
    yield


app = FastAPI(title="Basic RAG Chatbot", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/documents")
def get_documents():
    return rag.list_documents()


@app.post("/api/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Please choose at least one PDF file.")

    indexed = []
    for file in files:
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"'{filename}' is not a PDF file.")

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"'{filename}' is empty.")

        try:
            result = rag.index_pdf(content, filename)
            indexed.append(result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to index '{filename}': {exc}") from exc

    return {"indexed": indexed, "library": rag.list_documents()}


@app.delete("/api/documents/{filename}")
def remove_document(filename: str):
    safe_name = Path(filename).name
    rag.delete_document(safe_name)
    return rag.list_documents()


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    try:
        return rag.ask_question(question=question, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
