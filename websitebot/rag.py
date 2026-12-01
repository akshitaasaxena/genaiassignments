"""
Basic RAG (Retrieval-Augmented Generation) pipeline:
1. PDF Loader (pypdf)
2. Text Chunking (fixed-size sliding window with overlap)
3. Embeddings (Gemini gemini-embedding-001)
4. Vector Database (ChromaDB persistent local store)
5. Retrieval + Answer Generation (Gemini)
"""

import os
from io import BytesIO
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODELS = ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.8-flash"]
COLLECTION_NAME = "rag_documents"
CHROMA_DIR = Path(__file__).parent / "chroma_db"


def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment or .env file.")
    return genai.Client(api_key=api_key)


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# 1. PDF Loader
def load_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract text from each page of a PDF."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[dict[str, Any]] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": index, "text": text})
    return pages


# 2. Text Chunking
def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


# 3. Embeddings
def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generate vector embeddings using Gemini."""
    client = get_genai_client()
    all_embeddings: list[list[float]] = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        all_embeddings.extend(item.values for item in response.embeddings)

    return all_embeddings


# 4. Store in ChromaDB
def index_pdf(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    """Load a PDF, chunk it, embed chunks, and store them in ChromaDB."""
    pages = load_pdf_pages(pdf_bytes)
    if not pages:
        raise ValueError(f"No readable text was found in '{filename}'.")

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    chunk_counter = 0
    for page_item in pages:
        page_num = page_item["page"]
        for chunk in chunk_text(page_item["text"]):
            documents.append(chunk)
            metadatas.append({
                "source": filename,
                "page": page_num,
                "chunk_index": chunk_counter,
            })
            ids.append(f"{filename}::chunk_{chunk_counter}")
            chunk_counter += 1

    embeddings = embed_texts(documents, task_type="RETRIEVAL_DOCUMENT")

    collection = get_collection()
    # Replace previous chunks for the same filename so re-uploading stays clean
    collection.delete(where={"source": filename})
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "filename": filename,
        "pages": len(pages),
        "chunks_added": len(documents),
    }


def list_documents() -> dict[str, Any]:
    """Return indexed PDF filenames and chunk counts from ChromaDB."""
    collection = get_collection()
    total_chunks = collection.count()
    if total_chunks == 0:
        return {"total_chunks": 0, "documents": []}

    records = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    pages_by_doc: dict[str, set[int]] = {}
    for meta in records["metadatas"] or []:
        source = str(meta.get("source", "unknown"))
        counts[source] = counts.get(source, 0) + 1
        pages_by_doc.setdefault(source, set()).add(int(meta.get("page", 0)))

    docs = [
        {
            "filename": name,
            "chunks": counts[name],
            "pages": len(pages_by_doc.get(name, set())),
        }
        for name in sorted(counts)
    ]
    return {"total_chunks": total_chunks, "documents": docs}


def delete_document(filename: str) -> None:
    """Remove all chunks belonging to a PDF from ChromaDB."""
    collection = get_collection()
    collection.delete(where={"source": filename})


# 5. Retrieve + Generate
def ask_question(question: str, top_k: int = 4) -> dict[str, Any]:
    """Embed the user query, retrieve top-k chunks from ChromaDB, and answer with Gemini."""
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return {
            "answer": "No PDF documents are indexed yet. Please upload a PDF first.",
            "sources": [],
        }

    query_embedding = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    sources: list[dict[str, Any]] = []
    context_blocks: list[str] = []
    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        source_name = str((meta or {}).get("source", "unknown"))
        page_num = (meta or {}).get("page", "?")
        similarity = round(max(0.0, 1.0 - float(dist)), 3)
        sources.append({
            "index": idx,
            "source": source_name,
            "page": page_num,
            "similarity": similarity,
            "text": doc,
        })
        context_blocks.append(f"[Source {idx}: {source_name}, Page {page_num}]\n{doc}")

    context_text = "\n\n---\n\n".join(context_blocks)
    prompt = (
        "You are a helpful assistant answering questions using ONLY the provided document context.\n"
        "If the answer is not in the context, clearly say you could not find that information in the uploaded documents.\n"
        "Keep your answer clear, accurate, and cite the source numbers or page numbers when helpful.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    client = get_genai_client()
    last_error: Exception | None = None
    for model_name in CHAT_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return {
                "answer": (response.text or "").strip(),
                "model": model_name,
                "sources": sources,
            }
        except Exception as exc:  # fallback on transient 503/rate errors
            last_error = exc

    raise RuntimeError(f"Gemini generation failed: {last_error}")
