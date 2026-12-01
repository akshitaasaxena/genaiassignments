"""Shared RAG pipeline orchestration used by both the web API and Streamlit UI."""

import hashlib
from pathlib import Path

from langchain_core.documents import Document

from chatbot import generate_answer
from embeddings import get_embeddings
from load import load_document
from preprocess import clean_and_split_documents
from retriever import retrieve_relevant_chunks
from vector_store import (
    add_documents_to_vector_store,
    delete_source_from_vector_store,
    get_vector_store,
    list_stored_sources,
)


PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "data" / "uploaded_documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def sanitize_filename(filename: str) -> str:
    """Validate and normalize an uploaded filename to a safe basename."""
    safe_name = Path(filename or "").name.strip()
    if not safe_name or safe_name.startswith("."):
        raise ValueError("Invalid filename.")

    extension = Path(safe_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type for {safe_name}: only PDF and TXT files are supported."
        )
    return safe_name


def format_source_label(document: Document, include_comma: bool = False) -> str:
    """Build a human-readable source label with an optional 1-based PDF page number."""
    source = str(document.metadata.get("source", "Unknown document"))
    page = document.metadata.get("page")
    if isinstance(page, int):
        return f"{source}, page {page + 1}" if include_comma else f"{source} (page {page + 1})"
    return source


def format_source_labels(documents: list[Document]) -> list[str]:
    """Create readable, unique source labels for a set of retrieved chunks."""
    labels: list[str] = []
    seen: set[str] = set()
    for document in documents:
        label = format_source_label(document)
        if label not in seen:
            labels.append(label)
            seen.add(label)
    return labels


def serialize_chunks(documents: list[Document]) -> list[dict]:
    """Convert retrieved LangChain Documents into JSON-friendly dictionaries."""
    serialized: list[dict] = []
    for index, document in enumerate(documents, start=1):
        source = str(document.metadata.get("source", "Unknown document"))
        page = document.metadata.get("page")
        serialized.append(
            {
                "index": index,
                "source": source,
                "page": page + 1 if isinstance(page, int) else None,
                "label": format_source_label(document, include_comma=True),
                "content": document.page_content,
            }
        )
    return serialized


def ingest_uploaded_file(
    filename: str,
    file_bytes: bytes,
    upload_dir: Path = UPLOAD_DIR,
    chroma_dir: Path = CHROMA_DIR,
    store=None,
) -> dict:
    """Save one uploaded PDF/TXT file, chunk its text, and add new chunks to Chroma."""
    safe_name = sanitize_filename(filename)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"{safe_name} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
        )

    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / safe_name
    destination.write_bytes(file_bytes)

    loaded_documents = load_document(destination)
    chunks = clean_and_split_documents(loaded_documents)
    if not chunks:
        return {
            "filename": safe_name,
            "status": "skipped",
            "added_chunks": 0,
            "total_chunks": 0,
            "message": f"{safe_name} did not contain readable text, so it was skipped.",
        }

    # A content hash lets the vector store recognize repeats and replace
    # old chunks when a file with the same name has changed.
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash

    target_store = store or get_vector_store(get_embeddings(), chroma_dir)
    added_count = add_documents_to_vector_store(target_store, chunks)
    if added_count:
        return {
            "filename": safe_name,
            "status": "added",
            "added_chunks": added_count,
            "total_chunks": len(chunks),
            "message": f"Processed {safe_name}: added {added_count} text chunks.",
        }

    return {
        "filename": safe_name,
        "status": "duplicate",
        "added_chunks": 0,
        "total_chunks": len(chunks),
        "message": f"{safe_name} is already in the study library; no duplicate chunks were added.",
    }


def answer_question(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    top_k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
) -> dict:
    """Retrieve relevant chunks and generate a grounded tutor answer."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    embeddings = get_embeddings()
    store = get_vector_store(embeddings, chroma_dir)
    chunks = retrieve_relevant_chunks(store, cleaned_question, top_k=top_k)
    answer = generate_answer(cleaned_question, chunks, chat_history)
    return {
        "answer": answer,
        "sources": format_source_labels(chunks),
        "chunks": serialize_chunks(chunks),
    }


def list_documents(
    upload_dir: Path = UPLOAD_DIR, chroma_dir: Path = CHROMA_DIR
) -> list[dict]:
    """List study documents present in Chroma and/or the local upload folder."""
    chunk_counts = list_stored_sources(chroma_dir)
    disk_files: dict[str, Path] = {}
    if upload_dir.exists():
        for path in upload_dir.iterdir():
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                disk_files[path.name] = path

    all_names = sorted(set(chunk_counts) | set(disk_files))
    documents: list[dict] = []
    for name in all_names:
        file_path = disk_files.get(name)
        documents.append(
            {
                "filename": name,
                "file_type": Path(name).suffix.lower().lstrip(".").upper() or "FILE",
                "chunks": chunk_counts.get(name, 0),
                "size_bytes": file_path.stat().st_size if file_path else None,
            }
        )
    return documents


def delete_document(
    filename: str, upload_dir: Path = UPLOAD_DIR, chroma_dir: Path = CHROMA_DIR
) -> dict:
    """Delete a study document's vectors from Chroma and its uploaded copy from disk."""
    safe_name = sanitize_filename(filename)
    removed_chunks = delete_source_from_vector_store(chroma_dir, safe_name)

    removed_file = False
    file_path = upload_dir / safe_name
    if file_path.is_file():
        file_path.unlink()
        removed_file = True

    return {
        "filename": safe_name,
        "removed_chunks": removed_chunks,
        "removed_file": removed_file,
    }
