"""Store and deduplicate document vectors in a persistent Chroma database."""

import hashlib
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document


COLLECTION_NAME = "ai_tutor_study_material"


def get_vector_store(embeddings, persist_directory: str | Path) -> Chroma:
    """Open or create the local Chroma collection."""
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )


def _chunk_id(document: Document, index: int) -> str:
    """Make a stable ID so processing the same file does not create duplicates."""
    source = str(document.metadata.get("source", "unknown"))
    file_hash = str(document.metadata.get("file_hash", ""))
    identity = f"{source}:{file_hash}:{index}:{document.page_content}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def add_documents_to_vector_store(store: Chroma, documents: list[Document]) -> int:
    """Replace stale chunks for a file and insert only IDs not already stored."""
    if not documents:
        return 0

    source = str(documents[0].metadata.get("source", "unknown"))
    current_hash = str(documents[0].metadata.get("file_hash", ""))
    existing = store.get(where={"source": source}, include=["metadatas"])
    existing_ids = existing.get("ids", [])
    existing_metadata = existing.get("metadatas", []) or []

    # If a file changed but kept its name, remove its previous version first.
    stale_ids = [
        document_id
        for document_id, metadata in zip(existing_ids, existing_metadata)
        if str((metadata or {}).get("file_hash", "")) != current_hash
    ]
    if stale_ids:
        store.delete(ids=stale_ids)
        existing_ids = [
            document_id for document_id in existing_ids if document_id not in stale_ids
        ]

    known_ids = set(existing_ids)
    new_documents = []
    new_ids = []
    for index, document in enumerate(documents):
        document_id = _chunk_id(document, index)
        if document_id not in known_ids:
            new_documents.append(document)
            new_ids.append(document_id)

    if new_documents:
        store.add_documents(new_documents, ids=new_ids)
    return len(new_documents)


def _get_existing_collection(persist_directory: str | Path):
    """Return the persisted Chroma collection if it already exists, else None."""
    directory = Path(persist_directory)
    if not directory.exists():
        return None
    client = chromadb.PersistentClient(path=str(directory))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception:
        return None


def list_stored_sources(persist_directory: str | Path) -> dict[str, int]:
    """Return a mapping of indexed source filenames to their stored chunk counts."""
    collection = _get_existing_collection(persist_directory)
    if collection is None:
        return {}

    records = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for metadata in records.get("metadatas") or []:
        source = str((metadata or {}).get("source", "")).strip()
        if source:
            counts[source] = counts.get(source, 0) + 1
    return counts


def delete_source_from_vector_store(persist_directory: str | Path, source: str) -> int:
    """Remove all stored chunks belonging to a source filename."""
    collection = _get_existing_collection(persist_directory)
    if collection is None:
        return 0

    existing = collection.get(where={"source": source}, include=[])
    ids = existing.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)
