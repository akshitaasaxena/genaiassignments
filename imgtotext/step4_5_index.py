"""Step 4: SBERT embeddings. Step 5: ChromaDB vector store."""
from functools import lru_cache

import chromadb
from huggingface_hub.utils import logging as hub_logging
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

import config

# Keep model download notices and progress bars out of the step-by-step output.
hub_logging.set_verbosity_error()
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()


@lru_cache(maxsize=1)
def model():
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts):
    """Unit-length vectors, so a dot product is the cosine similarity."""
    return model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def build_store(chunks, vectors):
    """Rebuild the collection so that nothing from an earlier document is left in it."""
    db = client()
    if config.COLLECTION in [c.name for c in db.list_collections()]:
        db.delete_collection(config.COLLECTION)
    store = db.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"},
                                 embedding_function=None)
    store.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
              metadatas=[{"page": c["page"]} for c in chunks], embeddings=vectors.tolist())
    return store


def open_store():
    db = client()
    if config.COLLECTION not in [c.name for c in db.list_collections()]:
        raise SystemExit("No index yet. Run: python main.py")
    return db.get_collection(config.COLLECTION, embedding_function=None)
