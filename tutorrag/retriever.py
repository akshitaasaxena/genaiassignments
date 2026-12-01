"""Find the study-material chunks most relevant to a question."""

from langchain_core.documents import Document
from langchain_chroma import Chroma


def retrieve_relevant_chunks(
    store: Chroma, question: str, top_k: int = 3
) -> list[Document]:
    """Use vector similarity to return up to three relevant chunks."""
    if not question.strip():
        return []
    return store.similarity_search(question, k=top_k)
