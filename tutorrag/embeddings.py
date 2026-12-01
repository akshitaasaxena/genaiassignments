"""Create Google's embedding model used for both documents and questions."""

import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Build the embedding client using GOOGLE_API_KEY from the environment."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add your Gemini API key to the .env file."
        )

    # Embeddings turn text into vectors: nearby vectors represent similar meaning.
    # The same model embeds document chunks and user questions for comparison.
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
