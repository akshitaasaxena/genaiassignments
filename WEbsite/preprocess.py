"""Clean loaded text and divide it into overlapping chunks."""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and remove non-printing control characters."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_and_split_documents(documents: list[Document]) -> list[Document]:
    """Clean each page/document and split it into 500-character chunks."""
    cleaned_documents = []
    for document in documents:
        text = clean_text(document.page_content)
        if text:
            cleaned_documents.append(
                Document(page_content=text, metadata=document.metadata.copy())
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
    )
    return splitter.split_documents(cleaned_documents)
