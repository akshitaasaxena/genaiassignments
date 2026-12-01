"""Load text from PDF and TXT study materials."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_document(file_path: str | Path) -> list[Document]:
    """Read one supported file and preserve its filename and page metadata."""
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        documents = PyPDFLoader(str(path)).load()
        for document in documents:
            document.metadata["source"] = path.name
        return documents

    if extension == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={"source": path.name})]

    raise ValueError(f"Unsupported file type: {extension or 'no file extension'}")
