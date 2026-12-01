"""Streamlit interface for the AI Tutor RAG application."""

import hashlib
from pathlib import Path

import streamlit as st

from chatbot import generate_answer
from embeddings import get_embeddings
from load import load_document
from preprocess import clean_and_split_documents
from retriever import retrieve_relevant_chunks
from vector_store import add_documents_to_vector_store, get_vector_store


PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "data" / "uploaded_documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"


def display_sources(documents: list) -> list[str]:
    """Create readable, unique source labels for a set of retrieved chunks."""
    labels = []
    seen = set()
    for document in documents:
        source = document.metadata.get("source", "Unknown document")
        page = document.metadata.get("page")
        label = f"{source} (page {page + 1})" if isinstance(page, int) else source
        if label not in seen:
            labels.append(label)
            seen.add(label)
    return labels


def show_retrieved_chunks(documents: list) -> None:
    """Show the exact text that was supplied to Gemini."""
    with st.expander("Inspect retrieved study material"):
        if not documents:
            st.caption("No study material was retrieved for this question.")
        for index, document in enumerate(documents, start=1):
            page = document.metadata.get("page")
            source = document.metadata.get("source", "Unknown document")
            label = f"{source}, page {page + 1}" if isinstance(page, int) else source
            st.markdown(f"**Chunk {index} — {label}**")
            st.write(document.page_content)


def process_uploads(uploaded_files) -> None:
    """Save uploaded files, split their text, and add new chunks to Chroma."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        embeddings = get_embeddings()
        store = get_vector_store(embeddings, CHROMA_DIR)
    except Exception as error:
        st.error(f"Could not prepare document processing: {error}")
        return

    for uploaded_file in uploaded_files:
        filename = Path(uploaded_file.name).name
        file_bytes = uploaded_file.getvalue()
        destination = UPLOAD_DIR / filename

        try:
            destination.write_bytes(file_bytes)
            loaded_documents = load_document(destination)
            chunks = clean_and_split_documents(loaded_documents)
            if not chunks:
                st.warning(f"{filename} did not contain readable text, so it was skipped.")
                continue

            # A content hash lets the vector store recognize repeats and replace
            # old chunks when a file with the same name has changed.
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            for chunk in chunks:
                chunk.metadata["file_hash"] = file_hash

            added_count = add_documents_to_vector_store(store, chunks)
            if added_count:
                st.success(f"Processed {filename}: added {added_count} text chunks.")
            else:
                st.info(f"{filename} is already in the study library; no duplicate chunks were added.")
        except Exception as error:
            st.error(f"Could not process {filename}: {error}")


def main() -> None:
    st.set_page_config(page_title="AI Tutor", page_icon="📚", layout="centered")
    st.title("AI Tutor")
    st.write(
        "Upload your study materials and ask questions. Your tutor will use "
        "the documents to explain concepts in a clear, friendly way."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Study materials")
        uploaded_files = st.file_uploader(
            "Choose PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        if st.button("Process Documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Upload at least one PDF or TXT file first.")
            else:
                process_uploads(uploaded_files)

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                sources = message.get("sources", [])
                if sources:
                    st.caption("Sources: " + "; ".join(sources))
                show_retrieved_chunks(message.get("chunks", []))

    question = st.chat_input("Ask a question about your study material")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        embeddings = get_embeddings()
        store = get_vector_store(embeddings, CHROMA_DIR)
        chunks = retrieve_relevant_chunks(store, question, top_k=3)
        answer = generate_answer(question, chunks, st.session_state.messages[:-1])
        sources = display_sources(chunks)

        assistant_message = {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "chunks": chunks,
        }
        st.session_state.messages.append(assistant_message)

        with st.chat_message("assistant"):
            st.markdown(answer)
            if sources:
                st.caption("Sources: " + "; ".join(sources))
            show_retrieved_chunks(chunks)
    except Exception as error:
        st.error(f"Could not answer this question: {error}")


if __name__ == "__main__":
    main()
