"""Streamlit interface for the AI Tutor RAG application."""

from pathlib import Path

import streamlit as st

from chatbot import generate_answer
from embeddings import get_embeddings
from rag_pipeline import (
    CHROMA_DIR,
    UPLOAD_DIR,
    format_source_label,
    format_source_labels,
    ingest_uploaded_file,
)
from retriever import retrieve_relevant_chunks
from vector_store import get_vector_store


def display_sources(documents: list) -> list[str]:
    """Create readable, unique source labels for a set of retrieved chunks."""
    return format_source_labels(documents)


def show_retrieved_chunks(documents: list) -> None:
    """Show the exact text that was supplied to Gemini."""
    with st.expander("Inspect retrieved study material"):
        if not documents:
            st.caption("No study material was retrieved for this question.")
        for index, document in enumerate(documents, start=1):
            label = format_source_label(document, include_comma=True)
            st.markdown(f"**Chunk {index} — {label}**")
            st.write(document.page_content)


def process_uploads(uploaded_files) -> None:
    """Save uploaded files, split their text, and add new chunks to Chroma."""
    try:
        embeddings = get_embeddings()
        store = get_vector_store(embeddings, CHROMA_DIR)
    except Exception as error:
        st.error(f"Could not prepare document processing: {error}")
        return

    for uploaded_file in uploaded_files:
        filename = Path(uploaded_file.name).name
        try:
            result = ingest_uploaded_file(
                filename=filename,
                file_bytes=uploaded_file.getvalue(),
                upload_dir=UPLOAD_DIR,
                chroma_dir=CHROMA_DIR,
                store=store,
            )
            if result["status"] == "added":
                st.success(result["message"])
            elif result["status"] == "skipped":
                st.warning(result["message"])
            else:
                st.info(result["message"])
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
