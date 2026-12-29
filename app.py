import os

import streamlit as st
from dotenv import load_dotenv

from src.config import MAX_UPLOAD_MB
from src.graph.workflow import build_rag_graph
from src.ingestion.loader import load_uploaded_files
from src.ingestion.vector_store import build_vector_store, load_vector_store

load_dotenv()

st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="📚",
    layout="wide",
)
st.title("📚 Advanced RAG — Intelligent Document Assistant")
st.caption(
    "PDF/TXT question answering with LangChain, FAISS, Gemini and LangGraph."
)

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "GOOGLE_API_KEY is missing. Set it in your environment or Colab Secrets."
    )
    st.stop()

if "vector_store" not in st.session_state:
    try:
        st.session_state.vector_store = load_vector_store()
    except Exception as exc:
        st.session_state.vector_store = None
        st.warning(f"Could not load the saved FAISS index: {exc}")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Document ingestion")
    uploads = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    oversized = [
        file.name for file in (uploads or [])
        if file.size > MAX_UPLOAD_MB * 1024 * 1024
    ]
    if oversized:
        st.error("Files exceed the upload limit: " + ", ".join(oversized))

    if uploads and st.button(
        "Process documents", type="primary", disabled=bool(oversized)
    ):
        try:
            with st.spinner("Loading, chunking, embedding and indexing..."):
                documents = load_uploaded_files(uploads)
                store, chunk_count = build_vector_store(documents)
                st.session_state.vector_store = store
                st.session_state.chat_history = []
            st.success(
                f"Processed {len(documents)} document pages/records "
                f"into {chunk_count} chunks."
            )
        except Exception as exc:
            st.error(f"Document ingestion failed: {exc}")

    st.divider()
    st.subheader("Index status")
    if st.session_state.vector_store is not None:
        st.success("FAISS index ready")
    else:
        st.info("No documents indexed yet.")

    if st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your documents...")
if question:
    if st.session_state.vector_store is None:
        st.warning("Upload and process at least one document first.")
    else:
        previous_history = st.session_state.chat_history.copy()
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Rewriting, retrieving and grading evidence..."):
                try:
                    graph = build_rag_graph(st.session_state.vector_store)
                    result = graph.invoke(
                        {
                            "question": question,
                            "chat_history": previous_history,
                        }
                    )
                    answer = result.get("answer", "No answer generated.")
                    st.markdown(answer)
                    if result.get("sources"):
                        with st.expander("Source references"):
                            for source in result["sources"]:
                                st.markdown(
                                    f"- **{source['ref']}** "
                                    f"`{source['file']}` — page "
                                    f"**{source['page']}**, chunk "
                                    f"**{source['chunk']}**"
                                )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    st.error(f"Question processing failed: {exc}")
