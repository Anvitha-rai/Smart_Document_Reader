"""Smart Document Assistant — Streamlit UI for isolated PDF RAG Q&A."""

from __future__ import annotations

import streamlit as st
st.set_option("client.toolbar_mode","viewer")

from config import load_config, validate_config
from database import DatabaseClient, DatabaseError, DocumentRecord
from embeddings import EmbeddingError, EmbeddingService
from gemini_service import GeminiService, GeminiServiceError
from pdf_reader import PDFExtractionError, PDFValidationError
from rag_pipeline import RAGPipeline
from session_manager import SessionContext, get_or_init_streamlit_session

st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="📄",
    layout="wide",
)


def _render_privacy_sidebar(session: SessionContext | None, retention_hours: int) -> None:
    """Display temporary storage and privacy notice in the sidebar."""
    st.sidebar.markdown("### 🔒 Privacy & Temporary Storage")
    st.sidebar.info(
        f"• **No account required:** Your browser receives an anonymous session token.\n"
        f"• **{retention_hours}-hour retention:** Uploaded PDFs, text chunks, embeddings, "
        f"and chat history are stored temporarily for {retention_hours} hours.\n"
        f"• **Automatic deletion:** Expired sessions and PDF files are automatically deleted.\n"
        f"• **Strict isolation:** You can only search and query documents uploaded in your own session."
    )
    if session is not None:
        status_label = "Restored session" if session.restored else "New 24-hour session"
        st.sidebar.caption(f"Session status: {status_label}")
        st.sidebar.caption(f"Expires at (UTC): {session.expires_at[:19].replace('T', ' ')}")


def _render_document_manager(
    db: DatabaseClient,
    session: SessionContext,
    documents: list[DocumentRecord],
) -> DocumentRecord | None:
    """Render the sidebar document selector, metadata, and delete controls."""
    st.sidebar.markdown("### 📚 Your Uploaded Documents")

    if not documents:
        st.sidebar.caption("No PDFs uploaded in this session yet.")
        return None

    doc_map = {doc.id: doc for doc in documents}
    doc_ids = list(doc_map.keys())

    # Preserve selection across reruns if still valid
    current_selected = st.session_state.get("selected_document_id")
    default_index = doc_ids.index(current_selected) if current_selected in doc_ids else 0

    selected_id = st.sidebar.radio(
        "Select a document to query:",
        options=doc_ids,
        index=default_index,
        format_func=lambda doc_id: (
            f"{doc_map[doc_id].filename} ({doc_map[doc_id].page_count}p)"
        ),
        key="selected_document_radio",
    )
    st.session_state["selected_document_id"] = selected_id
    selected_doc = doc_map[selected_id]

    st.sidebar.markdown(
        f"**Status:** `{selected_doc.status}`  \n"
        f"**Pages:** {selected_doc.page_count} | **Chunks:** {selected_doc.chunk_count}"
    )

    if st.sidebar.button("🗑️ Delete Selected Document", use_container_width=True):
        try:
            deleted = db.delete_document(session.token_hash, selected_doc.id)
            if deleted:
                st.session_state.pop("selected_document_id", None)
                st.sidebar.success(f"Deleted '{selected_doc.filename}'.")
                st.rerun()
            else:
                st.sidebar.warning("Document was already removed or expired.")
        except DatabaseError as exc:
            st.sidebar.error(f"Could not delete document: {exc}")

    return selected_doc


def _render_upload_section(
    pipeline: RAGPipeline,
    db: DatabaseClient,
    session: SessionContext,
    existing_documents: list[DocumentRecord],
    max_mb: int,
    max_pages: int,
) -> None:
    """Render PDF upload, validation, replacement option, and ingestion status."""
    st.subheader("1. Upload a PDF Document")
    st.caption(
        f"Supported format: PDF only • Maximum size: {max_mb} MB • Maximum pages: {max_pages}"
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Your PDF is extracted, chunked, and indexed exclusively for your temporary session.",
    )

    replace_target_id: str | None = None
    if uploaded_file is not None:
        st.write(
            f"**Selected file:** `{uploaded_file.name}` "
            f"({uploaded_file.size / 1024:.1f} KB)"
        )

        if existing_documents:
            replace_choice = st.selectbox(
                "Upload mode",
                options=["Add as a new document"]
                + [f"Replace: {doc.filename} ({doc.id[:8]})" for doc in existing_documents],
            )
            if replace_choice.startswith("Replace: "):
                idx = [
                    f"Replace: {doc.filename} ({doc.id[:8]})"
                    for doc in existing_documents
                ].index(replace_choice)
                replace_target_id = existing_documents[idx].id

        if st.button("Process & Index PDF", type="primary"):
            file_bytes = uploaded_file.getvalue()
            with st.status(f"Processing '{uploaded_file.name}'...", expanded=True) as status:
                try:
                    status.write("Extracting text page by page and chunking...")
                    result = pipeline.ingest_pdf(
                        session=session,
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                    )
                    if replace_target_id:
                        status.write("Removing replaced document...")
                        db.delete_document(session.token_hash, replace_target_id)

                    st.session_state["selected_document_id"] = result.document_id
                    status.update(
                        label=(
                            f"Indexed '{result.filename}' "
                            f"({result.page_count} pages, {result.chunk_count} chunks)"
                        ),
                        state="complete",
                    )
                    st.rerun()
                except (PDFValidationError, PDFExtractionError) as exc:
                    status.update(label="PDF validation failed", state="error")
                    st.error(str(exc))
                except (EmbeddingError, DatabaseError) as exc:
                    status.update(label="Processing failed", state="error")
                    st.error(f"Could not index PDF: {exc}")
                except Exception as exc:
                    status.update(label="Unexpected error", state="error")
                    st.error(f"An unexpected error occurred: {exc}")


def _render_chat_section(
    pipeline: RAGPipeline,
    db: DatabaseClient,
    session: SessionContext,
    selected_doc: DocumentRecord | None,
) -> None:
    """Render document-isolated chat history and question submission form."""
    st.subheader("2. Ask Questions About Your Document")

    if selected_doc is None:
        st.info("Upload and process a PDF above (or select one in the sidebar) to start asking questions.")
        return

    if selected_doc.status != "ready":
        st.warning(
            f"'{selected_doc.filename}' has status '{selected_doc.status}' and is not ready for queries."
        )
        return

    st.caption(f"Currently querying: **{selected_doc.filename}** (isolated to your session)")

    try:
        history = db.get_chat_history(session.token_hash, selected_doc.id)
    except DatabaseError as exc:
        st.error(f"Unable to load chat history: {exc}")
        history = []

    if not history:
        st.markdown(
            "*Try asking for a summary, key concepts explained simply, or specific details from the PDF.*"
        )
    else:
        for turn in history:
            with st.chat_message("user"):
                st.write(turn.question)
            with st.chat_message("assistant"):
                st.write(turn.answer)
                if turn.source_pages:
                    pages_str = ", ".join(str(p) for p in turn.source_pages)
                    st.caption(f"Source pages: {pages_str}")

    with st.form(key=f"qa_form_{selected_doc.id}", clear_on_submit=True):
        question = st.text_input(
            "Ask a question about this PDF:",
            placeholder="e.g., Summarize the main points or explain section 2 in simple terms",
        )
        submitted = st.form_submit_button("Ask Question", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question before submitting.")
            return

        with st.spinner("Searching your document and generating an answer..."):
            try:
                rag_answer = pipeline.answer_question(
                    session=session,
                    document_id=selected_doc.id,
                    question=question,
                    document_name=selected_doc.filename,
                )
                if not rag_answer.found_in_document:
                    st.info(rag_answer.answer)
                st.rerun()
            except (EmbeddingError, GeminiServiceError, DatabaseError) as exc:
                st.error(f"Could not generate an answer: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error during question answering: {exc}")


def main() -> None:
    """Application entrypoint."""
    st.title("📄 Smart Document Assistant")
    st.markdown(
        "Upload a PDF document and ask questions, request summaries, or get clear explanations "
        "powered by Retrieval-Augmented Generation (RAG) and Google Gemini."
    )

    cfg = load_config()
    is_valid, missing_keys = validate_config(cfg)
    if not is_valid:
        _render_privacy_sidebar(None, cfg.session_duration_hours)
        st.error(
            "Application configuration is incomplete. Missing required environment variable(s): "
            f"`{', '.join(missing_keys)}`."
        )
        st.info(
            "Add these keys to your local `.env` file (or Streamlit Community Cloud Secrets) "
            "and restart the app."
        )
        return

    try:
        db = DatabaseClient(config=cfg)
        embedding_service = EmbeddingService(config=cfg)
        gemini_service = GeminiService(config=cfg)
        pipeline = RAGPipeline(
            db=db,
            embedding_service=embedding_service,
            gemini_service=gemini_service,
            config=cfg,
        )
        session = get_or_init_streamlit_session(
            db=db,
            duration_hours=cfg.session_duration_hours,
        )
    except (DatabaseError, EmbeddingError, GeminiServiceError) as exc:
        _render_privacy_sidebar(None, cfg.session_duration_hours)
        st.error(f"Service initialization failed: {exc}")
        return

    _render_privacy_sidebar(session, cfg.session_duration_hours)

    if st.session_state.pop("sda_session_expired_notice", False):
        st.warning(
            "Your previous 24-hour temporary session expired and its documents were deleted. "
            "Please upload your PDF again to start a new session."
        )

    try:
        documents = db.list_documents(session.token_hash)
    except DatabaseError as exc:
        st.error(f"Could not load your session documents: {exc}")
        documents = []

    selected_doc = _render_document_manager(db, session, documents)

    _render_upload_section(
        pipeline=pipeline,
        db=db,
        session=session,
        existing_documents=documents,
        max_mb=cfg.max_file_size_mb,
        max_pages=cfg.max_page_count,
    )

    st.divider()
    _render_chat_section(
        pipeline=pipeline,
        db=db,
        session=session,
        selected_doc=selected_doc,
    )


if __name__ == "__main__":
    main()
