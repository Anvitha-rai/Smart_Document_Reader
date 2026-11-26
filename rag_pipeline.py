"""End-to-end Retrieval-Augmented Generation (RAG) orchestration pipeline."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from config import AppConfig, load_config
from database import DatabaseClient, RetrievedChunk
from embeddings import EmbeddingService
from gemini_service import NOT_FOUND_MESSAGE, GeminiService
from pdf_reader import extract_text_from_pdf
from session_manager import SessionContext, compute_expiry_utc
from text_splitter import split_pages_into_chunks


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after successfully indexing an uploaded PDF."""

    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    storage_path: str


@dataclass(frozen=True)
class RAGAnswer:
    """Answer and source citations produced by a document-isolated RAG query."""

    answer: str
    source_pages: list[int]
    retrieved_chunks: list[RetrievedChunk]
    found_in_document: bool


def _sanitize_filename(filename: str) -> str:
    """Keep storage object keys safe and clean while preserving display filename in DB."""
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", filename.strip())
    return clean or "document.pdf"


class RAGPipeline:
    """Coordinates PDF ingestion and strictly isolated question answering."""

    def __init__(
        self,
        db: DatabaseClient,
        embedding_service: EmbeddingService,
        gemini_service: GeminiService,
        config: AppConfig | None = None,
    ):
        self.db = db
        self.embedding_service = embedding_service
        self.gemini_service = gemini_service
        self.config = config or load_config()

    def ingest_pdf(
        self,
        session: SessionContext,
        file_bytes: bytes,
        filename: str,
    ) -> IngestionResult:
        """Extract PDF text, chunk it, generate embeddings, and store everything in Supabase."""
        extraction = extract_text_from_pdf(
            file_bytes=file_bytes,
            filename=filename,
            max_size_bytes=self.config.max_file_size_bytes,
            max_pages=self.config.max_page_count,
        )

        safe_name = _sanitize_filename(extraction.filename)
        storage_path = f"{session.session_id}/{uuid.uuid4().hex}_{safe_name}"
        expires_at = compute_expiry_utc(self.config.session_duration_hours)

        # Upload original PDF bytes to private Supabase Storage
        self.db.upload_pdf_to_storage(storage_path, file_bytes)

        document_id: str | None = None
        try:
            document_id = self.db.create_document(
                session_token_hash=session.token_hash,
                filename=extraction.filename,
                storage_path=storage_path,
                page_count=extraction.page_count,
                expires_at=expires_at,
            )

            chunks = split_pages_into_chunks(
                pages=extraction.pages,
                document_id=document_id,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )

            embeddings = self.embedding_service.embed_documents(
                [chunk.chunk_text for chunk in chunks]
            )

            inserted_count = self.db.insert_chunks(
                session_token_hash=session.token_hash,
                document_id=document_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            self.db.finalize_document(
                session_token_hash=session.token_hash,
                document_id=document_id,
                chunk_count=inserted_count,
                status="ready",
            )

            return IngestionResult(
                document_id=document_id,
                filename=extraction.filename,
                page_count=extraction.page_count,
                chunk_count=inserted_count,
                storage_path=storage_path,
            )
        except Exception:
            # Clean up partial storage & DB state so failed uploads leave no leftovers
            if document_id is not None:
                try:
                    self.db.delete_document(session.token_hash, document_id)
                except Exception:
                    try:
                        self.db.finalize_document(
                            session.token_hash, document_id, 0, "failed"
                        )
                    except Exception:
                        pass
            else:
                try:
                    self.db.delete_pdf_from_storage([storage_path])
                except Exception:
                    pass
            raise

    def answer_question(
        self,
        session: SessionContext,
        document_id: str,
        question: str,
        document_name: str = "",
        save_history: bool = True,
    ) -> RAGAnswer:
        """Retrieve relevant chunks for ONE document in ONE session and generate an answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a question.")
        if not document_id:
            raise ValueError("Please select a document before asking a question.")

        # 1. Embed the user's question on the fly (never persisted in DB)
        query_embedding = self.embedding_service.embed_query(cleaned_question)

        # 2. Strictly isolated pgvector search (enforces session_token_hash + document_id)
        retrieved_chunks = self.db.match_chunks(
            session_token_hash=session.token_hash,
            document_id=document_id,
            query_embedding=query_embedding,
            top_k=self.config.top_k_results,
        )

        # 3. Load temporary chat history for follow-up context
        chat_history = self.db.get_chat_history(
            session_token_hash=session.token_hash,
            document_id=document_id,
        )

        # 4. Generate grounded response via Gemini
        answer_text = self.gemini_service.generate_answer(
            question=cleaned_question,
            retrieved_chunks=retrieved_chunks,
            chat_history=chat_history,
            document_name=document_name,
        )

        not_found = (
            not retrieved_chunks
            or NOT_FOUND_MESSAGE.lower() in answer_text.lower()
            or "could not find information" in answer_text.lower()
        )
        source_pages = (
            []
            if not_found
            else sorted({chunk.page_number for chunk in retrieved_chunks})
        )

        if save_history:
            self.db.save_chat_message(
                session_token_hash=session.token_hash,
                document_id=document_id,
                question=cleaned_question,
                answer=answer_text,
                source_pages=source_pages,
            )

        return RAGAnswer(
            answer=answer_text,
            source_pages=source_pages,
            retrieved_chunks=retrieved_chunks,
            found_in_document=not not_found,
        )
