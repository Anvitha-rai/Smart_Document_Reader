"""Server-side Supabase PostgreSQL (pgvector) and Storage integration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from supabase import Client, create_client

from config import AppConfig, load_config

if TYPE_CHECKING:
    from text_splitter import TextChunk


class DatabaseError(RuntimeError):
    """Raised when a Supabase database or storage operation fails."""


@dataclass(frozen=True)
class SessionRecord:
    """Validated temporary session metadata from Supabase."""

    id: str
    created_at: str
    expires_at: str


@dataclass(frozen=True)
class DocumentRecord:
    """Metadata for an uploaded PDF document inside a session."""

    id: str
    filename: str
    storage_path: str
    page_count: int
    chunk_count: int
    status: str
    uploaded_at: str
    expires_at: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Similarity-matched chunk returned by pgvector search."""

    id: int
    document_id: str
    page_number: int
    chunk_index: int
    chunk_text: str
    similarity: float


@dataclass(frozen=True)
class ChatMessageRecord:
    """Temporary chat Q&A turn stored for a document in a session."""

    question: str
    answer: str
    source_pages: list[int]
    created_at: str


def format_pgvector(values: list[float]) -> str:
    """Format a Python float list as a pgvector literal string '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


class DatabaseClient:
    """Encapsulates all session-isolated Supabase RPC and Storage operations."""

    def __init__(self, config: AppConfig | None = None, client: Client | None = None):
        self.config = config or load_config()
        if client is not None:
            self.client = client
        else:
            if not self.config.supabase_url or not self.config.supabase_key:
                raise DatabaseError(
                    "Supabase credentials are missing. Set SUPABASE_URL and SUPABASE_KEY."
                )
            self.client = create_client(
                self.config.supabase_url,
                self.config.supabase_key,
            )

    def _rpc(self, fn_name: str, params: dict[str, Any] | None = None) -> Any:
        try:
            response = self.client.rpc(fn_name, params or {}).execute()
            return response.data
        except Exception as exc:
            raise DatabaseError(f"Database RPC '{fn_name}' failed: {exc}") from exc

    def get_valid_session(self, session_token_hash: str) -> SessionRecord | None:
        """Return active session metadata if token hash exists and has not expired."""
        rows = self._rpc(
            "get_valid_session",
            {"p_session_token_hash": session_token_hash},
        )
        if not rows:
            return None
        row = rows[0]
        return SessionRecord(
            id=str(row["id"]),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
        )

    def get_or_create_session(
        self, session_token_hash: str, expires_at: datetime
    ) -> SessionRecord:
        """Create a temporary session or return the existing valid one."""
        rows = self._rpc(
            "get_or_create_session",
            {
                "p_session_token_hash": session_token_hash,
                "p_expires_at": expires_at.isoformat(),
            },
        )
        if not rows:
            raise DatabaseError("Failed to create or retrieve temporary session.")
        row = rows[0]
        return SessionRecord(
            id=str(row["id"]),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
        )

    def upload_pdf_to_storage(self, storage_path: str, pdf_bytes: bytes) -> None:
        """Upload raw PDF bytes to the private Supabase Storage bucket."""
        try:
            self.client.storage.from_(self.config.supabase_storage_bucket).upload(
                path=storage_path,
                file=pdf_bytes,
                file_options={"content-type": "application/pdf", "upsert": "true"},
            )
        except Exception as exc:
            raise DatabaseError(f"Failed to upload PDF to storage: {exc}") from exc

    def delete_pdf_from_storage(self, storage_paths: list[str]) -> None:
        """Remove one or more PDF files from Supabase Storage."""
        clean_paths = [p for p in storage_paths if p]
        if not clean_paths:
            return
        try:
            self.client.storage.from_(self.config.supabase_storage_bucket).remove(
                clean_paths
            )
        except Exception as exc:
            raise DatabaseError(f"Failed to delete PDF(s) from storage: {exc}") from exc

    def create_document(
        self,
        session_token_hash: str,
        filename: str,
        storage_path: str,
        page_count: int,
        expires_at: datetime,
    ) -> str:
        """Register a new document record under the validated session."""
        doc_id = self._rpc(
            "create_document_record",
            {
                "p_session_token_hash": session_token_hash,
                "p_filename": filename,
                "p_storage_path": storage_path,
                "p_page_count": page_count,
                "p_expires_at": expires_at.isoformat(),
            },
        )
        if not doc_id:
            raise DatabaseError("Database did not return a document ID.")
        return str(doc_id)

    def insert_chunks(
        self,
        session_token_hash: str,
        document_id: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        batch_size: int = 50,
    ) -> int:
        """Store chunk texts and vector embeddings in batches for a document."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            return 0

        total_inserted = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]
            payload = [
                {
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.chunk_text,
                    "page_number": chunk.page_number,
                    "embedding": format_pgvector(emb),
                }
                for chunk, emb in zip(batch_chunks, batch_embs)
            ]
            inserted = self._rpc(
                "insert_document_chunks",
                {
                    "p_session_token_hash": session_token_hash,
                    "p_document_id": document_id,
                    "p_chunks": payload,
                },
            )
            total_inserted += int(inserted or 0)

        return total_inserted

    def finalize_document(
        self,
        session_token_hash: str,
        document_id: str,
        chunk_count: int,
        status: str,
    ) -> None:
        """Update document processing status ('ready' or 'failed') and chunk count."""
        self._rpc(
            "finalize_document_record",
            {
                "p_session_token_hash": session_token_hash,
                "p_document_id": document_id,
                "p_chunk_count": chunk_count,
                "p_status": status,
            },
        )

    def list_documents(self, session_token_hash: str) -> list[DocumentRecord]:
        """List non-expired documents belonging strictly to the caller's session."""
        rows = self._rpc(
            "list_session_documents",
            {"p_session_token_hash": session_token_hash},
        )
        return [
            DocumentRecord(
                id=str(row["id"]),
                filename=str(row["filename"]),
                storage_path=str(row["storage_path"]),
                page_count=int(row["page_count"]),
                chunk_count=int(row["chunk_count"]),
                status=str(row["status"]),
                uploaded_at=str(row["uploaded_at"]),
                expires_at=str(row["expires_at"]),
            )
            for row in (rows or [])
        ]

    def delete_document(self, session_token_hash: str, document_id: str) -> bool:
        """Delete a document owned by the session from both DB and Supabase Storage."""
        storage_path = self._rpc(
            "delete_session_document",
            {
                "p_session_token_hash": session_token_hash,
                "p_document_id": document_id,
            },
        )
        if not storage_path:
            return False

        self.delete_pdf_from_storage([str(storage_path)])
        return True

    def match_chunks(
        self,
        session_token_hash: str,
        document_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks strictly scoped to (session_token_hash, document_id)."""
        rows = self._rpc(
            "match_document_chunks",
            {
                "p_session_token_hash": session_token_hash,
                "p_document_id": document_id,
                "p_query_embedding": format_pgvector(query_embedding),
                "p_match_count": top_k,
            },
        )
        return [
            RetrievedChunk(
                id=int(row["id"]),
                document_id=str(row["document_id"]),
                page_number=int(row["page_number"]),
                chunk_index=int(row["chunk_index"]),
                chunk_text=str(row["chunk_text"]),
                similarity=float(row["similarity"]),
            )
            for row in (rows or [])
        ]

    def save_chat_message(
        self,
        session_token_hash: str,
        document_id: str,
        question: str,
        answer: str,
        source_pages: list[int],
    ) -> None:
        """Persist a Q&A turn in temporary chat history for the session document."""
        self._rpc(
            "save_chat_message",
            {
                "p_session_token_hash": session_token_hash,
                "p_document_id": document_id,
                "p_question": question,
                "p_answer": answer,
                "p_source_pages": source_pages,
            },
        )

    def get_chat_history(
        self, session_token_hash: str, document_id: str
    ) -> list[ChatMessageRecord]:
        """Load temporary Q&A history for an authorized document."""
        rows = self._rpc(
            "get_document_chat_history",
            {
                "p_session_token_hash": session_token_hash,
                "p_document_id": document_id,
            },
        )
        return [
            ChatMessageRecord(
                question=str(row["question"]),
                answer=str(row["answer"]),
                source_pages=[int(p) for p in (row.get("source_pages") or [])],
                created_at=str(row["created_at"]),
            )
            for row in (rows or [])
        ]

    def get_expired_storage_paths(self) -> list[str]:
        """Fetch storage paths for all expired documents (for cleanup jobs)."""
        rows = self._rpc("get_expired_storage_paths")
        return [str(row["storage_path"]) for row in (rows or []) if row.get("storage_path")]

    def cleanup_expired_sessions(self) -> int:
        """Delete expired documents and sessions in PostgreSQL (cascades chunks/history)."""
        deleted = self._rpc("cleanup_expired_sessions")
        return int(deleted or 0)
