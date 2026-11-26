"""Unit tests for embeddings, gemini_service, and end-to-end rag_pipeline."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from unittest.mock import patch

from config import AppConfig
from database import DatabaseClient, RetrievedChunk
from embeddings import EmbeddingError, EmbeddingService
from gemini_service import GeminiService, GeminiServiceError, NOT_FOUND_MESSAGE
from rag_pipeline import RAGPipeline
from session_manager import resolve_or_create_session
from tests.test_pdf_and_splitter import _make_pdf_bytes
from tests.test_session_and_database import _FakeSupabaseClient


class _FakeGenAIModels:
    def __init__(self):
        self.embed_calls = []
        self.generate_calls = []

    def embed_content(self, model, contents, config=None):
        self.embed_calls.append((model, contents, config))
        dim = getattr(config, "output_dimensionality", 768)
        vectors = []
        for text in contents:
            # Deterministic simple vector based on keyword presence
            v = [0.0] * dim
            lower = text.lower()
            v[0] = 1.0 if "python" in lower else 0.1
            v[1] = 1.0 if "java" in lower else 0.1
            v[2] = 0.5
            vectors.append(SimpleNamespace(values=v))
        return SimpleNamespace(embeddings=vectors)

    def generate_content(self, model, contents, config=None):
        self.generate_calls.append((model, contents, config))
        context_part = contents.split("Current User Question:")[0].lower()
        if "python uses indentation" in context_part:
            return SimpleNamespace(
                text="Python is a dynamically typed language using indentation (Page 1)."
            )
        return SimpleNamespace(text=NOT_FOUND_MESSAGE)


class _FakeGenAIClient:
    def __init__(self):
        self.models = _FakeGenAIModels()


class _PipelineFakeDB(DatabaseClient):
    """Extends FakeSupabase behavior in memory for full ingest + query testing."""

    def __init__(self, config: AppConfig):
        self._fake = _FakeSupabaseClient()
        super().__init__(config=config, client=self._fake)
        self._doc_counter = 0
        self._history = {}

    def create_document(
        self, session_token_hash, filename, storage_path, page_count, expires_at
    ):
        sess = self._fake.sessions[session_token_hash]
        self._doc_counter += 1
        doc_id = f"doc-{self._doc_counter}"
        self._fake.documents[doc_id] = {
            "id": doc_id,
            "session_id": sess["id"],
            "filename": filename,
            "storage_path": storage_path,
            "page_count": page_count,
            "chunk_count": 0,
            "status": "processing",
        }
        return doc_id

    def insert_chunks(
        self, session_token_hash, document_id, chunks, embeddings, batch_size=50
    ):
        sess = self._fake.sessions[session_token_hash]
        for chunk, emb in zip(chunks, embeddings):
            self._fake.chunks.append(
                {
                    "id": len(self._fake.chunks) + 1,
                    "document_id": document_id,
                    "session_id": sess["id"],
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.chunk_text,
                    "similarity": 0.95,
                    "embedding": emb,
                }
            )
        return len(chunks)

    def finalize_document(self, session_token_hash, document_id, chunk_count, status):
        self._fake.documents[document_id]["chunk_count"] = chunk_count
        self._fake.documents[document_id]["status"] = status

    def save_chat_message(
        self, session_token_hash, document_id, question, answer, source_pages
    ):
        self._history.setdefault((session_token_hash, document_id), []).append(
            {
                "question": question,
                "answer": answer,
                "source_pages": source_pages,
                "created_at": "2026-11-26T00:00:00Z",
            }
        )

    def get_chat_history(self, session_token_hash, document_id):
        from database import ChatMessageRecord

        rows = self._history.get((session_token_hash, document_id), [])
        return [
            ChatMessageRecord(
                question=r["question"],
                answer=r["answer"],
                source_pages=r["source_pages"],
                created_at=r["created_at"],
            )
            for r in rows
        ]


def _cfg(api_key: str = "fake-gemini-key") -> AppConfig:
    return AppConfig(
        gemini_api_key=api_key,
        supabase_url="https://example.supabase.co",
        supabase_key="fake-supabase-key",
        supabase_storage_bucket="smart-doc-pdfs",
        gemini_chat_model="gemini-3.8-flash",
        gemini_fallback_models=(),
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimension=768,
        max_file_size_mb=10,
        max_page_count=100,
        chunk_size=500,
        chunk_overlap=100,
        top_k_results=3,
        session_duration_hours=24,
    )


class TestRAGPipeline(unittest.TestCase):
    def test_missing_gemini_key_raises_friendly_errors(self):
        cfg = _cfg(api_key="")
        with self.assertRaises(EmbeddingError):
            EmbeddingService(config=cfg)
        with self.assertRaises(GeminiServiceError):
            GeminiService(config=cfg)

    def test_embedding_normalization_and_query(self):
        fake_ai = _FakeGenAIClient()
        emb_service = EmbeddingService(config=_cfg(), client=fake_ai)

        doc_vecs = emb_service.embed_documents(["Python lists and tuples"])
        self.assertEqual(len(doc_vecs), 1)
        self.assertEqual(len(doc_vecs[0]), 768)
        norm_sq = sum(x * x for x in doc_vecs[0])
        self.assertAlmostEqual(norm_sq, 1.0, places=5)

        q_vec = emb_service.embed_query("What are Python lists?")
        self.assertEqual(len(q_vec), 768)
        self.assertEqual(fake_ai.models.embed_calls[-1][2].task_type, "RETRIEVAL_QUERY")

    def test_end_to_end_ingest_and_isolated_qa(self):
        cfg = _cfg()
        db = _PipelineFakeDB(cfg)
        fake_ai = _FakeGenAIClient()
        pipeline = RAGPipeline(
            db=db,
            embedding_service=EmbeddingService(config=cfg, client=fake_ai),
            gemini_service=GeminiService(config=cfg, client=fake_ai),
            config=cfg,
        )

        # User A uploads Python_Notes.pdf
        _, sess_a = resolve_or_create_session(db, None)
        python_pdf = _make_pdf_bytes(
            ["Python uses indentation to define code blocks."]
        )
        res_a = pipeline.ingest_pdf(sess_a, python_pdf, "Python_Notes.pdf")
        self.assertEqual(res_a.page_count, 1)
        self.assertGreaterEqual(res_a.chunk_count, 1)

        # User B uploads Java_Notes.pdf
        _, sess_b = resolve_or_create_session(db, None)
        java_pdf = _make_pdf_bytes(
            ["Java compiles source code into JVM bytecode."]
        )
        res_b = pipeline.ingest_pdf(sess_b, java_pdf, "Java_Notes.pdf")

        # User A asks about Python -> gets grounded answer + page citation
        ans_a = pipeline.answer_question(
            sess_a, res_a.document_id, "How does Python define blocks?", "Python_Notes.pdf"
        )
        self.assertTrue(ans_a.found_in_document)
        self.assertIn("Python", ans_a.answer)
        self.assertEqual(ans_a.source_pages, [1])

        # User B asks about Python inside Java_Notes -> no chunks from Python_Notes leak!
        ans_b = pipeline.answer_question(
            sess_b, res_b.document_id, "How does Python define blocks?", "Java_Notes.pdf"
        )
        self.assertFalse(ans_b.found_in_document)
        self.assertEqual(ans_b.answer, NOT_FOUND_MESSAGE)
        self.assertEqual(ans_b.source_pages, [])

        # User A trying to query User B's document_id directly receives no chunks
        cross_ans = pipeline.answer_question(
            sess_a, res_b.document_id, "What is JVM bytecode?", "Java_Notes.pdf"
        )
        self.assertFalse(cross_ans.found_in_document)
        self.assertEqual(cross_ans.retrieved_chunks, [])

    def test_transient_503_retries_and_succeeds(self):
        class _FlakyModels:
            def __init__(self):
                self.attempts = 0

            def generate_content(self, model, contents, config=None):
                self.attempts += 1
                if self.attempts < 3:
                    raise RuntimeError("503 UNAVAILABLE. high demand")
                return SimpleNamespace(text="Recovered answer (Page 1).")

        flaky_client = SimpleNamespace(models=_FlakyModels())
        service = GeminiService(config=_cfg(), client=flaky_client)
        chunks = [RetrievedChunk(1, "doc-1", 1, 0, "Sample text", 0.9)]

        with patch("config.time.sleep", return_value=None):
            ans = service.generate_answer("Summarize", chunks)

        self.assertEqual(flaky_client.models.attempts, 3)
        self.assertIn("Recovered answer", ans)

    def test_persistent_503_raises_friendly_error(self):
        class _AlwaysBusyModels:
            def generate_content(self, model, contents, config=None):
                raise RuntimeError("503 UNAVAILABLE. high demand")

        busy_client = SimpleNamespace(models=_AlwaysBusyModels())
        service = GeminiService(config=_cfg(), client=busy_client)
        chunks = [RetrievedChunk(1, "doc-1", 1, 0, "Sample text", 0.9)]

        with patch("config.time.sleep", return_value=None):
            with self.assertRaises(GeminiServiceError) as ctx:
                service.generate_answer("Summarize", chunks)

        self.assertIn("temporarily experiencing high demand", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
