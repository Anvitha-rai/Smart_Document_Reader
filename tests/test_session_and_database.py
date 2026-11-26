"""Unit tests for session_manager, database, and cleanup modules."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from cleanup import cleanup_expired_data
from config import AppConfig
from database import DatabaseClient, DatabaseError, format_pgvector
from session_manager import (
    generate_session_token,
    hash_session_token,
    resolve_or_create_session,
)
from text_splitter import TextChunk


class _FakeStorageBucket:
    def __init__(self):
        self.uploaded = {}
        self.removed_batches = []

    def upload(self, path, file, file_options=None):
        self.uploaded[path] = file

    def remove(self, paths):
        self.removed_batches.append(list(paths))
        for p in paths:
            self.uploaded.pop(p, None)


class _FakeStorage:
    def __init__(self):
        self.bucket = _FakeStorageBucket()

    def from_(self, bucket_name):
        return self.bucket


class _FakeRpcCall:
    def __init__(self, data):
        self._data = data

    def execute(self):
        return SimpleNamespace(data=self._data)


class _FakeSupabaseClient:
    """In-memory mock of Supabase RPC + Storage enforcing session & document isolation."""

    def __init__(self):
        self.storage = _FakeStorage()
        self.sessions = {}  # token_hash -> dict
        self.documents = {}  # doc_id -> dict
        self.chunks = []
        self.expired_paths = []
        self.calls = []

    def rpc(self, fn_name, params):
        self.calls.append((fn_name, params))

        if fn_name == "get_valid_session":
            rec = self.sessions.get(params["p_session_token_hash"])
            if rec and not rec.get("expired", False):
                return _FakeRpcCall([rec])
            return _FakeRpcCall([])

        if fn_name == "get_or_create_session":
            th = params["p_session_token_hash"]
            rec = {
                "id": f"sess-{len(self.sessions) + 1}",
                "created_at": "2026-11-26T00:00:00Z",
                "expires_at": params["p_expires_at"],
                "expired": False,
            }
            self.sessions[th] = rec
            return _FakeRpcCall([rec])

        if fn_name == "insert_document_chunks":
            return _FakeRpcCall(len(params["p_chunks"]))

        if fn_name == "match_document_chunks":
            th = params["p_session_token_hash"]
            doc_id = params["p_document_id"]
            sess = self.sessions.get(th)
            if not sess or sess.get("expired", False):
                return _FakeRpcCall([])
            doc = self.documents.get(doc_id)
            if not doc or doc["session_id"] != sess["id"]:
                return _FakeRpcCall([])
            matches = [
                c for c in self.chunks if c["document_id"] == doc_id and c["session_id"] == sess["id"]
            ]
            return _FakeRpcCall(matches[: params.get("p_match_count", 5)])

        if fn_name == "delete_session_document":
            th = params["p_session_token_hash"]
            doc_id = params["p_document_id"]
            sess = self.sessions.get(th)
            doc = self.documents.get(doc_id)
            if not sess or not doc or doc["session_id"] != sess["id"]:
                return _FakeRpcCall(None)
            self.documents.pop(doc_id)
            return _FakeRpcCall(doc["storage_path"])

        if fn_name == "get_expired_storage_paths":
            return _FakeRpcCall([{"storage_path": p} for p in self.expired_paths])

        if fn_name == "cleanup_expired_sessions":
            count = len(self.expired_paths)
            self.expired_paths.clear()
            return _FakeRpcCall(count)

        return _FakeRpcCall([])


def _test_config() -> AppConfig:
    return AppConfig(
        gemini_api_key="test-key",
        supabase_url="https://example.supabase.co",
        supabase_key="test-supabase-key",
        supabase_storage_bucket="smart-doc-pdfs",
        gemini_chat_model="gemini-3.8-flash",
        gemini_fallback_models=(),
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimension=768,
        max_file_size_mb=10,
        max_page_count=100,
        chunk_size=1000,
        chunk_overlap=200,
        top_k_results=5,
        session_duration_hours=24,
    )


class TestSessionDatabaseAndCleanup(unittest.TestCase):
    def test_token_generation_and_hashing(self):
        t1 = generate_session_token()
        t2 = generate_session_token()
        self.assertNotEqual(t1, t2)
        self.assertGreaterEqual(len(t1), 32)

        h1 = hash_session_token(t1)
        self.assertEqual(len(h1), 64)
        self.assertNotEqual(h1, t1)
        self.assertEqual(h1, hash_session_token(t1))

    def test_session_creation_restoration_and_expiry_rotation(self):
        fake = _FakeSupabaseClient()
        db = DatabaseClient(config=_test_config(), client=fake)

        # New visitor gets a token and session
        token1, ctx1 = resolve_or_create_session(db, existing_token=None, duration_hours=24)
        self.assertFalse(ctx1.restored)
        self.assertFalse(ctx1.previous_expired)
        self.assertIn(hash_session_token(token1), fake.sessions)

        # Returning visitor within 24h restores same session
        token2, ctx2 = resolve_or_create_session(db, existing_token=token1, duration_hours=24)
        self.assertEqual(token2, token1)
        self.assertEqual(ctx2.session_id, ctx1.session_id)
        self.assertTrue(ctx2.restored)
        self.assertFalse(ctx2.previous_expired)

        # After expiry (>24h), old token rotates to a new session with previous_expired=True
        fake.sessions[hash_session_token(token1)]["expired"] = True
        token3, ctx3 = resolve_or_create_session(db, existing_token=token1, duration_hours=24)
        self.assertNotEqual(token3, token1)
        self.assertFalse(ctx3.restored)
        self.assertTrue(ctx3.previous_expired)

    def test_document_isolation_across_sessions_and_docs(self):
        fake = _FakeSupabaseClient()
        db = DatabaseClient(config=_test_config(), client=fake)

        tok_a, ctx_a = resolve_or_create_session(db, None)
        tok_b, ctx_b = resolve_or_create_session(db, None)

        fake.documents["doc-python"] = {
            "id": "doc-python",
            "session_id": ctx_a.session_id,
            "storage_path": "sess1/doc-python.pdf",
        }
        fake.documents["doc-java"] = {
            "id": "doc-java",
            "session_id": ctx_b.session_id,
            "storage_path": "sess2/doc-java.pdf",
        }
        fake.chunks = [
            {
                "id": 1,
                "document_id": "doc-python",
                "session_id": ctx_a.session_id,
                "page_number": 1,
                "chunk_index": 0,
                "chunk_text": "Python uses indentation.",
                "similarity": 0.92,
            },
            {
                "id": 2,
                "document_id": "doc-java",
                "session_id": ctx_b.session_id,
                "page_number": 1,
                "chunk_index": 0,
                "chunk_text": "Java uses JVM bytecode.",
                "similarity": 0.91,
            },
        ]

        # Session A cannot retrieve Session B's doc-java
        cross_results = db.match_chunks(
            ctx_a.token_hash, "doc-java", [0.1, 0.2], top_k=5
        )
        self.assertEqual(cross_results, [])

        # Session A retrieves only its own doc-python
        own_results = db.match_chunks(
            ctx_a.token_hash, "doc-python", [0.1, 0.2], top_k=5
        )
        self.assertEqual(len(own_results), 1)
        self.assertIn("Python", own_results[0].chunk_text)

        # Session A cannot delete Session B's document
        self.assertFalse(db.delete_document(ctx_a.token_hash, "doc-java"))
        self.assertIn("doc-java", fake.documents)

    def test_insert_chunks_batches_and_formats_pgvector(self):
        fake = _FakeSupabaseClient()
        db = DatabaseClient(config=_test_config(), client=fake)
        chunks = [
            TextChunk("doc-1", 1, i, f"chunk {i}") for i in range(3)
        ]
        embs = [[0.5, 0.25] for _ in range(3)]
        inserted = db.insert_chunks("hash", "doc-1", chunks, embs, batch_size=2)
        self.assertEqual(inserted, 3)
        self.assertEqual(format_pgvector([0.5, 0.25]), "[0.50000000,0.25000000]")

    def test_cleanup_removes_storage_and_db_records(self):
        fake = _FakeSupabaseClient()
        fake.storage.bucket.uploaded["s1/old.pdf"] = b"pdf-bytes"
        fake.expired_paths = ["s1/old.pdf"]
        db = DatabaseClient(config=_test_config(), client=fake)

        summary = cleanup_expired_data(db, batch_size=10)
        self.assertEqual(summary.deleted_storage_files, 1)
        self.assertEqual(summary.deleted_db_records, 1)
        self.assertNotIn("s1/old.pdf", fake.storage.bucket.uploaded)

    def test_missing_supabase_credentials_raises_friendly_error(self):
        cfg = AppConfig(
            gemini_api_key="",
            supabase_url="",
            supabase_key="",
            supabase_storage_bucket="smart-doc-pdfs",
            gemini_chat_model="gemini-3.8-flash",
            gemini_fallback_models=(),
            gemini_embedding_model="gemini-embedding-001",
            embedding_dimension=768,
            max_file_size_mb=10,
            max_page_count=100,
            chunk_size=1000,
            chunk_overlap=200,
            top_k_results=5,
            session_duration_hours=24,
        )
        with self.assertRaises(DatabaseError):
            DatabaseClient(config=cfg)


if __name__ == "__main__":
    unittest.main()
