-- Smart Document Assistant: Supabase PostgreSQL + pgvector Schema
-- Run this script first in the Supabase SQL Editor.

-- 1. Enable required extensions
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Temporary anonymous sessions (no PII stored; only SHA-256 token hash)
CREATE TABLE IF NOT EXISTS public.sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_token_hash TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_token_hash
    ON public.sessions (session_token_hash);

CREATE INDEX IF NOT EXISTS idx_sessions_expires_at
    ON public.sessions (expires_at);

-- 3. Uploaded PDF document metadata (24-hour retention)
CREATE TABLE IF NOT EXISTS public.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID NOT NULL REFERENCES public.sessions(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'processing' CHECK (status IN ('processing', 'ready', 'failed')),
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_session_id
    ON public.documents (session_id);

CREATE INDEX IF NOT EXISTS idx_documents_expires_at
    ON public.documents (expires_at);

CREATE INDEX IF NOT EXISTS idx_documents_id_session
    ON public.documents (id, session_id);

-- 4. Extracted PDF text chunks + 768-dim Gemini embeddings
CREATE TABLE IF NOT EXISTS public.document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    session_id UUID NOT NULL REFERENCES public.sessions(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    page_number INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_session_document
    ON public.document_chunks (session_id, document_id);

-- HNSW cosine index for fast similarity search (768 <= 2000 pgvector limit)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON public.document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- 5. Temporary Q&A history per document & session
CREATE TABLE IF NOT EXISTS public.chat_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES public.sessions(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    source_pages INTEGER[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_history_session_doc
    ON public.chat_history (session_id, document_id, created_at);

-- 6. Row Level Security (RLS) Lockdown
-- All access goes through SECURITY DEFINER RPC functions that validate
-- session_token_hash, expires_at, and document ownership.
ALTER TABLE public.sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.chat_history ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON public.sessions FROM anon, authenticated;
REVOKE ALL ON public.documents FROM anon, authenticated;
REVOKE ALL ON public.document_chunks FROM anon, authenticated;
REVOKE ALL ON public.chat_history FROM anon, authenticated;

-- 7. Private Storage bucket for original PDFs
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
    'smart-doc-pdfs',
    'smart-doc-pdfs',
    false,
    10485760,
    ARRAY['application/pdf']
)
ON CONFLICT (id) DO NOTHING;
