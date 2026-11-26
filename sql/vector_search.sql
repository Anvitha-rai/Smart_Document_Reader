-- Smart Document Assistant: Session-Isolated Database & Vector Search RPCs
-- Run this script after schema.sql in the Supabase SQL Editor.

-- 1. Create or validate a temporary session by SHA-256 token hash
CREATE OR REPLACE FUNCTION public.get_or_create_session(
    p_session_token_hash TEXT,
    p_expires_at TIMESTAMPTZ
)
RETURNS TABLE (
    id UUID,
    created_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
BEGIN
    DELETE FROM public.sessions s
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at <= now();

    INSERT INTO public.sessions (session_token_hash, expires_at)
    VALUES (p_session_token_hash, p_expires_at)
    ON CONFLICT (session_token_hash) DO NOTHING;

    RETURN QUERY
    SELECT s.id, s.created_at, s.expires_at
    FROM public.sessions s
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at > now();
END;
$$;

-- 2. Validate an existing session token hash without auto-creating one
CREATE OR REPLACE FUNCTION public.get_valid_session(
    p_session_token_hash TEXT
)
RETURNS TABLE (
    id UUID,
    created_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT s.id, s.created_at, s.expires_at
    FROM public.sessions s
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at > now();
$$;

-- 3. Create a document record inside a valid session
CREATE OR REPLACE FUNCTION public.create_document_record(
    p_session_token_hash TEXT,
    p_filename TEXT,
    p_storage_path TEXT,
    p_page_count INTEGER,
    p_expires_at TIMESTAMPTZ
)
RETURNS UUID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_session_id UUID;
    v_document_id UUID;
BEGIN
    SELECT s.id INTO v_session_id
    FROM public.sessions s
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at > now();

    IF v_session_id IS NULL THEN
        RAISE EXCEPTION 'Invalid or expired session.';
    END IF;

    INSERT INTO public.documents (
        session_id,
        filename,
        storage_path,
        page_count,
        status,
        expires_at
    )
    VALUES (
        v_session_id,
        p_filename,
        p_storage_path,
        p_page_count,
        'processing',
        p_expires_at
    )
    RETURNING id INTO v_document_id;

    RETURN v_document_id;
END;
$$;

-- 4. Insert chunks + embeddings for a document owned by the active session
CREATE OR REPLACE FUNCTION public.insert_document_chunks(
    p_session_token_hash TEXT,
    p_document_id UUID,
    p_chunks JSONB
)
RETURNS INTEGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_session_id UUID;
    v_inserted INTEGER := 0;
BEGIN
    SELECT d.session_id INTO v_session_id
    FROM public.documents d
    INNER JOIN public.sessions s ON s.id = d.session_id
    WHERE d.id = p_document_id
      AND s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
      AND d.expires_at > now();

    IF v_session_id IS NULL THEN
        RAISE EXCEPTION 'Document not found or session expired.';
    END IF;

    INSERT INTO public.document_chunks (
        document_id,
        session_id,
        chunk_index,
        chunk_text,
        embedding,
        page_number
    )
    SELECT
        p_document_id,
        v_session_id,
        (item->>'chunk_index')::INTEGER,
        item->>'chunk_text',
        (item->>'embedding')::vector(768),
        (item->>'page_number')::INTEGER
    FROM jsonb_array_elements(p_chunks) AS item;

    GET DIAGNOSTICS v_inserted = ROW_COUNT;
    RETURN v_inserted;
END;
$$;

-- 5. Update document status & chunk count after processing
CREATE OR REPLACE FUNCTION public.finalize_document_record(
    p_session_token_hash TEXT,
    p_document_id UUID,
    p_chunk_count INTEGER,
    p_status TEXT
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
BEGIN
    UPDATE public.documents d
    SET chunk_count = p_chunk_count,
        status = p_status
    FROM public.sessions s
    WHERE d.id = p_document_id
      AND d.session_id = s.id
      AND s.session_token_hash = p_session_token_hash
      AND s.expires_at > now();

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document not found or session expired.';
    END IF;
END;
$$;

-- 6. List only the documents belonging to the caller's valid session
CREATE OR REPLACE FUNCTION public.list_session_documents(
    p_session_token_hash TEXT
)
RETURNS TABLE (
    id UUID,
    filename TEXT,
    storage_path TEXT,
    page_count INTEGER,
    chunk_count INTEGER,
    status TEXT,
    uploaded_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT
        d.id,
        d.filename,
        d.storage_path,
        d.page_count,
        d.chunk_count,
        d.status,
        d.uploaded_at,
        d.expires_at
    FROM public.documents d
    INNER JOIN public.sessions s ON s.id = d.session_id
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
      AND d.expires_at > now()
    ORDER BY d.uploaded_at DESC;
$$;

-- 7. Delete a specific document owned by the caller's session and return storage_path
CREATE OR REPLACE FUNCTION public.delete_session_document(
    p_session_token_hash TEXT,
    p_document_id UUID
)
RETURNS TEXT
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_storage_path TEXT;
BEGIN
    DELETE FROM public.documents d
    USING public.sessions s
    WHERE d.id = p_document_id
      AND d.session_id = s.id
      AND s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
    RETURNING d.storage_path INTO v_storage_path;

    RETURN v_storage_path;
END;
$$;

-- 8. STRICTLY ISOLATED Vector Similarity Search (cosine similarity)
-- Enforces BOTH session_token_hash (unexpired) AND document_id ownership.
CREATE OR REPLACE FUNCTION public.match_document_chunks(
    p_session_token_hash TEXT,
    p_document_id UUID,
    p_query_embedding vector(768),
    p_match_count INTEGER DEFAULT 5
)
RETURNS TABLE (
    id BIGINT,
    document_id UUID,
    page_number INTEGER,
    chunk_index INTEGER,
    chunk_text TEXT,
    similarity DOUBLE PRECISION
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT
        c.id,
        c.document_id,
        c.page_number,
        c.chunk_index,
        c.chunk_text,
        1 - (c.embedding <=> p_query_embedding) AS similarity
    FROM public.document_chunks c
    INNER JOIN public.documents d ON d.id = c.document_id
    INNER JOIN public.sessions s ON s.id = d.session_id
    WHERE s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
      AND d.id = p_document_id
      AND d.session_id = s.id
      AND d.expires_at > now()
      AND d.status = 'ready'
      AND c.session_id = s.id
      AND c.document_id = d.id
    ORDER BY c.embedding <=> p_query_embedding ASC
    LIMIT LEAST(GREATEST(p_match_count, 1), 20);
$$;

-- 9. Save temporary chat Q&A history for an authorized document
CREATE OR REPLACE FUNCTION public.save_chat_message(
    p_session_token_hash TEXT,
    p_document_id UUID,
    p_question TEXT,
    p_answer TEXT,
    p_source_pages INTEGER[]
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_session_id UUID;
BEGIN
    SELECT d.session_id INTO v_session_id
    FROM public.documents d
    INNER JOIN public.sessions s ON s.id = d.session_id
    WHERE d.id = p_document_id
      AND s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
      AND d.expires_at > now();

    IF v_session_id IS NULL THEN
        RAISE EXCEPTION 'Document not found or session expired.';
    END IF;

    INSERT INTO public.chat_history (
        session_id,
        document_id,
        question,
        answer,
        source_pages
    )
    VALUES (
        v_session_id,
        p_document_id,
        p_question,
        p_answer,
        COALESCE(p_source_pages, '{}')
    );
END;
$$;

-- 10. Fetch temporary chat history for an authorized document
CREATE OR REPLACE FUNCTION public.get_document_chat_history(
    p_session_token_hash TEXT,
    p_document_id UUID
)
RETURNS TABLE (
    question TEXT,
    answer TEXT,
    source_pages INTEGER[],
    created_at TIMESTAMPTZ
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT
        ch.question,
        ch.answer,
        ch.source_pages,
        ch.created_at
    FROM public.chat_history ch
    INNER JOIN public.documents d ON d.id = ch.document_id
    INNER JOIN public.sessions s ON s.id = d.session_id
    WHERE ch.document_id = p_document_id
      AND ch.session_id = s.id
      AND s.session_token_hash = p_session_token_hash
      AND s.expires_at > now()
      AND d.expires_at > now()
    ORDER BY ch.created_at ASC;
$$;

-- Grant execute only on RPC functions (tables remain locked by RLS)
GRANT EXECUTE ON FUNCTION public.get_or_create_session(TEXT, TIMESTAMPTZ) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.get_valid_session(TEXT) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.create_document_record(TEXT, TEXT, TEXT, INTEGER, TIMESTAMPTZ) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.insert_document_chunks(TEXT, UUID, JSONB) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.finalize_document_record(TEXT, UUID, INTEGER, TEXT) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.list_session_documents(TEXT) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.delete_session_document(TEXT, UUID) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.match_document_chunks(TEXT, UUID, vector, INTEGER) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.save_chat_message(TEXT, UUID, TEXT, TEXT, INTEGER[]) TO anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.get_document_chat_history(TEXT, UUID) TO anon, authenticated, service_role;
