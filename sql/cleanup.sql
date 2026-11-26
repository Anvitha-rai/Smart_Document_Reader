-- Smart Document Assistant: Automatic 24-Hour Expiration & Cleanup SQL
-- Run this script after vector_search.sql in the Supabase SQL Editor.

-- 1. Return storage paths of expired documents so cleanup.py can remove them
--    through the Supabase Storage API before deleting database rows.
CREATE OR REPLACE FUNCTION public.get_expired_storage_paths()
RETURNS TABLE (
    document_id UUID,
    storage_path TEXT
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT DISTINCT d.id AS document_id, d.storage_path
    FROM public.documents d
    LEFT JOIN public.sessions s ON s.id = d.session_id
    WHERE d.expires_at <= now()
       OR s.expires_at <= now()
       OR s.id IS NULL;
$$;

-- 2. Delete expired documents and sessions (cascades to document_chunks & chat_history)
CREATE OR REPLACE FUNCTION public.cleanup_expired_sessions()
RETURNS INTEGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_deleted_docs INTEGER := 0;
    v_deleted_sessions INTEGER := 0;
BEGIN
    DELETE FROM public.documents
    WHERE expires_at <= now();
    GET DIAGNOSTICS v_deleted_docs = ROW_COUNT;

    DELETE FROM public.sessions
    WHERE expires_at <= now();
    GET DIAGNOSTICS v_deleted_sessions = ROW_COUNT;

    RETURN v_deleted_docs + v_deleted_sessions;
END;
$$;

-- Restrict cleanup RPCs to service_role (never allow anonymous callers to enumerate paths)
REVOKE ALL ON FUNCTION public.get_expired_storage_paths() FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.cleanup_expired_sessions() FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.get_expired_storage_paths() TO service_role;
GRANT EXECUTE ON FUNCTION public.cleanup_expired_sessions() TO service_role;

-- 3. Schedule hourly database cleanup with pg_cron (if pg_cron is enabled in Supabase)
-- Note: Supabase Storage files cannot be safely deleted via raw SQL on storage.objects;
-- pair this pg_cron job with scheduled execution of cleanup.py (e.g., GitHub Actions cron).
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'pg_cron') THEN
        IF NOT EXISTS (
            SELECT 1 FROM cron.job WHERE jobname = 'smart-doc-cleanup-hourly'
        ) THEN
            PERFORM cron.schedule(
                'smart-doc-cleanup-hourly',
                '0 * * * *',
                $cron$SELECT public.cleanup_expired_sessions();$cron$
            );
        END IF;
    END IF;
END;
$$;
