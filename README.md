# Smart Document Assistant

AI-powered PDF Question Answering web application built with **Streamlit**, **Python**, **PyPDF**, **Google Gemini API (`google-genai`)**, and **Supabase PostgreSQL (`pgvector` + Storage)**.

## Key Features

- **PDF Upload & Text Extraction (`pdf_reader.py`)**: Validates file format, size, page count, and readability, extracting text page-by-page while preserving page numbers.
- **Overlapping Chunking (`text_splitter.py`)**: Splits extracted text into configurable character chunks with overlap and boundary awareness, keeping `document_id` and `page_number` metadata.
- **RAG Pipeline (`embeddings.py`, `gemini_service.py`, `rag_pipeline.py`)**: Uses `gemini-embedding-001` (`768` dimensions) and `gemini-3.5-flash-lite` (with automatic fallbacks) to retrieve relevant chunks via cosine similarity and generate grounded answers with page citations.
- **Strict Document & Session Isolation (`session_manager.py`, `database.py`, `sql/vector_search.sql`)**:
  - No user accounts or personal information required.
  - Each visitor receives a random session token stored in a 24-hour browser cookie; only its SHA-256 hash is stored in Supabase.
  - Row Level Security (RLS) locks direct table access, and `SECURITY DEFINER` RPCs enforce both `session_token_hash` (unexpired) and `document_id` ownership on every query.
- **Automatic 24-Hour Cleanup (`cleanup.py`, `sql/cleanup.sql`, `.github/workflows/cleanup.yml`)**: Deletes expired PDFs from Supabase Storage and cascades DB deletion for expired sessions, documents, chunks, and chat history.

## Project Structure

```text
Smart_Document/
├── app.py
├── config.py
├── pdf_reader.py
├── text_splitter.py
├── embeddings.py
├── gemini_service.py
├── rag_pipeline.py
├── database.py
├── session_manager.py
├── cleanup.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .github/workflows/cleanup.yml
├── sql/
│   ├── schema.sql
│   ├── vector_search.sql
│   └── cleanup.sql
└── tests/
    ├── test_pdf_and_splitter.py
    ├── test_session_and_database.py
    └── test_rag_pipeline.py
```

## Setup Instructions

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Supabase Database

Open the **Supabase SQL Editor** in your Supabase project and run the three SQL scripts in order:

1. [`sql/schema.sql`](sql/schema.sql) — enables `pgvector`, creates `sessions`, `documents`, `document_chunks`, `chat_history`, enables RLS, and creates private Storage bucket `smart-doc-pdfs`.
2. [`sql/vector_search.sql`](sql/vector_search.sql) — creates the session-isolated `SECURITY DEFINER` RPC functions including `match_document_chunks`.
3. [`sql/cleanup.sql`](sql/cleanup.sql) — creates `get_expired_storage_paths()`, `cleanup_expired_sessions()`, and schedules hourly `pg_cron` DB cleanup (if `pg_cron` is enabled).

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your server-side credentials:

```text
GEMINI_API_KEY=your_gemini_api_key
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_KEY=your_supabase_server_side_secret_key
```

> **Security Note:** Never commit `.env`. On Streamlit Community Cloud, add `GEMINI_API_KEY`, `SUPABASE_URL`, and `SUPABASE_KEY` in **App Settings -> Secrets**.

### 4. Run Locally & Run Tests

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the Streamlit app:

```powershell
streamlit run app.py
```

### 5. Scheduled Storage + DB Cleanup

Because `pg_cron` cannot directly delete files from Supabase Storage S3 buckets via raw SQL, run `cleanup.py` on a schedule (for example via the included `.github/workflows/cleanup.yml` GitHub Action with `SUPABASE_URL` and `SUPABASE_KEY` added to your GitHub repository secrets):

```powershell
python cleanup.py
```
