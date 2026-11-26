"""Centralized configuration for Smart Document Assistant.

Loads settings from environment variables (.env for local development) and falls
back to Streamlit Secrets (for Streamlit Community Cloud deployment).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, TypeVar
from dotenv import load_dotenv

T = TypeVar("T")

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "high demand")


def is_transient_api_error(exc: Exception) -> bool:
    """Return True for temporary rate-limit or server-availability API errors."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in _TRANSIENT_STATUS_CODES:
        return True
    message = str(exc)
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def retry_on_transient_error(
    operation: Callable[[], T],
    max_attempts: int = 3,
    base_delay_seconds: float = 1.0,
) -> T:
    """Retry a callable with exponential backoff on transient 429/5xx API errors."""
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt >= max_attempts or not is_transient_api_error(exc):
                raise
            time.sleep(base_delay_seconds * (2 ** (attempt - 1)))
    raise RuntimeError("Unreachable retry loop exit.")

# Load local .env file if present; does not override already-set env vars.
load_dotenv()


def get_secret(key: str, default: str = "") -> str:
    """Read a configuration value from env vars first, then Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value != "":
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            return str(secret_val).strip()
    except Exception:
        # Streamlit may not be initialized (e.g. CLI cleanup or unit tests),
        # or secrets.toml may not exist yet.
        pass

    return default


def _get_int(key: str, default: int) -> int:
    raw = get_secret(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Application settings container."""

    gemini_api_key: str
    supabase_url: str
    supabase_key: str
    supabase_storage_bucket: str
    gemini_chat_model: str
    gemini_fallback_models: tuple[str, ...]
    gemini_embedding_model: str
    embedding_dimension: int
    max_file_size_mb: int
    max_page_count: int
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    session_duration_hours: int

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def load_config() -> AppConfig:
    """Build an AppConfig instance from the current environment and secrets."""
    raw_fallbacks = get_secret(
        "GEMINI_FALLBACK_MODELS",
        "gemini-flash-lite-latest,gemini-3.1-flash-lite,gemini-3.8-flash",
    )
    fallback_models = tuple(
        m.strip() for m in raw_fallbacks.split(",") if m.strip()
    )
    return AppConfig(
        gemini_api_key=get_secret("GEMINI_API_KEY"),
        supabase_url=get_secret("SUPABASE_URL"),
        supabase_key=get_secret("SUPABASE_KEY"),
        supabase_storage_bucket=get_secret("SUPABASE_STORAGE_BUCKET", "smart-doc-pdfs"),
        gemini_chat_model=get_secret("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        gemini_fallback_models=fallback_models,
        gemini_embedding_model=get_secret("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dimension=_get_int("EMBEDDING_DIMENSION", 768),
        max_file_size_mb=_get_int("MAX_FILE_SIZE_MB", 10),
        max_page_count=_get_int("MAX_PAGE_COUNT", 100),
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 200),
        top_k_results=_get_int("TOP_K_RESULTS", 5),
        session_duration_hours=_get_int("SESSION_DURATION_HOURS", 24),
    )


def validate_config(config: AppConfig | None = None) -> tuple[bool, list[str]]:
    """Verify required credentials are present without raising on missing values."""
    cfg = config or load_config()
    missing: list[str] = []

    if not cfg.gemini_api_key:
        missing.append("GEMINI_API_KEY")
    if not cfg.supabase_url:
        missing.append("SUPABASE_URL")
    if not cfg.supabase_key:
        missing.append("SUPABASE_KEY")

    return len(missing) == 0, missing
