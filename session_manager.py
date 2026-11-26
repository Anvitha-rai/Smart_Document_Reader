"""Anonymous 24-hour browser session management using SHA-256 token hashing."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from database import DatabaseClient


COOKIE_NAME = "sda_session_token"


@dataclass(frozen=True)
class SessionContext:
    """Server-validated session details (never stores raw token in the DB)."""

    session_id: str
    token_hash: str
    expires_at: str
    restored: bool
    previous_expired: bool


def generate_session_token() -> str:
    """Generate a cryptographically secure random URL-safe session token."""
    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of a raw session token."""
    if not raw_token:
        raise ValueError("raw_token must not be empty.")
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def compute_expiry_utc(hours: int = 24) -> datetime:
    """Compute a UTC expiration timestamp `hours` from now."""
    return datetime.now(timezone.utc) + timedelta(hours=hours)


def resolve_or_create_session(
    db: DatabaseClient,
    existing_token: str | None,
    duration_hours: int = 24,
) -> tuple[str, SessionContext]:
    """Validate an incoming raw token or mint a fresh 24-hour session.

    Returns `(raw_token_for_browser_cookie, SessionContext)`.
    Only the SHA-256 hash of `raw_token` is sent to or stored in Supabase.
    """
    previous_expired = False

    if existing_token:
        existing_hash = hash_session_token(existing_token)
        existing_record = db.get_valid_session(existing_hash)
        if existing_record is not None:
            return existing_token, SessionContext(
                session_id=existing_record.id,
                token_hash=existing_hash,
                expires_at=existing_record.expires_at,
                restored=True,
                previous_expired=False,
            )
        # Browser had a token, but it expired (>24h) or was purged on the server.
        previous_expired = True

    new_token = generate_session_token()
    new_hash = hash_session_token(new_token)
    expires_at = compute_expiry_utc(duration_hours)
    created = db.get_or_create_session(new_hash, expires_at)

    return new_token, SessionContext(
        session_id=created.id,
        token_hash=new_hash,
        expires_at=created.expires_at,
        restored=False,
        previous_expired=previous_expired,
    )


def get_or_init_streamlit_session(
    db: DatabaseClient,
    duration_hours: int = 24,
) -> SessionContext:
    """Resolve and persist the visitor's 24-hour anonymous session inside Streamlit.

    Reads from `st.session_state`, HTTP request cookies (`st.context.cookies`),
    and `extra_streamlit_components.CookieManager`, then stores the token in a
    24-hour browser cookie so closing and reopening the browser restores access.
    """
    import extra_streamlit_components as stx
    import streamlit as st

    cookie_manager = stx.CookieManager(key="sda_cookie_manager")

    # 1. Check in-memory session state first (same WebSocket run)
    candidate_token: str | None = st.session_state.get(COOKIE_NAME)

    # 2. Check initial HTTP request cookies (available synchronously on browser reopen)
    if not candidate_token:
        try:
            candidate_token = st.context.cookies.get(COOKIE_NAME)
        except Exception:
            candidate_token = None

    # 3. Fallback to CookieManager client component value
    if not candidate_token:
        candidate_token = cookie_manager.get(COOKIE_NAME)

    raw_token, context = resolve_or_create_session(
        db=db,
        existing_token=candidate_token,
        duration_hours=duration_hours,
    )

    st.session_state[COOKIE_NAME] = raw_token
    if context.previous_expired:
        st.session_state["sda_session_expired_notice"] = True

    # Persist cookie in browser whenever newly issued or rotated
    if raw_token != candidate_token:
        cookie_expires = compute_expiry_utc(duration_hours).replace(tzinfo=None)
        cookie_manager.set(
            COOKIE_NAME,
            raw_token,
            key="sda_set_session_cookie",
            path="/",
            expires_at=cookie_expires,
            same_site="lax",
        )

    return context
