"""Automatic cleanup job for expired Supabase Storage PDFs and database records."""

from __future__ import annotations

from dataclasses import dataclass
from config import load_config, validate_config
from database import DatabaseClient


@dataclass(frozen=True)
class CleanupSummary:
    """Counts of expired storage objects and database rows removed."""

    deleted_storage_files: int
    deleted_db_records: int


def cleanup_expired_data(
    db: DatabaseClient,
    batch_size: int = 50,
) -> CleanupSummary:
    """Delete expired PDFs from Supabase Storage, then remove expired DB sessions."""
    expired_paths = db.get_expired_storage_paths()

    deleted_files = 0
    for start in range(0, len(expired_paths), batch_size):
        batch = expired_paths[start : start + batch_size]
        db.delete_pdf_from_storage(batch)
        deleted_files += len(batch)

    deleted_rows = db.cleanup_expired_sessions()
    return CleanupSummary(
        deleted_storage_files=deleted_files,
        deleted_db_records=deleted_rows,
    )


def main() -> int:
    """CLI entrypoint for scheduled server-side cleanup (cron / GitHub Actions)."""
    cfg = load_config()
    is_valid, missing = validate_config(cfg)
    if "SUPABASE_URL" in missing or "SUPABASE_KEY" in missing:
        print(
            "Cleanup aborted: missing required Supabase credentials "
            f"({', '.join(k for k in missing if k.startswith('SUPABASE_'))})."
        )
        return 1

    db = DatabaseClient(config=cfg)
    summary = cleanup_expired_data(db)
    print(
        f"Cleanup complete: removed {summary.deleted_storage_files} storage file(s) "
        f"and {summary.deleted_db_records} expired database record(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
