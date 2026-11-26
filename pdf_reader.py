"""PDF validation and page-by-page text extraction using pypdf."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFValidationError(ValueError):
    """Raised when an uploaded file fails size, format, or page-limit checks."""


class PDFExtractionError(RuntimeError):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single PDF page with its 1-based page number."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result returned after reading and validating a PDF."""

    filename: str
    page_count: int
    pages: list[PageText]
    total_characters: int


def _clean_page_text(raw_text: str | None) -> str:
    """Remove null bytes (unsupported by PostgreSQL TEXT) and trim outer whitespace."""
    if not raw_text:
        return ""
    return raw_text.replace("\x00", "").strip()


def validate_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_size_bytes: int = 10 * 1024 * 1024,
) -> None:
    """Validate uploaded PDF filename, non-empty content, size limit, and PDF header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Please upload a valid .pdf file.")

    if not file_bytes:
        raise PDFValidationError(f"'{filename}' is empty (0 bytes).")

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise PDFValidationError(
            f"'{filename}' is {actual_mb:.2f} MB, which exceeds the {max_mb:.0f} MB limit."
        )

    # Standard PDF files start with %PDF- (allow small leading whitespace/BOM if any).
    if b"%PDF-" not in file_bytes[:1024]:
        raise PDFValidationError(
            f"'{filename}' does not appear to be a valid PDF file."
        )


def extract_text_from_pdf(
    file_bytes: bytes,
    filename: str,
    max_size_bytes: int = 10 * 1024 * 1024,
    max_pages: int = 100,
) -> PDFExtractionResult:
    """Validate a PDF and extract text page by page while preserving page numbers."""
    validate_pdf_bytes(file_bytes, filename, max_size_bytes=max_size_bytes)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFExtractionError(f"Could not parse '{filename}': {exc}") from exc
    except Exception as exc:
        raise PDFExtractionError(f"Failed to open '{filename}': {exc}") from exc

    if reader.is_encrypted:
        # Attempt empty-password decryption for owner-restricted PDFs; reject user-locked ones.
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFExtractionError(
                    f"'{filename}' is password-protected. Please upload an unlocked PDF."
                )
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(
                f"'{filename}' is encrypted and could not be decrypted."
            ) from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFExtractionError(f"'{filename}' has no pages.")

    if page_count > max_pages:
        raise PDFValidationError(
            f"'{filename}' has {page_count} pages, which exceeds the {max_pages}-page limit."
        )

    extracted_pages: list[PageText] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = _clean_page_text(page.extract_text())
        except Exception:
            # Skip individual unreadable page streams rather than failing the entire file
            text = ""

        if text:
            extracted_pages.append(PageText(page_number=idx, text=text))
            total_chars += len(text)

    if not extracted_pages or total_chars == 0:
        raise PDFExtractionError(
            f"No extractable text was found in '{filename}'. "
            "It may be a scanned or image-only PDF."
        )

    return PDFExtractionResult(
        filename=filename,
        page_count=page_count,
        pages=extracted_pages,
        total_characters=total_chars,
    )
