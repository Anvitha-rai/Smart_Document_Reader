"""Unit tests for config, pdf_reader, and text_splitter modules."""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from config import load_config, validate_config
from pdf_reader import (
    PDFExtractionError,
    PDFValidationError,
    PageText,
    extract_text_from_pdf,
    validate_pdf_bytes,
)
from text_splitter import split_pages_into_chunks, split_text_with_overlap


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory multi-page PDF with real extractable text streams."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
        page[NameObject("/Resources")] = resources

        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        stream = DecodedStreamObject()
        stream.set_data(stream_data)
        page[NameObject("/Contents")] = writer._add_object(stream)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestPdfAndSplitter(unittest.TestCase):
    def test_config_validation_handles_missing_keys(self):
        env_without_keys = {
            k: v
            for k, v in os.environ.items()
            if k not in {"GEMINI_API_KEY", "SUPABASE_URL", "SUPABASE_KEY"}
        }
        with patch.dict(os.environ, env_without_keys, clear=True):
            cfg = load_config()
            is_valid, missing = validate_config(cfg)
            self.assertFalse(is_valid)
            self.assertEqual(
                set(missing), {"GEMINI_API_KEY", "SUPABASE_URL", "SUPABASE_KEY"}
            )

    def test_pdf_validation_rejects_invalid_inputs(self):
        with self.assertRaises(PDFValidationError):
            validate_pdf_bytes(b"%PDF-1.4", "notes.txt")

        with self.assertRaises(PDFValidationError):
            validate_pdf_bytes(b"", "empty.pdf")

        with self.assertRaises(PDFValidationError):
            validate_pdf_bytes(b"not a pdf", "fake.pdf")

        with self.assertRaises(PDFValidationError):
            validate_pdf_bytes(b"%PDF-1.4" + b"x" * 200, "big.pdf", max_size_bytes=100)

    def test_extract_text_from_pdf_preserves_pages(self):
        pdf_bytes = _make_pdf_bytes(
            [
                "Page one introduces Python variables and lists.",
                "Page two covers PostgreSQL vector search with pgvector.",
            ]
        )
        result = extract_text_from_pdf(pdf_bytes, "study_notes.pdf")

        self.assertEqual(result.filename, "study_notes.pdf")
        self.assertEqual(result.page_count, 2)
        self.assertEqual(len(result.pages), 2)
        self.assertEqual(result.pages[0].page_number, 1)
        self.assertIn("Python variables", result.pages[0].text)
        self.assertEqual(result.pages[1].page_number, 2)
        self.assertIn("pgvector", result.pages[1].text)

    def test_extract_text_rejects_blank_pdf_and_page_limit(self):
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buf = io.BytesIO()
        writer.write(buf)

        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(buf.getvalue(), "scanned.pdf")

        three_page_pdf = _make_pdf_bytes(["One", "Two", "Three"])
        with self.assertRaises(PDFValidationError):
            extract_text_from_pdf(three_page_pdf, "long.pdf", max_pages=2)

    def test_text_splitter_overlap_and_metadata(self):
        long_p1 = " ".join(f"word{i}" for i in range(60))
        pages = [
            PageText(page_number=1, text=long_p1),
            PageText(page_number=3, text="Short third page content."),
        ]
        chunks = split_pages_into_chunks(
            pages, document_id="doc-123", chunk_size=120, chunk_overlap=30
        )

        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.document_id == "doc-123" for c in chunks))
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[-1].page_number, 3)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))

        p1_chunks = [c.chunk_text for c in chunks if c.page_number == 1]
        self.assertGreaterEqual(len(p1_chunks), 2)
        first_tail_words = set(p1_chunks[0].split()[-4:])
        second_head_words = set(p1_chunks[1].split()[:8])
        self.assertGreaterEqual(len(first_tail_words & second_head_words), 1)

    def test_text_splitter_validates_arguments(self):
        with self.assertRaises(ValueError):
            split_text_with_overlap("hello", chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            split_text_with_overlap("hello", chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            split_pages_into_chunks([PageText(1, "hello")], document_id="")


if __name__ == "__main__":
    unittest.main()
