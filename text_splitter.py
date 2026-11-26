"""Character-based overlapping text splitter that preserves document and page metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pdf_reader import PageText


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk tied to its parent document ID and source page number."""

    document_id: str
    page_number: int
    chunk_index: int
    chunk_text: str


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Find a natural boundary (paragraph, newline, sentence, or space) near target_end."""
    if target_end >= len(text):
        return len(text)

    window_size = target_end - start
    # Search backwards within the final 25% of the chunk so chunks stay reasonably full.
    min_cut = start + max(1, int(window_size * 0.75))
    segment = text[min_cut:target_end]

    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = segment.rfind(separator)
        if pos != -1:
            candidate = min_cut + pos + len(separator)
            if candidate > start:
                return candidate

    return target_end


def split_text_with_overlap(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split a single string into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        raw_end = min(start + chunk_size, text_length)
        end = _find_split_point(cleaned, start, raw_end)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Align next_start to the next whitespace boundary if we landed mid-word
        if next_start > 0 and not cleaned[next_start - 1].isspace():
            space_idx = cleaned.find(" ", next_start, end)
            if space_idx != -1 and space_idx + 1 < end:
                next_start = space_idx + 1

        start = next_start

    return chunks


def split_pages_into_chunks(
    pages: list[PageText],
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Split extracted PDF pages into TextChunk objects with document_id and page_number."""
    if not document_id:
        raise ValueError("document_id is required when creating chunks.")

    all_chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        page_pieces = split_text_with_overlap(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in page_pieces:
            all_chunks.append(
                TextChunk(
                    document_id=document_id,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    chunk_text=piece,
                )
            )
            chunk_index += 1

    return all_chunks
