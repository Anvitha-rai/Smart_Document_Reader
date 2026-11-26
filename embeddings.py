"""Embedding generation using the official Google GenAI SDK."""

from __future__ import annotations

import math
from typing import Any

from google import genai
from google.genai import types

from config import (
    AppConfig,
    is_transient_api_error,
    load_config,
    retry_on_transient_error,
)


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or credentials are missing/invalid."""


def _l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize an embedding vector for accurate cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class EmbeddingService:
    """Generates document chunk and question query embeddings via Gemini."""

    def __init__(self, config: AppConfig | None = None, client: Any = None):
        self.config = config or load_config()
        if client is not None:
            self.client = client
        else:
            if not self.config.gemini_api_key:
                raise EmbeddingError(
                    "Gemini API key is missing. Set GEMINI_API_KEY in .env or Streamlit Secrets."
                )
            self.client = genai.Client(api_key=self.config.gemini_api_key)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []

        try:
            response = retry_on_transient_error(
                lambda: self.client.models.embed_content(
                    model=self.config.gemini_embedding_model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.config.embedding_dimension,
                    ),
                )
            )
        except Exception as exc:
            if is_transient_api_error(exc):
                raise EmbeddingError(
                    "Gemini embedding service is temporarily busy. Please wait a few seconds and try again."
                ) from exc
            raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embeddings from Gemini, received {len(embeddings)}."
            )

        vectors: list[list[float]] = []
        for item in embeddings:
            values = list(item.values)
            if len(values) != self.config.embedding_dimension:
                raise EmbeddingError(
                    f"Embedding dimension mismatch: expected {self.config.embedding_dimension}, "
                    f"got {len(values)}."
                )
            vectors.append(_l2_normalize(values))

        return vectors

    def embed_documents(
        self, texts: list[str], batch_size: int = 50
    ) -> list[list[float]]:
        """Generate normalized embeddings for PDF text chunks."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            all_vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a user's question (never persisted)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Question text cannot be empty.")

        vectors = self._embed_batch([cleaned], task_type="RETRIEVAL_QUERY")
        return vectors[0]
