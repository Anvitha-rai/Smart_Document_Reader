"""Gemini LLM integration for grounded PDF Q&A, summaries, and explanations."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from config import (
    AppConfig,
    is_transient_api_error,
    load_config,
    retry_on_transient_error,
)
from database import ChatMessageRecord, RetrievedChunk


NOT_FOUND_MESSAGE = (
    "I could not find information answering your question in the selected PDF document."
)

SYSTEM_INSTRUCTION = """You are Smart Document Assistant, a helpful and accurate AI tutor.
Answer the user's question ONLY using the provided PDF context excerpts below.

Rules:
1. Ground every claim in the supplied PDF excerpts. Never invent facts or use external knowledge not supported by the PDF.
2. When explaining concepts or summarizing, use clear, simple language while staying faithful to the document.
3. Reference page numbers from the excerpts (e.g., "(Page 2)") when citing details.
4. Use the recent chat history only to understand follow-up references (like "explain that further" or "give an example of it"), still grounding your answer in the supplied PDF excerpts.
5. If the supplied PDF excerpts do not contain the answer, respond clearly with:
   "I could not find information answering your question in the selected PDF document."
"""


class GeminiServiceError(RuntimeError):
    """Raised when Gemini answer generation fails or credentials are missing."""


def build_rag_prompt(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    chat_history: list[ChatMessageRecord] | None = None,
    document_name: str = "",
) -> str:
    """Format retrieved chunks, recent chat turns, and the question into a prompt."""
    context_blocks = [
        f"[Excerpt {idx} | Page {chunk.page_number}]\n{chunk.chunk_text}"
        for idx, chunk in enumerate(retrieved_chunks, start=1)
    ]
    context_section = "\n\n---\n\n".join(context_blocks)

    history_section = ""
    if chat_history:
        recent_turns = chat_history[-4:]
        lines = []
        for turn in recent_turns:
            lines.append(f"User: {turn.question}")
            lines.append(f"Assistant: {turn.answer}")
        history_section = "Recent Conversation History:\n" + "\n".join(lines) + "\n\n"

    doc_label = f"Selected PDF: {document_name}\n\n" if document_name else ""

    return (
        f"{doc_label}"
        f"PDF Context Excerpts:\n{context_section}\n\n"
        f"{history_section}"
        f"Current User Question:\n{question.strip()}"
    )


class GeminiService:
    """Calls Google Gemini via the official google-genai SDK."""

    def __init__(self, config: AppConfig | None = None, client: Any = None):
        self.config = config or load_config()
        if client is not None:
            self.client = client
        else:
            if not self.config.gemini_api_key:
                raise GeminiServiceError(
                    "Gemini API key is missing. Set GEMINI_API_KEY in .env or Streamlit Secrets."
                )
            self.client = genai.Client(api_key=self.config.gemini_api_key)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        chat_history: list[ChatMessageRecord] | None = None,
        document_name: str = "",
    ) -> str:
        """Generate a grounded natural-language response from retrieved PDF chunks."""
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            return NOT_FOUND_MESSAGE

        prompt = build_rag_prompt(
            question=question,
            retrieved_chunks=retrieved_chunks,
            chat_history=chat_history,
            document_name=document_name,
        )

        models_to_try = (
            self.config.gemini_chat_model,
            *[
                m
                for m in self.config.gemini_fallback_models
                if m != self.config.gemini_chat_model
            ],
        )
        last_exc: Exception | None = None
        response = None

        for idx, model_name in enumerate(models_to_try):
            has_more_models = idx < len(models_to_try) - 1
            try:
                response = retry_on_transient_error(
                    lambda m=model_name: self.client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
                            temperature=0.2,
                        ),
                    )
                )
                break
            except Exception as exc:
                last_exc = exc
                is_not_found = "404" in str(exc) or "NOT_FOUND" in str(exc)
                if not is_transient_api_error(exc) and not (has_more_models and is_not_found):
                    raise GeminiServiceError(f"Gemini API request failed: {exc}") from exc

        if response is None:
            if last_exc is not None and is_transient_api_error(last_exc):
                raise GeminiServiceError(
                    "Gemini is temporarily experiencing high demand (503). "
                    "Please wait a few seconds and try asking your question again."
                ) from last_exc
            raise GeminiServiceError(f"Gemini API request failed: {last_exc}") from last_exc

        answer_text = (getattr(response, "text", None) or "").strip()
        return answer_text or NOT_FOUND_MESSAGE
