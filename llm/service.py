"""
LLM answer-generation service for AI QueryDocs.

Takes a user question and a ranked list of RetrievalResult objects produced
by the retrieval service, builds a grounded prompt, calls the Groq API, and
returns a structured AnswerResult containing the generated answer and source
references derived exclusively from the supplied chunks.

Design decisions
----------------
- Groq is the team's chosen LLM provider (``groq>=0.9``).
  Model: ``openai/gpt-oss-120b`` (configurable via ``GROQ_MODEL`` env var).
- The API key is read from ``GROQ_API_KEY`` via the existing
  ``database.config.Settings`` object — no credentials in code.
- The Groq client is instantiated lazily (on first call) and cached so the
  network handshake is not repeated unnecessarily.
- Context is built from the caller-supplied ``RetrievalResult`` list only.
  The LLM is explicitly instructed not to use external knowledge — answers
  are grounded in the document context.
- Sources are derived from the retrieval results, not from the LLM response,
  so they are always accurate regardless of what the model outputs.
- Empty question and empty-context cases are handled before the API is called.

Usage::

    from database.crud import session_scope
    from retrieval.service import RetrievalService
    from llm.service import AnswerService

    retrieval_svc = RetrievalService()
    answer_svc    = AnswerService()

    with session_scope() as session:
        chunks = retrieval_svc.retrieve("What is backpropagation?", session)

    result = answer_svc.answer("What is backpropagation?", chunks)
    print(result.answer_text)
    for src in result.sources:
        print(src["filename"], "p.", src["page_number"])
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import groq as groq_module

from database.config import settings
from retrieval.service import RetrievalResult
from llm.citations import Citation, CitationBuilder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum number of context chunks sent to the LLM in a single call.
# Keeps the prompt within typical context-window limits on CPU inference.
MAX_CONTEXT_CHUNKS: int = 5

# System-level instruction for the LLM.
SYSTEM_PROMPT: str = (
    "You are a helpful assistant that answers questions about documents. "
    "Answer ONLY using the information provided in the CONTEXT section below. "
    "If the context does not contain enough information to answer the question, "
    "say so clearly — do not guess or use external knowledge. "
    "Be concise and precise."
)
_CITATION_INSTRUCTION = (
    " For every factual answer, cite each factual statement with an exact inline "
    "source marker in the format [1], [2], etc. Each number must match a numbered "
    "excerpt in CONTEXT and support the statement. Use only source numbers shown "
    "in CONTEXT; never invent or alter a citation. If the context does not support "
    "an answer, say so rather than guessing."
)
_CITATION_RETRY_INSTRUCTION = (
    "Your previous response did not satisfy the citation requirements. Answer again "
    "using the supplied CONTEXT only. Include at least one exact inline citation "
    "such as [1] or [2] for every factual statement. Use only the numbered sources "
    "that appear in CONTEXT; do not invent, alter, or cite an unsupported source. "
    "If the CONTEXT is insufficient, say so without guessing."
)

# Template used to build the user message.
# {context} is replaced with numbered chunk excerpts.
# {question} is replaced with the user's question.
USER_PROMPT_TEMPLATE: str = """\
CONTEXT:
{context}

QUESTION:
{question}

Answer based solely on the context above."""


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceReference:
    """
    A citable source derived from a RetrievalResult.

    Fields are always populated from the retrieval layer — never invented
    by the LLM.

    Attributes:
        filename:    Original filename of the source document.
        page_number: Page number within that document (may be None).
        chunk_index: Position of the chunk within its document (may be None).
        score:       Cosine-similarity score from the retrieval step.
        snippet:     First 200 characters of the chunk text.
    """

    filename: str
    page_number: int | None
    chunk_index: int | None
    score: float
    snippet: str

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "score": self.score,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class AnswerResult:
    """
    The structured output of a single question-answering call.

    Attributes:
        answer_text:    The LLM-generated answer string.
        sources:        Ordered list of :class:`SourceReference` objects
                        (same order as the retrieval results, best-first).
                        Raw per-chunk view — one entry per retrieved chunk.
        citations:      Deduplicated, numbered :class:`~llm.citations.Citation`
                        objects assembled by :class:`~llm.citations.CitationBuilder`.
                        Multiple chunks from the same (document, page) are merged
                        into a single Citation.  Page numbers come from the database,
                        never from the LLM.
        question:       The original user question (stripped).
        model:          The Groq model identifier used to generate the answer.
        no_context:     True when the answer was generated with an empty
                        context (i.e. retrieval returned no chunks).
    """

    answer_text: str
    sources: list[SourceReference] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    question: str = ""
    model: str = ""
    no_context: bool = False

    def to_dict(self) -> dict:
        return {
            "answer_text": self.answer_text,
            "sources": [s.to_dict() for s in self.sources],
            "citations": [c.to_dict() for c in self.citations],
            "question": self.question,
            "model": self.model,
            "no_context": self.no_context,
        }


# ---------------------------------------------------------------------------
# AnswerService
# ---------------------------------------------------------------------------

class AnswerService:
    """
    Generates grounded answers from retrieved document chunks via Groq.

    Args:
        model:             Groq model identifier.  Defaults to the value of
                           ``GROQ_MODEL`` env var, then ``"openai/gpt-oss-120b"``.
        max_context_chunks: Maximum chunks to include in the prompt.
        max_tokens:        Maximum tokens in the generated answer.

    Example::

        svc = AnswerService()
        result = svc.answer("What is supervised learning?", retrieved_chunks)
        print(result.answer_text)
    """

    def __init__(
        self,
        model: str | None = None,
        max_context_chunks: int = MAX_CONTEXT_CHUNKS,
        max_tokens: int = 512,
        api_key: str | None = None,
        require_citations: bool = False,
    ) -> None:
        self.model = model or settings.groq_model
        self._api_key = api_key
        self.system_prompt = (
            SYSTEM_PROMPT + _CITATION_INSTRUCTION if require_citations else SYSTEM_PROMPT
        )
        self.max_context_chunks = max_context_chunks
        self.max_tokens = max_tokens
        self._client: groq_module.Groq | None = None
        self._citation_builder = CitationBuilder()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> "groq_module.Groq":
        """Return the cached Groq client, creating it on first access."""
        if self._client is None:
            if self._api_key is None:
                settings.validate_groq_api_key()
            import groq
            self._client = groq.Groq(
                api_key=self._api_key if self._api_key is not None else settings.groq_api_key
            )
            logger.debug("Groq client initialised (model=%s).", self.model)
        return self._client

    @staticmethod
    def _build_context(chunks: list[RetrievalResult]) -> str:
        """
        Format retrieved chunks into a numbered context block.

        Each entry looks like::

            [1] Source: report.pdf (page 3)
            Neural networks are composed of layers ...

        Args:
            chunks: Ordered list of RetrievalResult objects (best-first).

        Returns:
            Multi-line string ready for insertion into the prompt.
        """
        lines: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            page = f"page {chunk.page_number}" if chunk.page_number is not None else "page unknown"
            lines.append(f"[{i}] Source: {chunk.filename} ({page})")
            lines.append(chunk.chunk_text.strip())
            lines.append("")   # blank line between entries
        return "\n".join(lines).strip()

    @staticmethod
    def _build_sources(chunks: list[RetrievalResult]) -> list[SourceReference]:
        """Convert RetrievalResult objects to SourceReference objects."""
        return [
            SourceReference(
                filename=r.filename,
                page_number=r.page_number,
                chunk_index=r.chunk_index,
                score=r.score,
                snippet=r.chunk_text[:200],
            )
            for r in chunks
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievalResult],
        *,
        citation_retry: bool = False,
    ) -> AnswerResult:
        """
        Generate a grounded answer for ``question`` using ``retrieved_chunks``.

        Args:
            question:         The user's natural-language question.
            retrieved_chunks: Ordered list of :class:`RetrievalResult` objects
                              from the retrieval service (best-first).  May be
                              empty when no relevant chunks were found.

        Returns:
            An :class:`AnswerResult` with the generated answer and source refs.
            When the question is empty/whitespace, returns an AnswerResult with
            an empty answer immediately (no API call).
            When ``retrieved_chunks`` is empty, the LLM is told there is no
            context and asked to respond accordingly.

        Raises:
            ValueError:                  If ``GROQ_API_KEY`` is not configured.
            groq.APIConnectionError:     If the Groq API is unreachable.
            groq.AuthenticationError:    If the API key is invalid.
            groq.RateLimitError:         If the rate limit is exceeded.
            groq.APIStatusError:         For other non-2xx API responses.
        """
        cleaned_question = question.strip() if isinstance(question, str) else ""
        if not cleaned_question:
            logger.debug("answer() called with empty question — returning empty result.")
            return AnswerResult(
                answer_text="",
                sources=[],
                citations=[],
                question="",
                model=self.model,
                no_context=True,
            )

        # Cap the number of context chunks.
        context_chunks = retrieved_chunks[: self.max_context_chunks]
        no_context = len(context_chunks) == 0

        if no_context:
            logger.debug("No retrieved chunks — LLM will respond without document context.")
            context_text = "(No relevant document excerpts were found.)"
        else:
            context_text = self._build_context(context_chunks)

        user_message = USER_PROMPT_TEMPLATE.format(
            context=context_text,
            question=cleaned_question,
        )
        if citation_retry:
            user_message = f"{user_message}\n\n{_CITATION_RETRY_INSTRUCTION}"

        logger.debug(
            "Calling Groq (model=%s, context_chunks=%d, max_tokens=%d).",
            self.model,
            len(context_chunks),
            self.max_tokens,
        )

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
            temperature=0.2,   # low temperature for factual, grounded answers
        )

        answer_text = response.choices[0].message.content or ""
        sources = self._build_sources(context_chunks)
        citations = self._citation_builder.build(context_chunks)

        logger.debug("Answer generated (%d chars, %d citations).", len(answer_text), len(citations))
        return AnswerResult(
            answer_text=answer_text.strip(),
            sources=sources,
            citations=citations,
            question=cleaned_question,
            model=self.model,
            no_context=no_context,
        )

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: list[RetrievalResult],
    ) -> tuple[str, str]:
        """
        Return the (system_prompt, user_message) pair without calling the API.

        Useful for inspecting or logging the exact prompt that would be sent.

        Args:
            question:         The user question.
            retrieved_chunks: Retrieval results to include as context.

        Returns:
            A tuple ``(system_prompt, user_message)`` — both plain strings.
        """
        context_chunks = retrieved_chunks[: self.max_context_chunks]
        context_text = (
            self._build_context(context_chunks)
            if context_chunks
            else "(No relevant document excerpts were found.)"
        )
        user_message = USER_PROMPT_TEMPLATE.format(
            context=context_text,
            question=question.strip() if isinstance(question, str) else "",
        )
        return getattr(self, "system_prompt", SYSTEM_PROMPT), user_message
