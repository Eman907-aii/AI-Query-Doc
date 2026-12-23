"""Question answering against the Supabase public.document_chunks schema."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Mapping

from fastapi import HTTPException

from api.config import Settings
from api.schemas import AskResponse, SourceItem
from api.services.rag import NOT_FOUND_ANSWER
from rag.supabase_store import SupabaseStore
from retrieval.service import RetrievalResult

logger = logging.getLogger(__name__)
_CITATION_RE = re.compile(r"(?<!\w)\[(\d+)\]")


class SupabaseRAGQAService:
    """Embed questions, retrieve active chunks through the RPC, and answer via Groq."""

    def __init__(
        self,
        settings: Settings,
        store: SupabaseStore,
        *,
        embedding_service=None,
        answer_service=None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedding_service
        self._llm = answer_service

    def _get_embedder(self):
        if self._embedder is None:
            from embeddings.service import EmbeddingService

            self._embedder = EmbeddingService()
        return self._embedder

    def _get_llm(self):
        if self._llm is None:
            from llm.service import AnswerService

            self._llm = AnswerService(
                model=self._settings.GROQ_MODEL,
                api_key=self._settings.GROQ_API_KEY,
                require_citations=True,
            )
        return self._llm

    @staticmethod
    def _retrieval_result(row: Mapping) -> RetrievalResult | None:
        metadata = row.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise ValueError("Vector search returned invalid chunk metadata.")
        page = metadata.get("page_number", metadata.get("page"))
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            return None

        filename = row.get("filename")
        content = row.get("content")
        similarity = row.get("similarity")
        if (
            not isinstance(filename, str)
            or not filename
            or not isinstance(content, str)
            or not content.strip()
            or isinstance(similarity, bool)
            or not isinstance(similarity, (int, float))
        ):
            raise ValueError("Vector search returned an invalid chunk result.")

        chunk_index = row.get("chunk_index")
        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
            raise ValueError("Vector search returned an invalid chunk index.")

        return RetrievalResult(
            chunk_id=uuid.UUID(str(row["chunk_id"])),
            document_id=uuid.UUID(str(row["document_id"])),
            filename=filename,
            chunk_text=content,
            chunk_index=chunk_index,
            page_number=page,
            score=float(similarity),
            doc_metadata={"title": row.get("title")},
        )

    @staticmethod
    def _not_found() -> AskResponse:
        return AskResponse(answer=NOT_FOUND_ANSWER, sources=[])

    def answer(self, question: str) -> AskResponse:
        cleaned = (question or "").strip()
        if not cleaned:
            return self._not_found()
        if not self._settings.GROQ_API_KEY:
            raise HTTPException(
                503,
                "Answer generation is not configured. Set GROQ_API_KEY to enable it.",
            )

        query_embedding = self._get_embedder().embed_one(cleaned)
        rows = self._store.match_document_chunks(
            query_embedding,
            match_threshold=self._settings.RETRIEVAL_MIN_SCORE,
            match_count=self._settings.RETRIEVAL_TOP_K,
        )
        chunks = []
        for row in rows:
            result = self._retrieval_result(row)
            if result is not None:
                chunks.append(result)
        if not chunks:
            return self._not_found()

        answer = self._get_llm().answer(cleaned, chunks)
        answer_text = (answer.answer_text or "").strip()
        citations = [int(value) for value in _CITATION_RE.findall(answer_text)]
        if not answer_text or not citations or any(
            citation < 1 or citation > len(chunks) for citation in citations
        ):
            logger.info("Groq answer lacked valid document citations; returning not-found.")
            return self._not_found()

        sources = [
            SourceItem(
                doc=chunk.filename,
                page=chunk.page_number,
                snippet=chunk.chunk_text[:200],
            )
            for chunk in chunks
        ]
        return AskResponse(answer=answer_text, sources=sources)
