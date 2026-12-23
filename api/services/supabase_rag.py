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
    def _page_metadata_valid(row: Mapping) -> bool:
        metadata = row.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            return False
        page = metadata.get("page_number", metadata.get("page"))
        return not isinstance(page, bool) and isinstance(page, int) and page >= 1

    @staticmethod
    def _validate_answer_citations(answer, retrieved_chunk_count: int) -> tuple[str, bool]:
        answer_text = (answer.answer_text or "").strip()
        citations = [int(value) for value in _CITATION_RE.findall(answer_text)]
        answer_nonempty = bool(answer_text)
        has_citation = bool(citations)
        all_citations_in_range = has_citation and all(
            1 <= citation <= retrieved_chunk_count for citation in citations
        )
        citation_valid = answer_nonempty and has_citation and all_citations_in_range
        logger.info(
            "RAG citation validation: answer_nonempty=%s has_citation=%s "
            "all_citations_in_range=%s retrieved_chunk_count=%d "
            "final_validation_passed=%s.",
            answer_nonempty,
            has_citation,
            all_citations_in_range,
            retrieved_chunk_count,
            citation_valid,
        )
        return answer_text, citation_valid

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
        logger.info("RAG received %d chunks from retrieval RPC.", len(rows))
        chunks = []
        try:
            for row in rows:
                page_metadata_valid = self._page_metadata_valid(row)
                chunk_index = row.get("chunk_index")
                similarity = row.get("similarity")
                score_display = (
                    f"{float(similarity):.4f}"
                    if isinstance(similarity, (int, float))
                    and not isinstance(similarity, bool)
                    else "invalid"
                )
                logger.info(
                    "RAG retrieved chunk chunk_index=%s similarity=%s "
                    "page_metadata_valid=%s.",
                    (
                        chunk_index
                        if isinstance(chunk_index, int) and not isinstance(chunk_index, bool)
                        else "invalid"
                    ),
                    score_display,
                    page_metadata_valid,
                )
                result = self._retrieval_result(row)
                if result is not None:
                    chunks.append(result)
        finally:
            logger.info("RAG chunks remaining after validation: %d.", len(chunks))
        if not chunks:
            return self._not_found()

        llm = self._get_llm()
        answer_text, citation_valid = self._validate_answer_citations(
            llm.answer(cleaned, chunks),
            len(chunks),
        )
        if not citation_valid:
            answer_text, citation_valid = self._validate_answer_citations(
                llm.answer(cleaned, chunks, citation_retry=True),
                len(chunks),
            )
        if not citation_valid:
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
