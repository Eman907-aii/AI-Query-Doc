"""Psycopg data access for the project's Supabase RAG schema.

This module is deliberately separate from the existing SQLAlchemy store.
It performs no work at import time and never applies schema changes.
"""

from __future__ import annotations

import logging
import math
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

EMBEDDING_DIMENSION = 384
logger = logging.getLogger(__name__)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DOCUMENT_INSERT = """
    INSERT INTO public.documents
        (id, filename, title, document_type, file_path, content_hash,
         status, created_at, updated_at)
    VALUES (%s, %s, %s, %s, %s, %s, 'processing', now(), now())
    ON CONFLICT (content_hash) DO NOTHING
    RETURNING id, status
"""
_DOCUMENT_BY_HASH = """
    SELECT id, status
    FROM public.documents
    WHERE content_hash = %s
"""
_DOCUMENT_BY_FILENAME = """
    SELECT id, filename, title, document_type, file_path, status,
           created_at, updated_at
    FROM public.documents
    WHERE lower(filename) = lower(%s)
    ORDER BY created_at DESC
    LIMIT 1
"""
_DOCUMENT_BY_ID = """
    SELECT id, filename, file_path, status, created_at, updated_at
    FROM public.documents
    WHERE id = %s
"""
_LIST_DOCUMENTS = """
    SELECT id, filename, title, document_type, file_path, status,
           created_at, updated_at
    FROM public.documents
    ORDER BY created_at DESC
"""
_DELETE_DOCUMENT = """
    DELETE FROM public.documents
    WHERE id = %s
    RETURNING id
"""
_CHUNK_INSERT = """
    INSERT INTO public.document_chunks
        (id, document_id, chunk_index, content, embedding, metadata, created_at)
    VALUES (%s, %s, %s, %s, %s::extensions.vector(384), %s, now())
"""
_MATCH_CHUNKS = """
    SELECT chunk_id, document_id, chunk_index, content, filename, title,
           metadata, similarity
    FROM public.match_document_chunks(
        %s::extensions.vector(384),
        %s::double precision,
        %s::integer
    )
"""


@dataclass(frozen=True)
class DocumentInsertResult:
    """Outcome of an insert or SHA-256 duplicate lookup."""

    document_id: uuid.UUID
    status: str
    created: bool


class SupabaseStore:
    """Small, explicit psycopg interface for public.documents and chunks."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        connect_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._database_url = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
        self._connect_factory = connect_factory

    @staticmethod
    def _normalize_database_url(database_url: str) -> str:
        """Accept common SQLAlchemy PostgreSQL URL schemes with psycopg."""
        for prefix in ("postgresql+psycopg://", "postgresql+psycopg2://"):
            if database_url.startswith(prefix):
                return "postgresql://" + database_url[len(prefix):]
        return database_url

    def _connect(self):
        if not self._database_url.strip():
            raise RuntimeError("DATABASE_URL is required for Supabase RAG storage.")
        database_url = self._normalize_database_url(self._database_url.strip())
        if self._connect_factory is not None:
            return self._connect_factory(database_url)

        import psycopg

        return psycopg.connect(database_url)

    @staticmethod
    def _dict_row_factory():
        from psycopg.rows import dict_row

        return dict_row

    @staticmethod
    def _validate_hash(content_hash: str) -> None:
        if not isinstance(content_hash, str) or not _SHA256_RE.fullmatch(content_hash):
            raise ValueError("content_hash must be a lowercase 64-character SHA-256 hex digest.")

    @staticmethod
    def _vector_literal(vector: Sequence[float]) -> str:
        if isinstance(vector, (str, bytes)) or len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"Embedding must contain exactly {EMBEDDING_DIMENSION} values.")
        values: list[str] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Embedding values must be finite numbers.")
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError("Embedding values must be finite numbers.")
            values.append(repr(numeric_value))
        return "[" + ",".join(values) + "]"

    def insert_document(
        self,
        *,
        filename: str,
        title: str,
        document_type: str,
        file_path: str | None,
        content_hash: str,
    ) -> DocumentInsertResult:
        """Insert a processing document or return the existing hash match."""
        self._validate_hash(content_hash)
        document_id = uuid.uuid4()
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(
                    _DOCUMENT_INSERT,
                    (document_id, filename, title, document_type, file_path, content_hash),
                )
                row = cursor.fetchone()
                if row is not None:
                    return DocumentInsertResult(
                        document_id=row["id"],
                        status=row["status"],
                        created=True,
                    )

                cursor.execute(_DOCUMENT_BY_HASH, (content_hash,))
                existing = cursor.fetchone()
                if existing is None:
                    raise RuntimeError("Document hash conflict occurred but no matching row was found.")
                return DocumentInsertResult(
                    document_id=existing["id"],
                    status=existing["status"],
                    created=False,
                )

    def get_document_by_filename(self, filename: str) -> dict[str, Any] | None:
        """Find a same-name document for API compatibility with filename conflicts."""
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(_DOCUMENT_BY_FILENAME, (filename,))
                return cursor.fetchone()

    def get_document(self, document_id: uuid.UUID) -> dict[str, Any] | None:
        """Return the document fields needed for storage cleanup."""
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(_DOCUMENT_BY_ID, (document_id,))
                return cursor.fetchone()

    def list_documents(self) -> list[dict[str, Any]]:
        """Return persisted document metadata, newest first."""
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(_LIST_DOCUMENTS)
                return list(cursor.fetchall())

    def delete_document(self, document_id: uuid.UUID) -> bool:
        """Delete a document; the configured FK cascade removes its chunks."""
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(_DELETE_DOCUMENT, (document_id,))
                return cursor.fetchone() is not None

    def retry_failed_document(self, document_id: uuid.UUID) -> bool:
        """Atomically transition a failed row back to processing for re-indexing."""
        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(
                    """
                    UPDATE public.documents
                    SET status = 'processing', updated_at = now()
                    WHERE id = %s AND status = 'failed'
                    RETURNING id
                    """,
                    (document_id,),
                )
                return cursor.fetchone() is not None

    def insert_chunks_and_activate(
        self,
        document_id: uuid.UUID,
        chunks: Iterable[Mapping[str, Any]],
        *,
        file_path: str | None = None,
    ) -> int:
        """Replace chunks, persist the source path, and activate atomically."""
        rows = list(chunks)
        if not rows:
            raise ValueError("At least one chunk is required to activate a document.")

        insert_values = []
        from psycopg.types.json import Jsonb

        for chunk in rows:
            chunk_index = chunk["chunk_index"]
            if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
                raise ValueError("chunk_index must be a non-negative integer.")
            content = chunk["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Chunk content must be a non-empty string.")
            metadata = chunk.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise ValueError("Chunk metadata must be a mapping.")
            embedding = self._vector_literal(chunk["embedding"])
            insert_values.append(
                (
                    uuid.uuid4(),
                    document_id,
                    chunk_index,
                    content,
                    embedding,
                    Jsonb(dict(metadata)),
                )
            )

        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(
                    "SELECT status FROM public.documents WHERE id = %s FOR UPDATE",
                    (document_id,),
                )
                document = cursor.fetchone()
                if document is None:
                    raise LookupError("Cannot index a document that does not exist.")
                if document["status"] != "processing":
                    raise ValueError("Chunks can only be inserted for a processing document.")

                cursor.execute(
                    "DELETE FROM public.document_chunks WHERE document_id = %s",
                    (document_id,),
                )
                cursor.executemany(_CHUNK_INSERT, insert_values)
                cursor.execute(
                    """
                    UPDATE public.documents
                    SET file_path = %s, status = 'active', updated_at = now()
                    WHERE id = %s AND status = 'processing'
                    RETURNING id
                    """,
                    (file_path, document_id),
                )
                if cursor.fetchone() is None:
                    raise RuntimeError("Document status changed before activation.")
        return len(insert_values)

    def mark_document_failed(self, document_id: uuid.UUID) -> None:
        """Mark a failed ingestion in its own transaction."""
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE public.documents
                    SET status = 'failed', updated_at = now()
                    WHERE id = %s
                    """,
                    (document_id,),
                )
                if cursor.rowcount != 1:
                    raise LookupError("Cannot mark a missing document as failed.")

    def match_document_chunks(
        self,
        query_embedding: Sequence[float],
        *,
        match_threshold: float = 0.30,
        match_count: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve active document chunks using the supplied SQL function."""
        vector = self._vector_literal(query_embedding)
        if isinstance(match_threshold, bool) or not isinstance(match_threshold, (int, float)):
            raise ValueError("match_threshold must be a number between 0 and 1.")
        threshold = float(match_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("match_threshold must be a finite number between 0 and 1.")
        if isinstance(match_count, bool) or not isinstance(match_count, int) or match_count < 1:
            raise ValueError("match_count must be a positive integer.")

        with self._connect() as connection:
            with connection.cursor(row_factory=self._dict_row_factory()) as cursor:
                cursor.execute(_MATCH_CHUNKS, (vector, threshold, match_count))
                rows = list(cursor.fetchall())
                logger.info("Vector search RPC returned %d chunks.", len(rows))
                return rows
