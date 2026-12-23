"""Document ingestion for the newer public.documents Supabase schema."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from api.services.pipeline import _chunk, _embed, _extract
from rag.supabase_store import SupabaseStore
from rag.supabase_storage import SupabaseObjectStorage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SupabaseIngestResult:
    document_id: uuid.UUID
    status: str
    n_chunks: int = 0
    duplicate: bool = False
    reason: str = ""


def ingest_supabase_document(
    store: SupabaseStore,
    storage: SupabaseObjectStorage,
    *,
    filename: str,
    file_type: str,
    raw_bytes: bytes,
) -> SupabaseIngestResult:
    """Extract, chunk, embed, and atomically activate one document."""
    digest = hashlib.sha256(raw_bytes).hexdigest()
    title = Path(filename).stem.replace("_", " ").strip() or filename
    object_path = storage.object_path(filename, digest)
    document = store.insert_document(
        filename=filename,
        title=title,
        document_type=file_type.lower(),
        file_path=None,
        content_hash=digest,
    )

    if not document.created:
        if document.status == "failed":
            if not store.retry_failed_document(document.document_id):
                return SupabaseIngestResult(
                    document.document_id,
                    "processing",
                    duplicate=True,
                    reason="A retry is already in progress.",
                )
        else:
            return SupabaseIngestResult(
                document.document_id,
                document.status,
                duplicate=True,
                reason="A document with identical content already exists.",
            )

    stage = "Extraction"
    object_uploaded = False
    try:
        pages = _extract(filename, raw_bytes)
        stage = "Chunking"
        chunks = _chunk(pages)
        if not chunks:
            stage = "Extraction"
            raise ValueError("No readable text chunks were produced.")
        stage = "Embedding"
        embedded_chunks = _embed(chunks)
        stored_chunks = [
            {
                "chunk_index": chunk["index"],
                "content": chunk["text"],
                "embedding": chunk["embedding"],
                "metadata": {"page_number": chunk["page"]},
            }
            for chunk in embedded_chunks
        ]
        stage = "Storage"
        content_type = "application/pdf" if file_type.lower() == "pdf" else "text/plain"
        storage.upload(object_path, raw_bytes, content_type=content_type)
        object_uploaded = True
        stage = "Indexing"
        count = store.insert_chunks_and_activate(
            document.document_id,
            stored_chunks,
            file_path=object_path,
        )
    except Exception as exc:
        if object_uploaded:
            try:
                storage.delete(object_path)
            except Exception as cleanup_exc:
                logger.error(
                    "Supabase Storage compensation failed (%s).",
                    type(cleanup_exc).__name__,
                )
        store.mark_document_failed(document.document_id)
        logger.error(
            "Supabase document ingestion failed (%s).",
            type(exc).__name__,
        )
        return SupabaseIngestResult(
            document.document_id,
            "failed",
            reason=f"{stage} failed: {type(exc).__name__}",
        )

    logger.info("Supabase document indexed: chunks=%d", count)
    return SupabaseIngestResult(document.document_id, "active", count)
