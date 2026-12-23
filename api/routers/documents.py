from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Path, UploadFile

from api.dependencies import (
    DocumentStoreDep,
    SettingsDep,
    SupabaseStorageDep,
    SupabaseStoreDep,
)
from api.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentRecord,
    ErrorResponse,
    UploadResponse,
)
from api.services.pipeline import delete_document_vectors, ingest_document
from api.services.supabase_pipeline import ingest_supabase_document
from api.services.storage import DocumentConflictError
from api.services.validation import validate_upload
from rag.supabase_storage import STORAGE_PATH_PREFIX, SupabaseStorageError

router = APIRouter(tags=["Documents"])


def error_response(description: str, detail: str) -> dict:
    return {
        "description": description,
        "model": ErrorResponse,
        "content": {"application/json": {"example": {"detail": detail}}},
    }


@router.post(
    "/upload",
    status_code=201,
    # form_limits enforces max_files=1 and max_fields=0 during multipart parsing,
    # inside Starlette's MultiPartParser before any file data is written to disk.
    # Requires FastAPI >=0.165.0 (upgraded from 0.115.x to support this feature).
    form_limits={"max_files": 1, "max_fields": 0},
    responses={
        400: error_response("Invalid filename, format or contents.", "The file is empty."),
        409: error_response("Filename conflict.", "A document with this filename already exists."),
        413: error_response("Upload exceeds the size limit.", "File exceeds the 10 MB limit."),
    },
)
def upload_document(
    file: Annotated[UploadFile, File(description="A PDF or UTF-8 TXT document.")],
    settings: SettingsDep,
    store: DocumentStoreDep,
    supabase: SupabaseStoreDep,
    storage: SupabaseStorageDep,
) -> UploadResponse:
    """Store one PDF or UTF-8 TXT file (default limit 10 MB). Filenames must be unique
    ignoring case. Scanned PDFs/OCR are not supported for text extraction. When the
    database is configured, the document is also indexed for question answering;
    extraction failures are reported as invalid contents (400), while indexing
    infrastructure failures leave the document stored with status "failed".
    """
    from extraction.extractor import ExtractionError

    upload = validate_upload(file, settings)
    if supabase is not None:
        import psycopg

        try:
            if store.exists_by_filename(upload.filename):
                raise HTTPException(
                    409, "A document with this filename already exists."
                )
            if supabase.get_document_by_filename(upload.filename) is not None:
                raise HTTPException(
                    409, "A document with this filename already exists."
                )
            ingest = ingest_supabase_document(
                supabase,
                storage,
                filename=upload.filename,
                file_type=upload.file_type,
                raw_bytes=upload.raw_bytes,
            )
        except psycopg.Error as exc:
            raise HTTPException(
                503, "Supabase storage is temporarily unavailable."
            ) from exc
        if ingest.duplicate:
            raise HTTPException(409, "A document with identical content already exists.")
        doc_id = ingest.document_id
        if ingest.status == "failed" and ingest.reason.startswith("Storage failed"):
            raise HTTPException(
                503, "The original file could not be saved to Supabase Storage."
            )
    else:
        doc_id = uuid4()
        # Preserve the existing SQLAlchemy and mock/demo ingestion path.
        ingest = ingest_document(
            doc_id, upload.filename, upload.file_type, upload.raw_bytes
        )

    if ingest.status == "failed" and ingest.reason.startswith("Extraction failed"):
        # Unusable contents (scanned PDF, undecodable text) — nothing was
        # stored in the database; reject the upload outright.
        raise HTTPException(400, "The file could not be read as text. "
                                 "Scanned PDFs are not supported.")

    # --- Store the record and raw bytes ---
    status = "stored_mock" if ingest.status == "skipped" else ingest.status
    record = DocumentRecord(
        doc_id=doc_id,
        filename=upload.filename,
        file_type=upload.file_type,
        size_bytes=len(upload.raw_bytes),
        uploaded_at=datetime.now(timezone.utc),
        status=status,
    )
    try:
        store.add(record, upload.raw_bytes)
    except DocumentConflictError as exc:
        if supabase is not None:
            import psycopg

            try:
                document = supabase.get_document(doc_id)
                file_path = document.get("file_path") if document else None
                supabase.delete_document(doc_id)
                if file_path and file_path.startswith(STORAGE_PATH_PREFIX):
                    storage.delete(file_path)
            except psycopg.Error as cleanup_exc:
                raise HTTPException(
                    503, "Supabase storage is temporarily unavailable."
                ) from cleanup_exc
            except SupabaseStorageError as cleanup_exc:
                raise HTTPException(
                    503,
                    "Document records were removed, but the stored file could not be deleted.",
                ) from cleanup_exc
        elif ingest.status == "indexed":
            delete_document_vectors(doc_id)
        raise HTTPException(409, str(exc)) from exc

    message = "Document stored."
    if status in {"indexed", "active"}:
        message = f"Document stored and indexed ({ingest.n_chunks} chunks)."
    elif status == "failed":
        message = "Document stored, but indexing failed. It will not be searchable."
    return UploadResponse(document=record, message=message)


@router.get("/documents")
def list_documents(
    store: DocumentStoreDep,
    supabase: SupabaseStoreDep,
) -> DocumentListResponse:
    """Return document metadata, newest upload first."""
    if supabase is not None:
        import psycopg

        try:
            rows = supabase.list_documents()
        except psycopg.Error as exc:
            raise HTTPException(
                503, "Supabase storage is temporarily unavailable."
            ) from exc
        documents = []
        for row in rows:
            filename = row["filename"]
            suffix = filename.rsplit(".", 1)[-1].upper() if "." in filename else ""
            if suffix not in {"PDF", "TXT"}:
                raise HTTPException(
                    500, "Supabase contains a document format unsupported by this API."
                )
            document_id = row["id"]
            cached = store.get(document_id)
            documents.append(
                DocumentRecord(
                    doc_id=document_id,
                    filename=filename,
                    file_type=suffix,
                    size_bytes=cached.record.size_bytes if cached else None,
                    uploaded_at=row["created_at"],
                    status=row["status"],
                )
            )
        return DocumentListResponse(documents=documents, total=len(documents))
    documents = store.list_all()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete(
    "/documents/{doc_id:uuid}",
    responses={404: error_response("Unknown document ID.", "Document not found.")},
)
def delete_document(
    doc_id: Annotated[UUID, Path(description="Document ID returned by POST /upload.")],
    store: DocumentStoreDep,
    supabase: SupabaseStoreDep,
    storage: SupabaseStorageDep,
) -> DeleteDocumentResponse:
    """Remove a stored document and release its filename for reuse. When the
    database is configured, the document's chunks and embeddings are removed
    as well (ON DELETE CASCADE)."""
    if supabase is not None:
        import psycopg

        document = None
        file_content = None
        file_path = None
        try:
            document = supabase.get_document(doc_id)
            if document is None:
                raise HTTPException(404, "Document not found.")
            file_path = document["file_path"]
            if file_path and file_path.startswith(STORAGE_PATH_PREFIX):
                file_content = storage.download(file_path)
                storage.delete(file_path)
            try:
                deleted = supabase.delete_document(doc_id)
            except psycopg.Error:
                if file_content is not None and file_path is not None:
                    content_type = (
                        "application/pdf"
                        if document["filename"].lower().endswith(".pdf")
                        else "text/plain"
                    )
                    try:
                        storage.upload(
                            file_path,
                            file_content,
                            content_type=content_type,
                        )
                    except SupabaseStorageError as restore_exc:
                        raise HTTPException(
                            503,
                            "Document deletion failed and its original file could not be restored.",
                        ) from restore_exc
                raise
        except psycopg.Error as exc:
            raise HTTPException(
                503, "Supabase storage is temporarily unavailable."
            ) from exc
        except SupabaseStorageError as exc:
            raise HTTPException(
                503,
                "The stored file could not be deleted; the document record is unchanged.",
            ) from exc
        if not deleted:
            raise HTTPException(404, "Document not found.")
        store.delete(doc_id)
    else:
        if store.get(doc_id) is None:
            raise HTTPException(404, "Document not found.")
        # Do not remove the API record unless vector cleanup succeeds.
        delete_document_vectors(doc_id)
        if not store.delete(doc_id):
            raise HTTPException(404, "Document not found.")
    return DeleteDocumentResponse(doc_id=doc_id, deleted=True, message="Document deleted.")
