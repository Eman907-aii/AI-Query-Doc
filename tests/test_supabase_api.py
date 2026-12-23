from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.services.qa import MockQAService
from api.services.storage import InMemoryDocumentStore
from api.services.supabase_rag import SupabaseRAGQAService
from rag.supabase_store import DocumentInsertResult, EMBEDDING_DIMENSION
from rag.supabase_storage import STORAGE_PATH_PREFIX, SupabaseStorageError


class FakeSupabaseStore:
    def __init__(self):
        self.document_id = uuid.uuid4()
        self.status = "processing"
        self.rows = []
        self.deleted = False
        self.delete_error = None
        self.duplicate = False
        self.file_path = None

    def get_document_by_filename(self, filename):
        return None

    def insert_document(self, **kwargs):
        return DocumentInsertResult(
            document_id=self.document_id,
            status="active" if self.duplicate else self.status,
            created=not self.duplicate,
        )

    def insert_chunks_and_activate(self, document_id, chunks, *, file_path=None):
        self.status = "active"
        self.file_path = file_path
        return len(list(chunks))

    def mark_document_failed(self, document_id):
        self.status = "failed"

    def list_documents(self):
        return self.rows

    def get_document(self, document_id):
        if self.deleted:
            return None
        return {
            "id": document_id,
            "filename": "policy.txt",
            "file_path": self.file_path,
        }

    def delete_document(self, document_id):
        if self.delete_error:
            raise self.delete_error
        self.deleted = True
        return True


class FakeStorage:
    def __init__(self):
        self.uploaded = []
        self.deleted = []

    @staticmethod
    def object_path(filename, content_hash):
        return f"{STORAGE_PATH_PREFIX}{content_hash}/{filename}"

    def upload(self, path, content, *, content_type):
        self.uploaded.append((path, content, content_type))

    def download(self, path):
        return None

    def delete(self, path):
        self.deleted.append(path)


class FakeEmbedder:
    def embed_one(self, text):
        return [0.0] * EMBEDDING_DIMENSION


class FakeAnswerService:
    def __init__(self, answer_text):
        self.answer_texts = (
            list(answer_text) if isinstance(answer_text, list) else [answer_text]
        )
        self.received = None
        self.calls = []

    def answer(self, question, chunks, *, citation_retry=False):
        self.received = (question, chunks)
        self.calls.append(citation_retry)
        answer_index = min(len(self.calls) - 1, len(self.answer_texts) - 1)
        return SimpleNamespace(answer_text=self.answer_texts[answer_index])


def _client(store=None, documents=None, *, authenticated=True, storage=None):
    token = "offline-test-api-token-value-32-chars"
    settings = Settings(
        DATABASE_URL="postgresql://offline-test",
        API_AUTH_TOKEN=token,
    )
    return TestClient(
        create_app(
            settings=settings,
            document_store=documents or InMemoryDocumentStore(),
            qa_service=MockQAService(),
            supabase_store=store or FakeSupabaseStore(),
            supabase_storage=storage or FakeStorage(),
        ),
        headers={"Authorization": f"Bearer {token}"} if authenticated else {},
    )


def test_supabase_upload_uses_rag_pipeline_and_preserves_receipt_shape():
    supabase = FakeSupabaseStore()
    storage = FakeStorage()
    client = _client(supabase, storage=storage)
    with (
        patch(
            "api.services.supabase_pipeline._extract",
            return_value=[{"page": 1, "text": "Policy information."}],
        ),
        patch(
            "api.services.supabase_pipeline._chunk",
            return_value=[{"index": 0, "page": 1, "text": "Policy information."}],
        ),
        patch(
            "api.services.supabase_pipeline._embed",
            return_value=[{
                "index": 0,
                "page": 1,
                "text": "Policy information.",
                "embedding": [0.1] * EMBEDDING_DIMENSION,
            }],
        ),
    ):
        response = client.post(
            "/upload",
            files={"file": ("policy.txt", b"Policy information.", "text/plain")},
        )

    assert response.status_code == 201, response.text
    body = response.json()
    assert set(body["document"]) == {
        "doc_id", "filename", "file_type", "size_bytes", "uploaded_at", "status",
    }
    assert body["document"]["doc_id"] == str(supabase.document_id)
    assert body["document"]["status"] == "active"
    assert body["document"]["size_bytes"] == len(b"Policy information.")
    assert "1 chunks" in body["message"]
    assert supabase.status == "active"
    assert storage.uploaded == [
        (
            supabase.file_path,
            b"Policy information.",
            "text/plain",
        )
    ]


def test_supabase_upload_rejects_sha256_duplicate():
    supabase = FakeSupabaseStore()
    supabase.duplicate = True
    response = _client(supabase).post(
        "/upload",
        files={"file": ("renamed.txt", b"identical bytes", "text/plain")},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "A document with identical content already exists."


def test_supabase_upload_marks_extraction_failure_and_returns_400():
    supabase = FakeSupabaseStore()
    with patch(
        "api.services.supabase_pipeline._extract",
        side_effect=ValueError("not readable"),
    ):
        response = _client(supabase).post(
            "/upload",
            files={"file": ("policy.txt", b"not readable", "text/plain")},
        )

    assert response.status_code == 400
    assert supabase.status == "failed"


def test_supabase_upload_marks_document_failed_when_storage_upload_fails():
    class BrokenStorage(FakeStorage):
        def upload(self, path, content, *, content_type):
            raise SupabaseStorageError("offline storage failure")

    supabase = FakeSupabaseStore()
    response = _client(supabase, storage=BrokenStorage()).post(
        "/upload",
        files={"file": ("policy.txt", b"Policy information.", "text/plain")},
    )

    assert response.status_code == 503
    assert supabase.status == "failed"
    assert supabase.file_path is None


def test_supabase_document_list_exposes_database_metadata_and_unknown_size():
    supabase = FakeSupabaseStore()
    supabase.rows = [{
        "id": uuid.uuid4(),
        "filename": "seeded.pdf",
        "created_at": datetime(2025, 1, 1, tzinfo=timezone.utc),
        "status": "active",
    }]
    response = _client(supabase).get("/documents")

    assert response.status_code == 200
    document = response.json()["documents"][0]
    assert document["filename"] == "seeded.pdf"
    assert document["status"] == "active"
    assert document["size_bytes"] is None


def test_supabase_delete_database_error_is_not_swallowed():
    supabase = FakeSupabaseStore()
    supabase.delete_error = psycopg.OperationalError("offline")
    response = _client(supabase).delete(f"/documents/{supabase.document_id}")

    assert response.status_code == 503
    assert response.json() == {"detail": "Supabase storage is temporarily unavailable."}
    assert supabase.deleted is False


def test_supabase_delete_storage_error_preserves_database_record():
    class BrokenStorage(FakeStorage):
        def delete(self, path):
            raise SupabaseStorageError("offline storage failure")

    supabase = FakeSupabaseStore()
    supabase.file_path = f"{STORAGE_PATH_PREFIX}{'a' * 64}/policy.txt"
    response = _client(supabase, storage=BrokenStorage()).delete(
        f"/documents/{supabase.document_id}"
    )

    assert response.status_code == 503
    assert supabase.deleted is False
    assert response.json()["detail"] == (
        "The stored file could not be deleted; the document record is unchanged."
    )


def test_supabase_delete_restores_original_file_if_database_delete_fails():
    class RestorableStorage(FakeStorage):
        def download(self, path):
            return b"original file"

    supabase = FakeSupabaseStore()
    supabase.file_path = f"{STORAGE_PATH_PREFIX}{'a' * 64}/policy.txt"
    supabase.delete_error = psycopg.OperationalError("offline")
    storage = RestorableStorage()

    response = _client(supabase, storage=storage).delete(
        f"/documents/{supabase.document_id}"
    )

    assert response.status_code == 503
    assert supabase.deleted is False
    assert storage.deleted == [supabase.file_path]
    assert storage.uploaded == [
        (supabase.file_path, b"original file", "text/plain")
    ]


def test_protected_supabase_routes_reject_missing_bearer_token():
    supabase = FakeSupabaseStore()
    client = _client(supabase, authenticated=False)

    assert client.get("/documents").status_code == 401
    assert client.post("/ask", json={"question": "test"}).status_code == 401
    assert client.get("/health").status_code == 200


def test_production_mode_fails_closed_when_api_token_is_unconfigured():
    client = TestClient(
        create_app(
            settings=Settings(APP_ENV="production"),
            qa_service=MockQAService(),
        )
    )

    assert client.get("/documents").status_code == 503
    assert client.get("/health").status_code == 200


def test_supabase_delete_removes_storage_object_and_database_record():
    supabase = FakeSupabaseStore()
    storage = FakeStorage()
    supabase.file_path = f"{STORAGE_PATH_PREFIX}{'a' * 64}/policy.txt"
    response = _client(supabase, storage=storage).delete(
        f"/documents/{supabase.document_id}"
    )

    assert response.status_code == 200
    assert supabase.deleted is True
    assert storage.deleted == [supabase.file_path]


def _retrieval_row(*, metadata=None):
    return {
        "chunk_id": uuid.uuid4(),
        "document_id": uuid.uuid4(),
        "chunk_index": 2,
        "content": "Employees receive paid leave.",
        "filename": "leave.pdf",
        "title": "Leave policy",
        "metadata": metadata or {"page_number": 4},
        "similarity": 0.81,
    }


def test_supabase_qa_calls_rpc_and_returns_grounded_source():
    supabase = FakeSupabaseStore()
    row = _retrieval_row()
    supabase.match_document_chunks = lambda *args, **kwargs: [row]
    llm = FakeAnswerService("Employees receive paid leave [1].")
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test", GROQ_API_KEY="test-key"),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=llm,
    )

    response = service.answer("What leave do employees receive?")

    assert response.answer == "Employees receive paid leave [1]."
    assert response.sources[0].doc == "leave.pdf"
    assert response.sources[0].page == 4
    assert response.sources[0].snippet == row["content"]
    assert llm.received[0] == "What leave do employees receive?"
    assert llm.received[1][0].chunk_index == 2
    assert llm.calls == [False]


def test_supabase_qa_logs_sanitized_retrieval_diagnostics(caplog):
    supabase = FakeSupabaseStore()
    valid_row = _retrieval_row()
    invalid_page_row = _retrieval_row(metadata={"page_number": 0})
    supabase.match_document_chunks = lambda *args, **kwargs: [
        valid_row,
        invalid_page_row,
    ]
    llm = FakeAnswerService("Employees receive paid leave [1].")
    service = SupabaseRAGQAService(
        Settings(
            DATABASE_URL="postgresql://db-user:db-password-not-for-logs@db.example.test/app",
            GROQ_API_KEY="groq-secret-not-for-logs",
            API_AUTH_TOKEN="api-auth-token-not-for-logs-32chars",
        ),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=llm,
    )

    with caplog.at_level("INFO", logger="api.services.supabase_rag"):
        service.answer("What leave do employees receive?")

    logs = caplog.text
    assert "RAG received 2 chunks from retrieval RPC." in logs
    assert "chunk_index=2 similarity=0.8100 page_metadata_valid=True" in logs
    assert "page_metadata_valid=False" in logs
    assert "RAG chunks remaining after validation: 1." in logs
    assert "leave.pdf" not in logs
    filename_hash = hashlib.sha256(b"leave.pdf").hexdigest()[:12]
    assert filename_hash not in logs
    assert hashlib.sha256(b"leave.pdf").hexdigest() not in logs
    assert "filename=" not in logs
    assert valid_row["content"] not in logs
    assert "What leave do employees receive?" not in logs
    assert "groq-secret-not-for-logs" not in logs
    assert "db-password-not-for-logs" not in logs
    assert "api-auth-token-not-for-logs-32chars" not in logs
    assert "RAG citation validation:" in logs
    assert "Groq answer generated" not in logs


@pytest.mark.parametrize(
    ("answer_text", "expected_flags", "should_pass"),
    [
        (
            "",
            "answer_nonempty=False has_citation=False all_citations_in_range=False",
            False,
        ),
        (
            "Unsupported answer.",
            "answer_nonempty=True has_citation=False all_citations_in_range=False",
            False,
        ),
        (
            "Claim with source [2].",
            "answer_nonempty=True has_citation=True all_citations_in_range=False",
            False,
        ),
        (
            "Claim with source [1].",
            "answer_nonempty=True has_citation=True all_citations_in_range=True",
            True,
        ),
    ],
)
def test_supabase_qa_logs_privacy_safe_citation_validation(
    answer_text,
    expected_flags,
    should_pass,
    caplog,
):
    row = _retrieval_row()
    supabase = FakeSupabaseStore()
    supabase.match_document_chunks = lambda *args, **kwargs: [row]
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test", GROQ_API_KEY="test-key"),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=FakeAnswerService(answer_text),
    )

    with caplog.at_level("INFO", logger="api.services.supabase_rag"):
        response = service.answer("What leave?")

    diagnostic = next(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("RAG citation validation:")
    )
    assert diagnostic == (
        f"RAG citation validation: {expected_flags} "
        f"retrieved_chunk_count=1 final_validation_passed={should_pass}."
    )
    if answer_text:
        assert answer_text not in diagnostic
    assert row["content"] not in diagnostic
    assert row["filename"] not in diagnostic
    assert "[1]" not in diagnostic
    assert "[2]" not in diagnostic
    if should_pass:
        assert response.answer == answer_text
    else:
        assert response.answer.startswith(
            "The answer to your question could not be found"
        )


@pytest.mark.parametrize(
    "answer_text",
    ["Unsupported answer.", "Claim with unknown source [2]."],
)
def test_supabase_qa_fails_closed_without_valid_citations(answer_text):
    supabase = FakeSupabaseStore()
    supabase.match_document_chunks = lambda *args, **kwargs: [_retrieval_row()]
    llm = FakeAnswerService(answer_text)
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test", GROQ_API_KEY="test-key"),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=llm,
    )

    response = service.answer("What leave?")

    assert response.answer.startswith("The answer to your question could not be found")
    assert response.sources == []
    assert llm.calls == [False, True]


def test_supabase_qa_retries_once_and_accepts_a_valid_citation():
    supabase = FakeSupabaseStore()
    supabase.match_document_chunks = lambda *args, **kwargs: [_retrieval_row()]
    llm = FakeAnswerService(["Uncited draft.", "Grounded answer [1]."])
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test", GROQ_API_KEY="test-key"),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=llm,
    )

    response = service.answer("What leave?")

    assert response.answer == "Grounded answer [1]."
    assert len(response.sources) == 1
    assert llm.calls == [False, True]


def test_supabase_qa_returns_not_found_without_search_hits(caplog):
    supabase = FakeSupabaseStore()
    supabase.match_document_chunks = lambda *args, **kwargs: []
    llm = FakeAnswerService("should not be called")
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test", GROQ_API_KEY="test-key"),
        supabase,
        embedding_service=FakeEmbedder(),
        answer_service=llm,
    )

    with caplog.at_level("INFO", logger="api.services.supabase_rag"):
        response = service.answer("Unrelated question")

    assert response.sources == []
    assert llm.received is None
    assert "RAG received 0 chunks from retrieval RPC." in caplog.text
    assert "RAG chunks remaining after validation: 0." in caplog.text


def test_supabase_qa_requires_groq_without_falling_back_to_mock():
    supabase = FakeSupabaseStore()
    service = SupabaseRAGQAService(
        Settings(DATABASE_URL="postgresql://offline-test"),
        supabase,
        embedding_service=FakeEmbedder(),
    )

    with pytest.raises(HTTPException) as error:
        service.answer("Question")

    assert getattr(error.value, "status_code", None) == 503
