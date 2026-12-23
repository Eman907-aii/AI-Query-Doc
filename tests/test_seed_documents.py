from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import patch

from rag.supabase_store import DocumentInsertResult, EMBEDDING_DIMENSION
import scripts.seed_documents as seeder
from scripts.seed_documents import POLICIES, ensure_policy_pdfs, seed_documents
from rag.supabase_storage import STORAGE_PATH_PREFIX


class FakeEmbedder:
    def embed_chunks(self, chunks, *, text_key):
        return [
            {**chunk, "embedding": [float(chunk["index"])] * EMBEDDING_DIMENSION}
            for chunk in chunks
        ]


class FakeStore:
    def __init__(self, *, duplicate_status: str | None = None):
        self.duplicate_status = duplicate_status
        self.document_ids: dict[str, uuid.UUID] = {}
        self.statuses: dict[uuid.UUID, str] = {}
        self.inserted_chunks: dict[uuid.UUID, list[dict]] = {}
        self.failed: list[uuid.UUID] = []
        self.retried: list[uuid.UUID] = []
        self.file_paths: dict[uuid.UUID, str | None] = {}

    def insert_document(self, **kwargs):
        if self.duplicate_status is not None:
            doc_id = self.document_ids.setdefault(kwargs["content_hash"], uuid.uuid4())
            return DocumentInsertResult(doc_id, self.duplicate_status, False)
        doc_id = uuid.uuid4()
        self.document_ids[kwargs["content_hash"]] = doc_id
        self.statuses[doc_id] = "processing"
        return DocumentInsertResult(doc_id, "processing", True)

    def retry_failed_document(self, document_id):
        self.retried.append(document_id)
        return True

    def insert_chunks_and_activate(self, document_id, chunks, *, file_path=None):
        self.inserted_chunks[document_id] = list(chunks)
        self.file_paths[document_id] = file_path
        self.statuses[document_id] = "active"
        return len(self.inserted_chunks[document_id])

    def mark_document_failed(self, document_id):
        self.failed.append(document_id)
        self.statuses[document_id] = "failed"


class FakeStorage:
    def __init__(self):
        self.uploaded = []
        self.deleted = []

    @staticmethod
    def object_path(filename, content_hash):
        return f"{STORAGE_PATH_PREFIX}{content_hash}/{filename}"

    def upload(self, path, content, *, content_type):
        self.uploaded.append((path, content, content_type))

    def delete(self, path):
        self.deleted.append(path)


def test_seed_generates_and_indexes_all_three_dummy_policies(tmp_path: Path):
    store = FakeStore()

    results = seed_documents(
        store=store,
        samples_dir=tmp_path,
        embedder=FakeEmbedder(),
    )

    assert len(results) == 3
    assert {result.title for result in results} == {policy.title for policy in POLICIES}
    assert all(result.status == "active" and result.chunks > 0 for result in results)
    assert len(store.inserted_chunks) == 3
    paths = ensure_policy_pdfs(tmp_path)
    assert all(path.read_bytes().startswith(b"%PDF-") for path in paths.values())
    assert all(
        len(chunk["embedding"]) == EMBEDDING_DIMENSION
        for chunks in store.inserted_chunks.values()
        for chunk in chunks
    )


def test_duplicate_active_documents_are_skipped_without_embedding(tmp_path: Path):
    class NoEmbedding:
        def embed_chunks(self, *_args, **_kwargs):
            raise AssertionError("A duplicate active document must not be re-embedded.")

    results = seed_documents(
        store=FakeStore(duplicate_status="active"),
        samples_dir=tmp_path,
        embedder=NoEmbedding(),
    )

    assert [result.status for result in results] == ["duplicate"] * 3


def test_failed_embedding_marks_document_failed(tmp_path: Path):
    class BrokenEmbedder:
        def embed_chunks(self, *_args, **_kwargs):
            raise RuntimeError("offline test failure")

    store = FakeStore()
    results = seed_documents(
        store=store,
        samples_dir=tmp_path,
        embedder=BrokenEmbedder(),
    )

    assert [result.status for result in results] == ["failed"] * 3
    assert len(store.failed) == 3
    assert not store.inserted_chunks


def test_seed_persists_policy_pdf_in_configured_storage(tmp_path: Path):
    store = FakeStore()
    storage = FakeStorage()

    results = seed_documents(
        store=store,
        storage=storage,
        samples_dir=tmp_path,
        embedder=FakeEmbedder(),
    )

    assert all(result.status == "active" for result in results)
    assert len(storage.uploaded) == 3
    assert all(
        store.file_paths[document_id].startswith(STORAGE_PATH_PREFIX)
        for document_id in store.inserted_chunks
    )


def test_existing_policy_pdf_is_not_overwritten(tmp_path: Path):
    path = tmp_path / POLICIES[0].filename
    path.write_bytes(b"keep existing content")

    paths = ensure_policy_pdfs(tmp_path)

    assert paths[POLICIES[0].title] == path
    assert path.read_bytes() == b"keep existing content"


def test_cli_loads_project_env_before_seeding():
    with (
        patch.object(seeder, "load_dotenv") as load_env,
        patch.object(seeder, "SupabaseObjectStorage") as storage_factory,
        patch.object(seeder, "seed_documents", return_value=[]) as seed,
    ):
        assert seeder.main() == 0

    load_env.assert_called_once_with(seeder.PROJECT_ROOT / ".env")
    storage_factory.assert_called_once_with()
    seed.assert_called_once_with(storage=storage_factory.return_value)
