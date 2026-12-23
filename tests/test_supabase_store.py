from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from rag.supabase_store import EMBEDDING_DIMENSION, SupabaseStore


def _mock_store(*, fetchone=()):
    cursor = MagicMock()
    cursor.__enter__.return_value = cursor
    cursor.fetchone.side_effect = list(fetchone)
    cursor.fetchall.return_value = []
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.cursor.return_value = cursor
    connect = MagicMock(return_value=connection)
    store = SupabaseStore(
        "postgresql://example.invalid/database",
        connect_factory=connect,
    )
    return store, connect, connection, cursor


def test_missing_database_url_fails_without_connecting(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    store = SupabaseStore()
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        store.match_document_chunks([0.0] * EMBEDDING_DIMENSION)


def test_insert_document_stores_processing_row_and_accepts_sha256():
    document_id = uuid.uuid4()
    store, connect, _, cursor = _mock_store(
        fetchone=[{"id": document_id, "status": "processing"}]
    )

    result = store.insert_document(
        filename="policy.pdf",
        title="Sample policy",
        document_type="policy",
        file_path="samples/policy.pdf",
        content_hash="a" * 64,
    )

    assert result.document_id == document_id
    assert result.status == "processing"
    assert result.created is True
    connect.assert_called_once_with("postgresql://example.invalid/database")
    query = cursor.execute.call_args.args[0]
    assert "INSERT INTO public.documents" in query
    assert "'processing'" in query
    assert cursor.execute.call_args.args[1][-1] == "a" * 64


def test_insert_document_returns_existing_sha256_duplicate():
    existing_id = uuid.uuid4()
    store, _, _, cursor = _mock_store(
        fetchone=[None, {"id": existing_id, "status": "active"}]
    )

    result = store.insert_document(
        filename="renamed.pdf",
        title="Same bytes",
        document_type="policy",
        file_path=None,
        content_hash="b" * 64,
    )

    assert result.document_id == existing_id
    assert result.status == "active"
    assert result.created is False
    assert "WHERE content_hash = %s" in cursor.execute.call_args.args[0]


def test_invalid_hash_is_rejected_before_connection():
    store, connect, _, _ = _mock_store()
    with pytest.raises(ValueError, match="SHA-256"):
        store.insert_document(
            filename="policy.pdf",
            title="Policy",
            document_type="policy",
            file_path=None,
            content_hash="not-a-hash",
        )
    connect.assert_not_called()


def test_chunk_insert_and_activation_are_transactionally_ordered():
    document_id = uuid.uuid4()
    store, _, _, cursor = _mock_store(
        fetchone=[{"status": "processing"}, {"id": document_id}]
    )
    chunks = [
        {
            "chunk_index": 0,
            "content": "Policy content",
            "embedding": [0.125] * EMBEDDING_DIMENSION,
            "metadata": {"page_number": 1},
        }
    ]

    count = store.insert_chunks_and_activate(document_id, chunks)

    assert count == 1
    assert "SELECT status FROM public.documents" in cursor.execute.call_args_list[0].args[0]
    assert "DELETE FROM public.document_chunks" in cursor.execute.call_args_list[1].args[0]
    insert_query, insert_values = cursor.executemany.call_args.args
    assert "INSERT INTO public.document_chunks" in insert_query
    assert "extensions.vector(384)" in insert_query
    assert len(insert_values[0][4].strip("[]").split(",")) == EMBEDDING_DIMENSION
    activation_query = cursor.execute.call_args_list[-1].args[0]
    assert "SET file_path = %s, status = 'active'" in activation_query


def test_chunk_insert_rejects_bad_embedding_before_connection():
    store, connect, _, _ = _mock_store()
    with pytest.raises(ValueError, match="exactly 384"):
        store.insert_chunks_and_activate(
            uuid.uuid4(),
            [{"chunk_index": 0, "content": "Text", "embedding": [0.0]}],
        )
    connect.assert_not_called()


def test_match_calls_exact_function_with_named_signature_order(caplog):
    store, _, _, cursor = _mock_store()
    expected = [{"chunk_id": uuid.uuid4(), "similarity": 0.8}]
    cursor.fetchall.return_value = expected

    with caplog.at_level("INFO", logger="rag.supabase_store"):
        results = store.match_document_chunks(
            [0.25] * EMBEDDING_DIMENSION,
            match_threshold=0.42,
            match_count=7,
        )

    assert results == expected
    query, params = cursor.execute.call_args.args
    assert "public.match_document_chunks" in query
    assert "%s::extensions.vector(384)" in query
    assert "%s::double precision" in query
    assert "%s::integer" in query
    assert params == ("[" + ",".join(["0.25"] * EMBEDDING_DIMENSION) + "]", 0.42, 7)
    assert "chunk_id, document_id, chunk_index, content, filename, title" in query
    assert "Vector search RPC returned 1 chunks." in caplog.text


def test_match_rejects_invalid_count_before_connection():
    store, connect, _, _ = _mock_store()
    with pytest.raises(ValueError, match="positive integer"):
        store.match_document_chunks(
            [0.0] * EMBEDDING_DIMENSION,
            match_count=0,
        )
    connect.assert_not_called()


def test_list_documents_reads_new_supabase_table():
        store, _, _, cursor = _mock_store()
        cursor.fetchall.return_value = [{"filename": "policy.pdf", "status": "active"}]

        documents = store.list_documents()

        assert documents == [{"filename": "policy.pdf", "status": "active"}]
        assert "FROM public.documents" in cursor.execute.call_args.args[0]
        assert "ORDER BY created_at DESC" in cursor.execute.call_args.args[0]


def test_delete_document_uses_fk_cascade_schema():
        document_id = uuid.uuid4()
        store, _, _, cursor = _mock_store(fetchone=[{"id": document_id}])

        assert store.delete_document(document_id) is True
        query, params = cursor.execute.call_args.args
        assert "DELETE FROM public.documents" in query
        assert params == (document_id,)


def test_failed_document_can_be_retried_without_changing_schema():
        document_id = uuid.uuid4()
        store, _, _, cursor = _mock_store(fetchone=[{"id": document_id}])

        assert store.retry_failed_document(document_id) is True
        query, params = cursor.execute.call_args.args
        assert "SET status = 'processing'" in query
        assert "WHERE id = %s AND status = 'failed'" in query
        assert params == (document_id,)
