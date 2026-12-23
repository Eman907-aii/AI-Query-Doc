from __future__ import annotations

import httpx
import pytest

from rag.supabase_storage import (
    STORAGE_PATH_PREFIX,
    SupabaseObjectStorage,
    SupabaseStorageError,
)

_TOKEN = "offline-service-role-key"
_HASH = "a" * 64


def _client_factory(handler):
    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        return httpx.Client(transport=transport, **kwargs)

    return factory


def test_object_path_is_deterministic_and_traversal_safe():
    path = SupabaseObjectStorage.object_path("../secret.txt", _HASH)

    assert path == f"{STORAGE_PATH_PREFIX}{_HASH}/secret.txt"


def test_upload_uses_private_bucket_auth_and_binary_content():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"Key": "stored"})

    storage = SupabaseObjectStorage(
        "https://project.supabase.co",
        _TOKEN,
        "private-documents",
        client_factory=_client_factory(handler),
    )
    storage.upload(f"{STORAGE_PATH_PREFIX}{_HASH}/policy.pdf", b"%PDF", content_type="application/pdf")

    request = requests[0]
    assert request.method == "POST"
    assert "/storage/v1/object/private-documents/" in str(request.url)
    assert request.headers["authorization"] == f"Bearer {_TOKEN}"
    assert request.headers["apikey"] == _TOKEN
    assert request.headers["x-upsert"] == "true"
    assert request.content == b"%PDF"


def test_download_and_delete_use_storage_rest_endpoints():
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, content=b"original")
        return httpx.Response(200, json={"data": []})

    storage = SupabaseObjectStorage(
        "https://project.supabase.co",
        _TOKEN,
        client_factory=_client_factory(handler),
    )
    path = f"{STORAGE_PATH_PREFIX}{_HASH}/policy.txt"

    assert storage.download(path) == b"original"
    storage.delete(path)

    assert requests[0].method == "GET"
    assert requests[1].method == "DELETE"
    assert requests[1].read() == b'{"prefixes":["' + path.encode() + b'"]}'


def test_storage_missing_configuration_fails_before_network_request():
    storage = SupabaseObjectStorage()

    with pytest.raises(SupabaseStorageError, match="SUPABASE_URL"):
        storage.upload("rag/path/file.pdf", b"x", content_type="application/pdf")


def test_storage_refuses_plain_http_for_non_local_supabase_urls():
    storage = SupabaseObjectStorage("http://project.supabase.co", _TOKEN)

    with pytest.raises(SupabaseStorageError, match="HTTPS"):
        storage.upload("rag/path/file.pdf", b"x", content_type="application/pdf")
