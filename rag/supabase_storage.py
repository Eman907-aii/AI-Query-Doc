"""Private Supabase Storage operations using the authenticated REST API."""

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import Any, Callable
from urllib.parse import quote

import httpx

STORAGE_PATH_PREFIX = "rag/"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SupabaseStorageError(RuntimeError):
    """A safe, credential-free storage configuration or request error."""


class SupabaseObjectStorage:
    """Upload, download, and remove private bucket objects."""

    def __init__(
        self,
        supabase_url: str | None = None,
        service_role_key: str | None = None,
        bucket: str | None = None,
        *,
        timeout: float = 30.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._supabase_url = (
            supabase_url if supabase_url is not None else os.getenv("SUPABASE_URL", "")
        ).rstrip("/")
        self._service_role_key = (
            service_role_key
            if service_role_key is not None
            else os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        )
        self.bucket = (
            bucket if bucket is not None else os.getenv("SUPABASE_STORAGE_BUCKET", "documents")
        ).strip()
        self._timeout = timeout
        self._client_factory = client_factory or httpx.Client

    @staticmethod
    def object_path(filename: str, content_hash: str) -> str:
        """Return a deterministic, traversal-safe object key."""
        if not _SHA256_RE.fullmatch(content_hash):
            raise ValueError("content_hash must be a lowercase SHA-256 digest.")
        name = PurePosixPath(filename.replace("\\", "/")).name
        if not name or name in {".", ".."}:
            raise ValueError("filename must be a non-empty basename.")
        return f"{STORAGE_PATH_PREFIX}{content_hash}/{name}"

    def _base_url(self) -> str:
        if not self._supabase_url or not self._service_role_key or not self.bucket:
            raise SupabaseStorageError(
                "Supabase Storage requires SUPABASE_URL, "
                "SUPABASE_SERVICE_ROLE_KEY, and a bucket name."
            )
        endpoint = httpx.URL(self._supabase_url)
        if endpoint.scheme != "https" and endpoint.host not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise SupabaseStorageError("SUPABASE_URL must use HTTPS.")
        return (
            f"{self._supabase_url}/storage/v1/object/"
            f"{quote(self.bucket, safe='')}"
        )

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self._service_role_key,
            "Authorization": f"Bearer {self._service_role_key}",
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        content: bytes | None = None,
        json: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            with self._client_factory(timeout=self._timeout) as client:
                response = client.request(
                    method,
                    url,
                    headers=headers,
                    content=content,
                    json=json,
                )
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise SupabaseStorageError(
                "Supabase Storage request failed."
            ) from exc

    def upload(
        self,
        object_path: str,
        content: bytes,
        *,
        content_type: str,
    ) -> None:
        url = f"{self._base_url()}/{quote(object_path, safe='/')}"
        headers = self._headers(content_type)
        headers["x-upsert"] = "true"
        self._request("POST", url, headers=headers, content=content)

    def download(self, object_path: str) -> bytes | None:
        url = f"{self._base_url()}/{quote(object_path, safe='/')}"
        try:
            response = self._request("GET", url, headers=self._headers())
        except SupabaseStorageError as exc:
            if isinstance(exc.__cause__, httpx.HTTPStatusError) and exc.__cause__.response.status_code == 404:
                return None
            raise
        return response.content

    def delete(self, object_path: str) -> None:
        self._request(
            "DELETE",
            self._base_url(),
            headers=self._headers(),
            json={"prefixes": [object_path]},
        )
