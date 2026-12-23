"""HTTP client and document schema adapter for the AI QueryDocs Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal
from urllib.parse import quote

from dotenv import load_dotenv
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

load_dotenv()

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
HEALTH_TIMEOUT_SECONDS = 5.0
ASK_TIMEOUT_SECONDS = 30.0
MAX_UPLOAD_SIZE_MB = 10

class DocumentItem(BaseModel):
    """Stable document fields consumed by the UI."""

    model_config = ConfigDict(strict=True, frozen=True)
    doc_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    file_type: Literal["PDF", "TXT"]
    size_bytes: int | None = Field(gt=0)
    uploaded_at: str = Field(min_length=1)
    status: Literal["stored_mock", "indexed", "active", "processing", "failed"]


def _normalize_document(payload: dict) -> DocumentItem:
    # TODO (Day 5 Backend Schema Sync): Map renamed backend fields here for list and upload.
    return DocumentItem.model_validate(payload)


@dataclass(frozen=True, slots=True)
class ApiResult:
    """Structured result returned by all UI API client functions."""

    ok: bool
    data: Any = None
    error: str | None = None
    status_code: int | None = None
    offline: bool = False


def get_app_name() -> str:
    """Return the configured application display name."""
    raw = os.getenv("APP_NAME")
    if raw is None or not raw.strip():
        return "AI QueryDocs"
    return raw.strip()


def get_api_base_url() -> str:
    """Resolve the FastAPI base URL from environment variables."""
    explicit_url = os.getenv("API_BASE_URL")
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")

    raw_host = os.getenv("API_HOST")
    host = raw_host.strip() if raw_host and raw_host.strip() else DEFAULT_API_HOST
    if host in {"0.0.0.0", "::"}:
        host = DEFAULT_API_HOST

    raw_port = os.getenv("API_PORT")
    if raw_port is None or not raw_port.strip():
        port = DEFAULT_API_PORT
    else:
        try:
            port = int(raw_port.strip())
        except ValueError as exc:
            raise ValueError(
                f"API_PORT must be a valid integer, got {raw_port!r}."
            ) from exc

    return f"http://{host}:{port}"


def _get_api_auth_token() -> str:
    """Read the backend bearer token from server environment or Streamlit secrets."""
    token = os.getenv("API_AUTH_TOKEN", "").strip()
    if token:
        return token

    from streamlit.errors import StreamlitSecretNotFoundError
    import streamlit as st

    try:
        return str(st.secrets["API_AUTH_TOKEN"]).strip()
    except (KeyError, StreamlitSecretNotFoundError):
        return ""


def format_file_size(size_bytes: int | None) -> str:
    """Format a byte count into a concise human-readable label."""
    if size_bytes is None:
        return "Size unavailable"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _extract_error_detail(response: httpx.Response) -> str | None:
    """Extract a readable error detail from a failed HTTP response when available."""
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:200] if text else None

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and first.get("msg"):
                return str(first["msg"])
    return None


def _request_json(
    method: str,
    path: str,
    *,
    base_url: str | None = None,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    timeout: float = HEALTH_TIMEOUT_SECONDS,
) -> ApiResult:
    """Execute an HTTP JSON request and map failures to user-friendly ApiResult objects."""
    try:
        resolved_base_url = (base_url or get_api_base_url()).rstrip("/")
    except ValueError as exc:
        return ApiResult(ok=False, error=str(exc))

    url = f"{resolved_base_url}{path}"
    headers: dict[str, str] = {}
    if path != "/health":
        token = _get_api_auth_token()
        if token:
            endpoint = httpx.URL(resolved_base_url)
            if endpoint.scheme != "https" and endpoint.host not in {
                "localhost",
                "127.0.0.1",
                "::1",
            }:
                return ApiResult(
                    ok=False,
                    error="API_AUTH_TOKEN can only be sent to HTTPS endpoints.",
                )
            headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(
                method,
                url,
                json=json_payload,
                files=files,
                headers=headers,
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.ConnectError:
        return ApiResult(
            ok=False,
            offline=True,
            error=(
                f"Cannot connect to the FastAPI server at {resolved_base_url}. "
                "Please ensure the backend is running."
            ),
        )
    except httpx.TimeoutException:
        return ApiResult(
            ok=False,
            offline=True,
            error=(
                f"The request to {path} timed out after {timeout:.0f}s. "
                "Please try again."
            ),
        )
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        detail = _extract_error_detail(exc.response)
        message = f"API returned HTTP {status_code}"
        if detail:
            message = f"{message}: {detail}"
        return ApiResult(ok=False, error=message, status_code=status_code)
    except httpx.RequestError as exc:
        return ApiResult(
            ok=False,
            offline=True,
            error=f"Network error while contacting the API: {exc}",
        )
    except ValueError:
        return ApiResult(
            ok=False,
            error=f"The API returned an invalid JSON response from {path}.",
        )

    return ApiResult(ok=True, data=payload)


def check_health(
    *,
    base_url: str | None = None,
    timeout: float = HEALTH_TIMEOUT_SECONDS,
) -> ApiResult:
    """Call GET /health on the FastAPI backend and return a structured ApiResult."""
    result = _request_json(
        "GET",
        "/health",
        base_url=base_url,
        timeout=timeout,
    )
    if not result.ok:
        return result
    if not isinstance(result.data, dict):
        return ApiResult(
            ok=False,
            error="Unexpected /health response format: expected a JSON object.",
        )
    return result


def ask_question(
    question: str,
    *,
    base_url: str | None = None,
    timeout: float = ASK_TIMEOUT_SECONDS,
) -> ApiResult:
    """Call POST /ask with a validated user question and return normalized answer and sources."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return ApiResult(
            ok=False,
            error="Please enter a non-empty question before submitting.",
        )

    result = _request_json(
        "POST",
        "/ask",
        base_url=base_url,
        json_payload={"question": cleaned_question},
        timeout=timeout,
    )
    if not result.ok:
        return result
    if not isinstance(result.data, dict):
        return ApiResult(
            ok=False,
            error="Unexpected /ask response format: expected a JSON object.",
        )

    raw_sources = result.data.get("sources")
    normalized_sources: list[dict[str, Any]] = []
    if isinstance(raw_sources, list):
        for item in raw_sources:
            if not isinstance(item, dict):
                continue
            raw_page = item.get("page")
            page_num = (
                raw_page
                if isinstance(raw_page, int) and not isinstance(raw_page, bool)
                else None
            )
            normalized_sources.append(
                {
                    "doc": str(item.get("doc") or "Unknown document"),
                    "page": page_num,
                    "snippet": str(item.get("snippet") or ""),
                }
            )

    answer = str(result.data.get("answer") or "")
    return ApiResult(
        ok=True,
        data={
            "answer": answer,
            "sources": normalized_sources,
        },
    )


def list_documents() -> ApiResult:
    """Fetch the current backend inventory in its newest-first order."""
    result = _request_json("GET", "/documents")
    if not result.ok:
        return result
    try:
        rows = result.data["documents"]
        total = result.data["total"]
        if not isinstance(rows, list) or type(total) is not int or total != len(rows):
            raise ValueError
        documents = [_normalize_document(row) for row in rows]
    except (KeyError, TypeError, ValueError):
        return ApiResult(ok=False, error="The API returned an invalid document list.")
    return ApiResult(ok=True, data={"documents": documents, "total": total})


def upload_document(filename: str, content_bytes: bytes, content_type: str) -> ApiResult:
    """Send one native attachment as the backend's multipart file field."""
    result = _request_json(
        "POST", "/upload",
        files={"file": (filename, content_bytes, content_type or "application/octet-stream")},
        timeout=30.0,
    )
    if not result.ok:
        return result
    try:
        document = _normalize_document(result.data["document"])
    except (KeyError, TypeError, ValidationError):
        return ApiResult(
            ok=False,
            error="The API returned an invalid upload receipt. Use Refresh to reload sources.",
        )
    return ApiResult(ok=True, data=document)


def delete_document(doc_id: str) -> ApiResult:
    """Delete by backend ID. A missing document is already in the requested state."""
    result = _request_json("DELETE", f"/documents/{quote(doc_id, safe='')}")
    if result.status_code == 404:
        return ApiResult(ok=True, status_code=404)
    return result
