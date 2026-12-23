"""FastAPI application factory and Uvicorn entry point."""

import hmac
import logging
import sys

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import RequestResponseEndpoint

from api.config import Settings
from api.routers import documents, health, qa
from api.services.qa import MockQAService, QAService
from api.services.storage import DocumentStore, InMemoryDocumentStore
from rag.supabase_store import SupabaseStore
from rag.supabase_storage import SupabaseObjectStorage

_RAG_DIAGNOSTIC_LOGGERS = (
    "api.services.supabase_rag",
    "rag.supabase_store",
)
_RAG_LOG_HANDLER_NAME = "ai_query_docs_rag_diagnostics_stderr"


def _configure_rag_diagnostic_logging() -> None:
    """Emit only sanitized RAG diagnostics at INFO without changing Uvicorn."""
    for logger_name in _RAG_DIAGNOSTIC_LOGGERS:
        app_logger = logging.getLogger(logger_name)
        app_logger.setLevel(logging.INFO)
        handler = next(
            (
                item
                for item in app_logger.handlers
                if item.get_name() == _RAG_LOG_HANDLER_NAME
            ),
            None,
        )
        if handler is not None and handler.stream is not sys.stderr:
            app_logger.removeHandler(handler)
            handler.close()
            handler = None
        if handler is None:
            handler = logging.StreamHandler(sys.stderr)
            handler.set_name(_RAG_LOG_HANDLER_NAME)
            handler.setLevel(logging.INFO)
            handler.setFormatter(
                logging.Formatter("%(levelname)s %(name)s: %(message)s")
            )
            app_logger.addHandler(handler)


def _select_qa_service(settings: Settings) -> QAService:
    """
    Choose the QA service based on the ``QA_MODE`` setting.

    "auto" (default):
        Use Supabase RAG when ``DATABASE_URL`` is present. If no database is
        configured, use the mock so the API still boots in demo mode.
    "rag":
        Force the real pipeline.  Fails at question time (HTTP 503) if
        credentials are missing — misconfiguration is loud, not silent.
    "mock":
        Force the cited mock response (deterministic contract tests).

    Credentials are read from ``settings`` rather than ``os.getenv()`` so
    values supplied only in ``.env`` are detected. A database-configured app
    always selects grounded retrieval; missing Groq configuration is reported
    as HTTP 503 at question time instead of switching to demo answers.
    """
    mode = settings.QA_MODE.strip().lower()
    has_db = bool(settings.DATABASE_URL)

    if mode == "mock":
        return MockQAService()

    if mode == "rag" or (mode == "auto" and has_db):
        if has_db:
            from api.services.supabase_rag import SupabaseRAGQAService
            return SupabaseRAGQAService(settings, SupabaseStore(settings.DATABASE_URL))
        from api.services.rag import RAGQAService
        return RAGQAService(settings)

    if mode == "auto":
        return MockQAService()

    raise ValueError(
        f"QA_MODE must be 'auto', 'rag' or 'mock', got {settings.QA_MODE!r}."
    )


def create_app(
    *,
    settings: Settings | None = None,
    document_store: DocumentStore | None = None,
    qa_service: QAService | None = None,
    supabase_store: SupabaseStore | None = None,
    supabase_storage: SupabaseObjectStorage | None = None,
) -> FastAPI:
    _configure_rag_diagnostic_logging()
    settings = settings if settings is not None else Settings.from_env()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Store PDF and TXT documents and ask questions with citations. "
        "With DATABASE_URL configured, documents use Supabase RAG; without it, "
        "the app uses process-local demo services.",
        openapi_tags=[
            {"name": "System", "description": "Service health and environment."},
            {"name": "Q&A", "description": "Questions, answers and source citations."},
            {"name": "Documents", "description": "Document uploads, inventory and deletion."},
        ],
    )
    app.state.settings = settings
    app.state.document_store = (
        document_store if document_store is not None else InMemoryDocumentStore()
    )
    if supabase_store is not None:
        app.state.supabase_store = supabase_store
    elif settings.DATABASE_URL:
        app.state.supabase_store = SupabaseStore(settings.DATABASE_URL)
    else:
        app.state.supabase_store = None
    app.state.supabase_storage = (
        supabase_storage
        if supabase_storage is not None
        else SupabaseObjectStorage(
            settings.SUPABASE_URL,
            settings.SUPABASE_SERVICE_ROLE_KEY,
            settings.SUPABASE_STORAGE_BUCKET,
        )
    )
    app.state.qa_service = (
        qa_service if qa_service is not None else _select_qa_service(settings)
    )

    @app.middleware("http")
    async def api_authentication(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path == "/health":
            return await call_next(request)

        auth_token = settings.API_AUTH_TOKEN
        auth_required = (
            bool(auth_token)
            or bool(settings.DATABASE_URL)
            or settings.APP_ENV.strip().lower() == "production"
        )
        if not auth_required:
            return await call_next(request)
        if not auth_token:
            return JSONResponse(
                {"detail": "API authentication is not configured."},
                status_code=503,
            )

        authorization = request.headers.get("authorization", "")
        scheme, separator, supplied_token = authorization.partition(" ")
        if (
            not separator
            or scheme.lower() != "bearer"
            or not hmac.compare_digest(
                supplied_token.strip().encode("utf-8"),
                auth_token.encode("utf-8"),
            )
        ):
            return JSONResponse(
                {"detail": "Authentication required."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    @app.middleware("http")
    async def json_upload_errors(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        # max_body_size on include_router emits a plain-text 413 before routing;
        # convert it to JSON so all error responses share the same shape.
        content_type = response.headers.get("content-type", "")
        if response.status_code == 413 and content_type.startswith("text/plain"):
            return JSONResponse(
                {"detail": f"File exceeds the {settings.MAX_FILE_SIZE_MB} MB limit."},
                status_code=413,
            )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.include_router(health.router)
    app.include_router(qa.router)
    # max_body_size limits the total multipart body before it is buffered,
    # catching oversized uploads at the ASGI level.  The 64 KB headroom covers
    # multipart boundary framing and part headers on top of the raw file bytes.
    # Requires FastAPI >=0.165.0.
    app.include_router(documents.router, max_body_size=settings.max_file_size_bytes + 64 * 1024)
    return app


app = create_app()
