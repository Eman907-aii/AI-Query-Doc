"""Typed API configuration. Process variables take precedence over the project .env."""

import json
import os
from pathlib import Path
from typing import ClassVar

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    APP_NAME: str = Field(default="AI QueryDocs", min_length=1)
    APP_VERSION: str = Field(default="0.2.0", min_length=1)
    APP_ENV: str = Field(default="development", min_length=1)
    API_HOST: str = Field(default="127.0.0.1", min_length=1)
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    CORS_ORIGINS: tuple[str, ...] = ("http://localhost:8501", "http://127.0.0.1:8501")
    MAX_FILE_SIZE_MB: int = Field(default=10, gt=0)
    ALLOWED_EXTENSIONS: ClassVar[tuple[str, ...]] = (".pdf", ".txt")

    # ---- Credentials (safe empty-string defaults) ----
    # Loaded from .env by from_env(); never logged or exposed in responses.
    DATABASE_URL: str = Field(default="")
    GROQ_API_KEY: str = Field(default="")
    GROQ_MODEL: str = Field(default="openai/gpt-oss-120b", min_length=1)
    SUPABASE_URL: str = Field(default="")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="")
    SUPABASE_STORAGE_BUCKET: str = Field(default="documents", min_length=1)
    API_AUTH_TOKEN: str = Field(default="", min_length=32)

    # ---- Retrieval relevance (Day 5 "not found" handling) ----
    # Cosine similarity threshold from all-MiniLM-L6-v2 (384-dim).  Related
    # text pairs typically score 0.30-0.60; unrelated pairs fall below ~0.25.
    # Chunks scoring under this are treated as NOT relevant and are dropped
    # before the LLM is called; if nothing survives, the API returns the
    # "Not found in the provided documents." response.
    RETRIEVAL_MIN_SCORE: float = Field(default=0.30, ge=0.0, le=1.0)
    # How many top-scoring chunks to retrieve per question.
    RETRIEVAL_TOP_K: int = Field(default=5, ge=1)

    # ---- Question-answering mode ----
    # "auto"   (default) - use Supabase RAG when DATABASE_URL is configured;
    #                      without a database use the mock/demo service.
    # "rag"                  - force the real RAG pipeline (fails loudly if
    #                           credentials are missing).
    # "mock"                 - force the cited mock service (tests / demos).
    QA_MODE: str = Field(default="auto")

    @property
    def max_file_size_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, value: object) -> object:
        """Accept either a JSON array or comma-separated origins in .env."""
        if isinstance(value, str):
            return json.loads(value) if value.lstrip().startswith("[") else value.split(",")
        return value

    @field_validator("CORS_ORIGINS")
    @classmethod
    def validate_origins(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        origins = []
        for value in values:
            url = HttpUrl(value)
            if url.username or url.password or url.path != "/" or url.query or url.fragment:
                raise ValueError("A CORS origin must contain only the scheme, host and optional port.")
            origins.append(str(url).removesuffix("/"))
        return tuple(origins)

    @classmethod
    def from_env(cls, env_file: Path = Path(__file__).resolve().parents[1] / ".env") -> "Settings":
        file_values = dotenv_values(env_file)
        values = {}
        for name in cls.model_fields:
            value = os.environ.get(name, file_values.get(name))
            if value is not None and value.strip():
                values[name] = value
        return cls.model_validate(values)
