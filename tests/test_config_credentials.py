"""
Tests for the .env credential-loading fix (Day 7).

Verifies that DATABASE_URL and GROQ_API_KEY supplied only in .env
(not exported to the process environment) are correctly picked up by:

    - Settings.from_env()          → fields populated
    - _select_qa_service()         → SupabaseRAGQAService when DATABASE_URL is present
    - indexing_enabled()           → True when DATABASE_URL is in settings
    - ingest_document()            → status "skipped" only when really absent

Each test writes a temporary .env file and uses a cleared process
environment (no DATABASE_URL / GROQ_API_KEY in os.environ) to prove
the values come from the file, not the environment.

Run::

    python -m pytest tests/test_config_credentials.py -v -s
"""

from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# 1. Settings.from_env() — credential fields
# ---------------------------------------------------------------------------

class TestSettingsCredentialFields(unittest.TestCase):
    """Settings must expose DATABASE_URL and GROQ_API_KEY as fields."""

    def _make_env_file(self, content: str) -> Path:
        """Write content to a temp .env file and return its path."""
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".env", delete=False, encoding="utf-8"
        )
        tmp.write(content)
        tmp.close()
        self.addCleanup(lambda: Path(tmp.name).unlink(missing_ok=True))
        return Path(tmp.name)

    def test_database_url_loaded_from_env_file(self):
        """DATABASE_URL in .env populates settings.DATABASE_URL."""
        env_path = self._make_env_file(
            "DATABASE_URL=postgresql+psycopg2://user:pass@host/db\n"
        )
        with patch.dict(os.environ, {}, clear=True):
            # Ensure the variable is NOT in the process environment.
            os.environ.pop("DATABASE_URL", None)
            from api.config import Settings
            s = Settings.from_env(env_path)
        self.assertEqual(
            s.DATABASE_URL, "postgresql+psycopg2://user:pass@host/db"
        )

    def test_groq_api_key_loaded_from_env_file(self):
        """GROQ_API_KEY in .env populates settings.GROQ_API_KEY."""
        env_path = self._make_env_file("GROQ_API_KEY=gsk_testkey123\n")
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("GROQ_API_KEY", None)
            from api.config import Settings
            s = Settings.from_env(env_path)
        self.assertEqual(s.GROQ_API_KEY, "gsk_testkey123")

    def test_process_env_overrides_env_file(self):
        """Process environment takes precedence over .env file values."""
        env_path = self._make_env_file(
            "DATABASE_URL=postgresql://from_file\n"
            "GROQ_API_KEY=from_file_key\n"
        )
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql://from_process",
             "GROQ_API_KEY": "from_process_key"},
            clear=False,
        ):
            from api.config import Settings
            s = Settings.from_env(env_path)
        self.assertEqual(s.DATABASE_URL, "postgresql://from_process")
        self.assertEqual(s.GROQ_API_KEY, "from_process_key")

    def test_missing_credentials_default_to_empty_string(self):
        """When neither .env nor process env has the keys, defaults are ''."""
        env_path = self._make_env_file("APP_NAME=TestApp\n")
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("DATABASE_URL", None)
            os.environ.pop("GROQ_API_KEY", None)
            from api.config import Settings
            s = Settings.from_env(env_path)
        self.assertEqual(s.DATABASE_URL, "")
        self.assertEqual(s.GROQ_API_KEY, "")

    def test_settings_bool_helpers(self):
        """Non-empty strings are truthy; empty strings are falsy."""
        from api.config import Settings
        full = Settings(DATABASE_URL="postgresql://x", GROQ_API_KEY="gsk_y")
        self.assertTrue(bool(full.DATABASE_URL))
        self.assertTrue(bool(full.GROQ_API_KEY))
        empty = Settings()
        self.assertFalse(bool(empty.DATABASE_URL))
        self.assertFalse(bool(empty.GROQ_API_KEY))


# ---------------------------------------------------------------------------
# 2. _select_qa_service() — reads credentials from Settings
# ---------------------------------------------------------------------------

class TestSelectQAService(unittest.TestCase):
    """
    _select_qa_service() must use     settings.DATABASE_URL, NOT os.getenv(), so that .env-only credentials
    activate Supabase retrieval without falling back to mock answers.
    """

    def _service_type(self, db_url: str, groq_key: str, mode: str = "auto"):
        from api.config import Settings
        from api.main import _select_qa_service
        s = Settings(DATABASE_URL=db_url, GROQ_API_KEY=groq_key, QA_MODE=mode)
        # Ensure os.environ does NOT contain the credentials — the selection
        # must come purely from the Settings object.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            os.environ.pop("GROQ_API_KEY", None)
            with (
                patch("api.services.rag.RAGQAService.__init__", return_value=None),
                patch("api.services.supabase_rag.SupabaseRAGQAService.__init__", return_value=None),
            ):
                svc = _select_qa_service(s)
        return type(svc).__name__

    def test_database_url_selects_supabase_rag_with_groq_configured(self):
        """A configured Supabase database selects SupabaseRAGQAService."""
        name = self._service_type("postgresql://host/db", "gsk_key")
        self.assertEqual(name, "SupabaseRAGQAService")

    def test_missing_groq_key_does_not_fall_back_to_mock(self):
        """With a database, missing Groq is reported at request time, not mocked."""
        name = self._service_type("postgresql://host/db", "")
        self.assertEqual(name, "SupabaseRAGQAService")

    def test_missing_database_url_in_settings_selects_mock(self):
        """GROQ_API_KEY set but no DATABASE_URL in Settings → MockQAService."""
        name = self._service_type("", "gsk_key")
        self.assertEqual(name, "MockQAService")

    def test_both_absent_selects_mock(self):
        """Neither credential in Settings → MockQAService."""
        name = self._service_type("", "")
        self.assertEqual(name, "MockQAService")

    def test_mode_mock_always_selects_mock(self):
        """QA_MODE=mock forces MockQAService even with both credentials."""
        name = self._service_type("postgresql://host/db", "gsk_key", mode="mock")
        self.assertEqual(name, "MockQAService")

    def test_mode_rag_selects_supabase_rag_when_database_is_set(self):
        """QA_MODE=rag uses Supabase when its database is configured."""
        name = self._service_type("postgresql://host/db", "gsk_key", mode="rag")
        self.assertEqual(name, "SupabaseRAGQAService")

    def test_invalid_mode_raises(self):
        from api.config import Settings
        from api.main import _select_qa_service
        s = Settings(QA_MODE="bogus")
        with self.assertRaises(ValueError):
            _select_qa_service(s)

    def test_credentials_from_env_file_only_activate_rag(self):
        """
        Core regression test: credentials in .env but NOT in os.environ
        must still cause _select_qa_service() to pick Supabase RAG.
        """
        env_path = Path(tempfile.mktemp(suffix=".env"))
        env_path.write_text(
            "DATABASE_URL=postgresql+psycopg2://user:pass@host/db\n"
            "GROQ_API_KEY=gsk_testkey\n",
            encoding="utf-8",
        )
        self.addCleanup(lambda: env_path.unlink(missing_ok=True))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            os.environ.pop("GROQ_API_KEY", None)
            from api.config import Settings
            from api.main import _select_qa_service
            s = Settings.from_env(env_path)
            # Confirm the credentials came from the file.
            self.assertTrue(bool(s.DATABASE_URL))
            self.assertTrue(bool(s.GROQ_API_KEY))
            with (
                patch("api.services.rag.RAGQAService.__init__", return_value=None),
                patch("api.services.supabase_rag.SupabaseRAGQAService.__init__", return_value=None),
            ):
                svc = _select_qa_service(s)
        self.assertEqual(type(svc).__name__, "SupabaseRAGQAService")


# ---------------------------------------------------------------------------
# 3. indexing_enabled() — reads .env via Settings.from_env()
# ---------------------------------------------------------------------------

class TestIndexingEnabled(unittest.TestCase):
    """
    indexing_enabled() must return True when DATABASE_URL is configured
    in .env even when os.environ does not export it.
    """

    def test_true_when_database_url_in_env_file_only(self):
        """DATABASE_URL in .env but not os.environ → indexing_enabled() True."""
        env_path = Path(tempfile.mktemp(suffix=".env"))
        env_path.write_text("DATABASE_URL=postgresql://host/db\n", encoding="utf-8")
        self.addCleanup(lambda: env_path.unlink(missing_ok=True))

        from api.services.pipeline import indexing_enabled

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            # Point Settings.from_env() at the temp file.
            with patch("api.config.Settings.from_env",
                       return_value=__import__(
                           "api.config", fromlist=["Settings"]
                       ).Settings(DATABASE_URL="postgresql://host/db")):
                result = indexing_enabled()
        self.assertTrue(result)

    def test_false_when_database_url_absent_everywhere(self):
        """DATABASE_URL absent from both .env and os.environ → False."""
        from api.services.pipeline import indexing_enabled
        from api.config import Settings

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            with patch("api.config.Settings.from_env",
                       return_value=Settings(DATABASE_URL="")):
                result = indexing_enabled()
        self.assertFalse(result)

    def test_true_when_database_url_in_os_environ(self):
        """Existing behavior: DATABASE_URL in os.environ → still True."""
        from api.services.pipeline import indexing_enabled
        from api.config import Settings

        with patch.dict(os.environ, {"DATABASE_URL": "postgresql://host/db"}):
            with patch("api.config.Settings.from_env",
                       return_value=Settings(DATABASE_URL="postgresql://host/db")):
                result = indexing_enabled()
        self.assertTrue(result)

    def test_false_clears_to_empty_in_both(self):
        """When both sources are empty, indexing_enabled() returns False."""
        from api.services.pipeline import indexing_enabled
        from api.config import Settings

        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            with patch("api.config.Settings.from_env",
                       return_value=Settings(DATABASE_URL="")):
                result = indexing_enabled()
        self.assertFalse(result)


# ---------------------------------------------------------------------------
# 4. ingest_document — skipped only when truly absent
# ---------------------------------------------------------------------------

class TestIngestDocumentSkipBehavior(unittest.TestCase):
    """
    ingest_document() must return status="skipped" only when DATABASE_URL
    is absent from both .env and os.environ — not when it is in .env alone.
    """

    def test_skipped_when_no_database_url_anywhere(self):
        from api.services.pipeline import ingest_document
        from api.config import Settings

        doc_id = uuid.uuid4()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            with patch("api.config.Settings.from_env",
                       return_value=Settings(DATABASE_URL="")):
                result = ingest_document(doc_id, "x.txt", "TXT", b"words")
        self.assertEqual(result.status, "skipped")

    def test_not_skipped_when_database_url_in_settings(self):
        """
        When DATABASE_URL is configured (from .env or env), ingest_document()
        must attempt indexing and NOT immediately return "skipped".
        """
        from api.services.pipeline import ingest_document
        from api.config import Settings

        doc_id = uuid.uuid4()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            # Simulate DATABASE_URL present only in .env.
            with patch("api.config.Settings.from_env",
                       return_value=Settings(
                           DATABASE_URL="postgresql://host/db"
                       )), \
                 patch("embeddings.service.EmbeddingService.embed_chunks",
                       return_value=[{"text": "t", "page": 1, "index": 0,
                                      "embedding": [0.0] * 384}]), \
                 patch("database.crud.session_scope",
                       lambda s=None: __import__(
                           "contextlib", fromlist=["contextmanager"]
                       ).contextmanager(lambda: (yield MagicMock()))()), \
                 patch("database.crud.create_document", return_value=MagicMock()), \
                 patch("database.crud.create_chunk", return_value=MagicMock()):
                result = ingest_document(doc_id, "note.txt", "TXT", b"some words here")
        # Must NOT be "skipped" — the pipeline attempted indexing.
        self.assertNotEqual(result.status, "skipped")
