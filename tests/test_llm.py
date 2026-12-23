"""
Tests for llm/service.py — LLM answer generation service.

Test layers
-----------
1. TestAnswerResult / TestSourceReference
       Dataclass construction, to_dict(), field defaults.

2. TestBuildContext
       Prompt-building logic (no Groq API call, no network).

3. TestAnswerServiceUnit
       Core answer() logic with the Groq client fully mocked.
       Covers: empty question, empty chunks, normal path, field population,
       error propagation, client caching, model configuration.

4. TestConfigIntegration
       Verifies that GROQ_API_KEY / GROQ_MODEL are picked up from
       database.config.settings as expected.

No test ever calls the real Groq API or reads live credentials.
Run::

    python -m pytest tests/test_llm.py -v -s
"""

from __future__ import annotations

import os
import unittest
import uuid
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from llm.service import (
    AnswerResult,
    AnswerService,
    MAX_CONTEXT_CHUNKS,
    SYSTEM_PROMPT,
    SourceReference,
    USER_PROMPT_TEMPLATE,
)
from retrieval.service import RetrievalResult
from database.config import settings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    filename: str = "doc.pdf",
    chunk_text: str = "Some relevant text.",
    page_number: int | None = 1,
    chunk_index: int = 0,
    score: float = 0.90,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        chunk_text=chunk_text,
        chunk_index=chunk_index,
        page_number=page_number,
        score=score,
    )


def _make_groq_response(content: str = "This is the answer.") -> MagicMock:
    """Return a MagicMock that mimics a Groq ChatCompletion response."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    return response


def _patched_service(answer_content: str = "Mocked answer.") -> AnswerService:
    """Return an AnswerService whose Groq client is pre-mocked."""
    svc = AnswerService(model="openai/gpt-oss-120b")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_groq_response(answer_content)
    svc._client = mock_client
    return svc


# ---------------------------------------------------------------------------
# 1. SourceReference
# ---------------------------------------------------------------------------

class TestSourceReference(unittest.TestCase):

    def test_construction(self):
        s = SourceReference(
            filename="report.pdf",
            page_number=3,
            chunk_index=1,
            score=0.88,
            snippet="Short snippet.",
        )
        self.assertEqual(s.filename, "report.pdf")
        self.assertEqual(s.page_number, 3)
        self.assertAlmostEqual(s.score, 0.88)

    def test_frozen(self):
        s = SourceReference("f.pdf", 1, 0, 0.5, "text")
        with self.assertRaises((AttributeError, TypeError)):
            s.score = 0.0  # type: ignore[misc]

    def test_to_dict_keys(self):
        s = SourceReference("f.pdf", 2, 1, 0.75, "snippet")
        d = s.to_dict()
        self.assertEqual(
            set(d.keys()),
            {"filename", "page_number", "chunk_index", "score", "snippet"},
        )

    def test_page_number_none(self):
        s = SourceReference("f.pdf", None, 0, 0.5, "text")
        self.assertIsNone(s.page_number)
        self.assertIsNone(s.to_dict()["page_number"])

    def test_snippet_stored(self):
        s = SourceReference("f.pdf", 1, 0, 0.9, "hello world")
        self.assertEqual(s.snippet, "hello world")


# ---------------------------------------------------------------------------
# 2. AnswerResult
# ---------------------------------------------------------------------------

class TestAnswerResult(unittest.TestCase):

    def _make(self, **kwargs) -> AnswerResult:
        defaults = dict(
            answer_text="Some answer.",
            sources=[],
            question="What is ML?",
            model="openai/gpt-oss-120b",
            no_context=False,
        )
        defaults.update(kwargs)
        return AnswerResult(**defaults)

    def test_construction(self):
        r = self._make()
        self.assertEqual(r.answer_text, "Some answer.")
        self.assertFalse(r.no_context)

    def test_frozen(self):
        r = self._make()
        with self.assertRaises((AttributeError, TypeError)):
            r.answer_text = "changed"  # type: ignore[misc]

    def test_to_dict_keys(self):
        r = self._make()
        d = r.to_dict()
        self.assertEqual(
            set(d.keys()),
            {"answer_text", "sources", "citations", "question", "model", "no_context"},
        )

    def test_to_dict_sources_serialised(self):
        src = SourceReference("a.pdf", 1, 0, 0.9, "text")
        r = self._make(sources=[src])
        d = r.to_dict()
        self.assertIsInstance(d["sources"], list)
        self.assertEqual(d["sources"][0]["filename"], "a.pdf")

    def test_sources_default_empty(self):
        r = AnswerResult(answer_text="x")
        self.assertEqual(r.sources, [])

    def test_no_context_default_false(self):
        r = AnswerResult(answer_text="x")
        self.assertFalse(r.no_context)


# ---------------------------------------------------------------------------
# 3. Context and prompt building (no API calls)
# ---------------------------------------------------------------------------

class TestBuildContext(unittest.TestCase):

    def setUp(self):
        self.svc = AnswerService.__new__(AnswerService)

    def test_single_chunk(self):
        chunk = _make_result(filename="paper.pdf", page_number=5,
                             chunk_text="Neural networks.")
        ctx = AnswerService._build_context([chunk])
        self.assertIn("paper.pdf", ctx)
        self.assertIn("page 5", ctx)
        self.assertIn("Neural networks.", ctx)
        self.assertIn("[1]", ctx)

    def test_multiple_chunks_numbered(self):
        chunks = [_make_result(filename=f"doc{i}.pdf") for i in range(3)]
        ctx = AnswerService._build_context(chunks)
        self.assertIn("[1]", ctx)
        self.assertIn("[2]", ctx)
        self.assertIn("[3]", ctx)

    def test_page_none_shows_unknown(self):
        chunk = _make_result(page_number=None)
        ctx = AnswerService._build_context([chunk])
        self.assertIn("page unknown", ctx)

    def test_empty_list_returns_empty_string(self):
        self.assertEqual(AnswerService._build_context([]), "")

    def test_build_sources_length(self):
        chunks = [_make_result() for _ in range(3)]
        sources = AnswerService._build_sources(chunks)
        self.assertEqual(len(sources), 3)

    def test_build_sources_snippet_truncated(self):
        long_text = "x" * 500
        chunk = _make_result(chunk_text=long_text)
        sources = AnswerService._build_sources([chunk])
        self.assertLessEqual(len(sources[0].snippet), 200)

    def test_build_sources_fields(self):
        chunk = _make_result(filename="src.pdf", page_number=7, score=0.85)
        sources = AnswerService._build_sources([chunk])
        self.assertEqual(sources[0].filename, "src.pdf")
        self.assertEqual(sources[0].page_number, 7)
        self.assertAlmostEqual(sources[0].score, 0.85)

    def test_build_prompt_returns_tuple(self):
        svc = AnswerService.__new__(AnswerService)
        svc.model = "openai/gpt-oss-120b"
        svc.max_context_chunks = MAX_CONTEXT_CHUNKS
        chunks = [_make_result()]
        system, user = svc.build_prompt("What is ML?", chunks)
        self.assertIsInstance(system, str)
        self.assertIsInstance(user, str)

    def test_build_prompt_contains_question(self):
        svc = AnswerService.__new__(AnswerService)
        svc.model = "openai/gpt-oss-120b"
        svc.max_context_chunks = MAX_CONTEXT_CHUNKS
        _, user = svc.build_prompt("What is ML?", [_make_result()])
        self.assertIn("What is ML?", user)

    def test_build_prompt_empty_chunks_shows_no_context_message(self):
        svc = AnswerService.__new__(AnswerService)
        svc.model = "openai/gpt-oss-120b"
        svc.max_context_chunks = MAX_CONTEXT_CHUNKS
        _, user = svc.build_prompt("question", [])
        self.assertIn("No relevant document excerpts", user)

    def test_system_prompt_instructs_context_only(self):
        self.assertIn("ONLY", SYSTEM_PROMPT)
        self.assertIn("CONTEXT", SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# 4. AnswerService — unit tests (mocked Groq client)
# ---------------------------------------------------------------------------

class TestAnswerServiceUnit(unittest.TestCase):

    # --- empty / invalid input ---

    def test_empty_question_returns_empty_answer(self):
        svc = _patched_service()
        result = svc.answer("", [])
        self.assertEqual(result.answer_text, "")
        # Groq client must NOT be called
        svc._client.chat.completions.create.assert_not_called()

    def test_whitespace_question_returns_empty(self):
        svc = _patched_service()
        result = svc.answer("   ", [_make_result()])
        self.assertEqual(result.answer_text, "")

    def test_none_question_returns_empty(self):
        svc = _patched_service()
        result = svc.answer(None, [])  # type: ignore[arg-type]
        self.assertEqual(result.answer_text, "")

    # --- empty chunks ---

    def test_empty_chunks_still_calls_api(self):
        svc = _patched_service()
        result = svc.answer("What is ML?", [])
        svc._client.chat.completions.create.assert_called_once()
        self.assertTrue(result.no_context)
        self.assertEqual(result.sources, [])

    def test_empty_chunks_no_context_flag(self):
        svc = _patched_service()
        result = svc.answer("question", [])
        self.assertTrue(result.no_context)

    def test_empty_chunks_no_context_in_prompt(self):
        """The user message must tell the LLM there is no context."""
        svc = _patched_service()
        svc.answer("question", [])
        call_args = svc._client.chat.completions.create.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages") or call_args[0][0]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        self.assertIn("No relevant document excerpts", user_msg)

    # --- normal path ---

    def test_answer_text_returned(self):
        svc = _patched_service("Gradient descent minimises the loss.")
        result = svc.answer("What is gradient descent?", [_make_result()])
        self.assertEqual(result.answer_text, "Gradient descent minimises the loss.")

    def test_answer_text_stripped(self):
        svc = _patched_service("  answer with spaces  ")
        result = svc.answer("q", [_make_result()])
        self.assertEqual(result.answer_text, "answer with spaces")

    def test_sources_populated(self):
        chunks = [_make_result("a.pdf", page_number=1), _make_result("b.pdf", page_number=2)]
        svc = _patched_service()
        result = svc.answer("question", chunks)
        self.assertEqual(len(result.sources), 2)
        filenames = {s.filename for s in result.sources}
        self.assertIn("a.pdf", filenames)
        self.assertIn("b.pdf", filenames)

    def test_sources_not_fabricated_by_llm(self):
        """Sources come from retrieval results, not from the LLM response."""
        svc = _patched_service("I don't know, see page 99 of magic.pdf")
        chunks = [_make_result("real.pdf", page_number=3)]
        result = svc.answer("question", chunks)
        source_files = [s.filename for s in result.sources]
        self.assertIn("real.pdf", source_files)
        self.assertNotIn("magic.pdf", source_files)

    def test_no_context_flag_false_when_chunks_present(self):
        svc = _patched_service()
        result = svc.answer("question", [_make_result()])
        self.assertFalse(result.no_context)

    def test_question_stored_in_result(self):
        svc = _patched_service()
        result = svc.answer("  What is ML?  ", [_make_result()])
        self.assertEqual(result.question, "What is ML?")

    def test_model_stored_in_result(self):
        svc = _patched_service()
        result = svc.answer("q", [_make_result()])
        self.assertEqual(result.model, "openai/gpt-oss-120b")

    # --- context cap ---

    def test_max_context_chunks_respected(self):
        """Only MAX_CONTEXT_CHUNKS chunks must appear in the prompt."""
        svc = AnswerService(model="openai/gpt-oss-120b", max_context_chunks=2)
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_groq_response()
        svc._client = mock_client

        # Send 10 chunks — only 2 should reach the prompt.
        chunks = [_make_result(f"doc{i}.pdf", chunk_text=f"text {i}") for i in range(10)]
        result = svc.answer("question", chunks)

        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs.get("messages") or call_args[0][0]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")

        self.assertIn("[1]", user_msg)
        self.assertIn("[2]", user_msg)
        self.assertNotIn("[3]", user_msg)
        # Sources also capped
        self.assertEqual(len(result.sources), 2)

    # --- API call parameters ---

    def test_api_called_with_correct_model(self):
        svc = AnswerService(model="llama-3.3-70b-versatile")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_groq_response()
        svc._client = mock_client
        svc.answer("q", [_make_result()])
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "llama-3.3-70b-versatile")

    def test_api_called_with_system_and_user_messages(self):
        svc = _patched_service()
        svc.answer("q", [_make_result()])
        call_kwargs = svc._client.chat.completions.create.call_args.kwargs
        roles = [m["role"] for m in call_kwargs["messages"]]
        self.assertIn("system", roles)
        self.assertIn("user", roles)

    def test_system_message_content(self):
        svc = _patched_service()
        svc.answer("q", [_make_result()])
        call_kwargs = svc._client.chat.completions.create.call_args.kwargs
        sys_msg = next(m["content"] for m in call_kwargs["messages"] if m["role"] == "system")
        self.assertEqual(sys_msg, SYSTEM_PROMPT)

    def test_required_citation_prompt_uses_numbered_inline_source_format(self):
        svc = AnswerService(
            model="openai/gpt-oss-120b",
            api_key="offline-test-key",
            require_citations=True,
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_groq_response("Answer [1].")
        svc._client = mock_client

        svc.answer("question", [_make_result()])

        system_msg = mock_client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("exact inline source marker in the format [1], [2], etc.", system_msg)
        self.assertIn("numbered excerpt in CONTEXT", system_msg)

    def test_citation_retry_adds_stronger_inline_citation_instruction(self):
        svc = _patched_service("Answer [1].")

        svc.answer("question", [_make_result()], citation_retry=True)

        messages = svc._client.chat.completions.create.call_args.kwargs["messages"]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        self.assertIn("previous response did not satisfy the citation requirements", user_msg)
        self.assertIn("exact inline citation such as [1] or [2]", user_msg)
        self.assertIn("only the numbered sources that appear in CONTEXT", user_msg)

    def test_user_message_contains_question(self):
        svc = _patched_service()
        svc.answer("What is backpropagation?", [_make_result()])
        call_kwargs = svc._client.chat.completions.create.call_args.kwargs
        user_msg = next(m["content"] for m in call_kwargs["messages"] if m["role"] == "user")
        self.assertIn("What is backpropagation?", user_msg)

    def test_user_message_contains_chunk_text(self):
        svc = _patched_service()
        chunk = _make_result(chunk_text="Unique phrase about gradient descent.")
        svc.answer("q", [chunk])
        call_kwargs = svc._client.chat.completions.create.call_args.kwargs
        user_msg = next(m["content"] for m in call_kwargs["messages"] if m["role"] == "user")
        self.assertIn("Unique phrase about gradient descent.", user_msg)

    def test_user_message_contains_filename(self):
        svc = _patched_service()
        chunk = _make_result(filename="unique_report.pdf")
        svc.answer("q", [chunk])
        call_kwargs = svc._client.chat.completions.create.call_args.kwargs
        user_msg = next(m["content"] for m in call_kwargs["messages"] if m["role"] == "user")
        self.assertIn("unique_report.pdf", user_msg)

    # --- client caching ---

    def test_client_created_once(self):
        """_get_client must not re-instantiate the Groq client on each call."""
        svc = _patched_service()
        original_client = svc._client
        svc.answer("q1", [_make_result()])
        svc.answer("q2", [_make_result()])
        # Same mock object — not replaced
        self.assertIs(svc._client, original_client)

    # --- missing API key ---

    def test_missing_api_key_raises(self):
        """AnswerService must raise ValueError when GROQ_API_KEY is absent."""
        svc = AnswerService(model="openai/gpt-oss-120b")
        # Ensure _client is None so _get_client is called
        svc._client = None

        original = settings.groq_api_key
        settings.groq_api_key = ""
        try:
            with self.assertRaises(ValueError, msg="GROQ_API_KEY not set"):
                svc.answer("q", [_make_result()])
        finally:
            settings.groq_api_key = original

    # --- to_dict round-trip ---

    def test_to_dict_json_serialisable(self):
        import json
        svc = _patched_service()
        result = svc.answer("What is ML?", [_make_result()])
        json.dumps(result.to_dict())  # must not raise


# ---------------------------------------------------------------------------
# 5. Config integration
# ---------------------------------------------------------------------------

class TestConfigIntegration(unittest.TestCase):

    def test_groq_api_key_read_from_settings(self):
        """settings.groq_api_key must reflect GROQ_API_KEY env var."""
        from database.config import Settings
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-123"}):
            s = Settings()
            self.assertEqual(s.groq_api_key, "test-key-123")

    def test_groq_model_default(self):
        from database.config import Settings
        env = {k: v for k, v in os.environ.items() if k != "GROQ_MODEL"}
        with patch.dict(os.environ, env, clear=True):
            s = Settings()
            self.assertEqual(s.groq_model, "openai/gpt-oss-120b")

    def test_groq_model_override(self):
        from database.config import Settings
        with patch.dict(os.environ, {"GROQ_MODEL": "llama-3.3-70b-versatile"}):
            s = Settings()
            self.assertEqual(s.groq_model, "llama-3.3-70b-versatile")

    def test_validate_groq_key_raises_when_empty(self):
        from database.config import Settings
        s = Settings()
        s.groq_api_key = ""
        with self.assertRaises(ValueError):
            s.validate_groq_api_key()

    def test_validate_groq_key_passes_when_set(self):
        from database.config import Settings
        s = Settings()
        s.groq_api_key = "sk-test-key"
        s.validate_groq_api_key()   # must not raise

    def test_answer_service_uses_settings_model(self):
        """AnswerService must inherit model from settings when not overridden."""
        original = settings.groq_model
        settings.groq_model = "gemma2-9b-it"
        try:
            svc = AnswerService()
            self.assertEqual(svc.model, "gemma2-9b-it")
        finally:
            settings.groq_model = original
