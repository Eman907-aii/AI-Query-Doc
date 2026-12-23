"""HTTP contract and repository integration tests. Run with unittest discover."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.schemas import AskResponse
from api.services.qa import MockQAService
from api.services.pipeline import IngestResult
from api.services.storage import InMemoryDocumentStore

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

# A structurally valid single-page PDF that PyMuPDF can open and extract text
# from.  The minimal stub used before this ("%%PDF-1.4\n1 0 obj\n<<>>\n...")
# has zero pages and no xref table — PyMuPDF 2.x raises ExtractionError on
# it, causing the pipeline to return status="failed" and the router to 400.
VALID_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n"
    b"   /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    b"4 0 obj\n<< /Length 44 >>\nstream\n"
    b"BT /F1 12 Tf 100 700 Td (Hello PDF) Tj ET\n"
    b"endstream\nendobj\n"
    b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    b"xref\n0 6\n0000000000 65535 f \n"
    b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
    b"0000000266 00000 n \n0000000360 00000 n \n"
    b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n452\n%%EOF"
)

# Sentinel returned by the patched ingest_document in contract tests.
# "skipped" means DATABASE_URL is absent → router produces status="stored_mock"
# → message="Document stored." — the value every contract assertion expects.
_INGEST_SKIPPED = IngestResult(doc_id=uuid4(), status="skipped", n_chunks=0)


class APIContractTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryDocumentStore()
        # qa_service is injected explicitly so this contract test always sees
        # the deterministic mock, regardless of ambient DATABASE_URL /
        # GROQ_API_KEY credentials (QA_MODE=auto would otherwise switch to
        # the real RAG pipeline when both are configured).
        self.app = create_app(
            settings=Settings(),
            document_store=self.store,
            qa_service=MockQAService(),
        )
        # ingest_document is patched to return "skipped" so these contract
        # tests are independent of live Supabase connectivity.  DATABASE_URL
        # is present in .env for production use; without this patch the
        # pipeline would attempt a real DB connection and change the response
        # message from "Document stored." to the indexing-failed variant.
        # The pipeline has its own isolated tests in test_pipeline.py.
        self._ingest_patch = patch(
            "api.routers.documents.ingest_document",
            return_value=_INGEST_SKIPPED,
        )
        self._ingest_patch.start()
        self.client = self.enterContext(TestClient(self.app))

    def tearDown(self):
        self._ingest_patch.stop()

    def upload(self, filename, content, mime="application/octet-stream"):
        return self.client.post("/upload", files={"file": (filename, content, mime)})

    def documents(self):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def assert_api_error(self, response, status, detail_fragment=None):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(set(response.json()), {"detail"})
        detail = response.json()["detail"]
        self.assertIsInstance(detail, str)
        self.assertTrue(detail.strip())
        if detail_fragment:
            self.assertIn(detail_fragment, detail)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "ok", "app": "AI QueryDocs", "environment": "development",
        })

    def test_ask_preserves_mock_answer_and_citations(self):
        payloads = [{"question": "What is RAG?"}, {"question": "What is RAG?", "context": "old client"}]
        for payload in payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/ask", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {
                    "answer": "Test answer [1]",
                    "sources": [{"doc": "file.pdf", "page": 3, "snippet": "..."}],
                })

    def test_ask_rejects_empty_whitespace_and_non_string_questions(self):
        for value in ("", " \t\n", None, 42):
            with self.subTest(value=value):
                response = self.client.post("/ask", json={"question": value})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"][0]["loc"], ["body", "question"])

    def test_ask_calls_injected_service_with_trimmed_question(self):
        class EchoQAService:
            def answer(self, question):
                return AskResponse(answer=question, sources=[])

        with TestClient(create_app(settings=Settings(), qa_service=EchoQAService())) as client:
            response = client.post("/ask", json={"question": "  Which page?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "Which page?", "sources": []})

    def test_upload_returns_full_record_and_retains_original_bytes(self):
        cases = [
            ("Résumé.TxT", "Résumé\n".encode("utf-8-sig"), "TXT"),
            ("guide.PDF", VALID_PDF, "PDF"),
        ]
        for name, content, file_type in cases:
            with self.subTest(name=name):
                response = self.upload(name, content)
                self.assertEqual(response.status_code, 201, response.text)
                body = response.json()
                self.assertEqual(set(body), {"document", "message"})
                self.assertEqual(body["message"], "Document stored.")
                document = body["document"]
                self.assertEqual(set(document), {
                    "doc_id", "filename", "file_type", "size_bytes", "uploaded_at", "status",
                })
                doc_id = UUID(document["doc_id"])
                self.assertEqual(str(doc_id), document["doc_id"])
                uploaded_at = datetime.fromisoformat(document["uploaded_at"])
                self.assertEqual(uploaded_at.utcoffset(), timedelta(0))
                self.assertEqual(document["filename"], name)
                self.assertEqual(document["file_type"], file_type)
                self.assertEqual(document["size_bytes"], len(content))
                self.assertEqual(document["status"], "stored_mock")
                self.assertEqual(self.store.get(doc_id).raw_bytes, content)

    def test_rejects_invalid_uploads_without_storing_them(self):
        cases = [
            ("report.docx", b"report", "extension"),
            ("program.exe", b"MZ", "extension"),
            ("fake.pdf", b"prefix %PDF-1.4", "%PDF-"),
            ("invalid.txt", b"\xff\xfe", "UTF-8"),
            ("binary.txt", b"abc\x00def", "control"),
            ("utf16.txt", "notes".encode("utf-16"), "UTF-8"),
            ("blank.txt", " \r\n\t\u2003".encode(), "non-whitespace"),
            ("bom.txt", b"\xef\xbb\xbf", "non-whitespace"),
            ("empty.txt", b"", "empty"),
            ("empty.pdf", b"", "empty"),
            ("../", b"x", "filename"),
        ]
        for name, content, fragment in cases:
            with self.subTest(name=name):
                self.assert_api_error(self.upload(name, content), 400, fragment)
        self.assertEqual(self.documents(), {"documents": [], "total": 0})

    def test_explicit_empty_filename_and_missing_file(self):
        # Keep filename="" on the wire. HTTP clients can omit it when building forms.
        body = (b'--boundary\r\nContent-Disposition: form-data; name="file"; filename=""'
                b"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--boundary--\r\n")
        response = self.client.post("/upload", content=body, headers={
            "Content-Type": "multipart/form-data; boundary=boundary",
        })
        self.assert_api_error(response, 400, "filename")
        self.assertEqual(self.client.post("/upload").status_code, 422)

    def test_size_limit_is_inclusive_and_both_413_paths_return_json(self):
        limit = 10 * 1024 * 1024
        response = self.upload("at-limit.txt", b"a" * limit)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["document"]["size_bytes"], limit)
        for size in (limit + 1, limit + 1024 * 1024):
            with self.subTest(size=size):
                self.assert_api_error(self.upload("over.txt", b"a" * size), 413, "limit")
        self.assertEqual(self.documents()["total"], 1)

    def test_sanitizes_posix_and_windows_paths(self):
        for path, name in [("../../evil.txt", "evil.txt"), (r"C:\folder\guide.pdf", "guide.pdf")]:
            with self.subTest(path=path):
                response = self.upload(path, VALID_PDF)
                self.assertEqual(response.status_code, 201, response.text)
                self.assertEqual(response.json()["document"]["filename"], name)

    def test_single_file_contract_rejects_multiple_files_without_partial_storage(self):
        response = self.client.post("/upload", files=[
            ("file", ("one.txt", b"first")), ("file", ("two.txt", b"second")),
        ])
        self.assert_api_error(response, 400)
        self.assertEqual(self.documents(), {"documents": [], "total": 0})

    def test_duplicate_checks_use_the_sanitized_casefolded_name(self):
        first = self.upload("Notes.TXT", b"first")
        self.assertEqual(first.status_code, 201)
        self.assert_api_error(self.upload("../notes.txt", b"second"), 409, "already exists")
        self.assertEqual(self.documents(), {"documents": [first.json()["document"]], "total": 1})
        self.assertTrue(self.store.exists_by_filename("NOTES.txt"))

    def test_concurrent_uploads_claim_a_filename_once(self):
        start = Barrier(2)

        def submit(name):
            start.wait(timeout=10)
            return self.upload(name, b"notes").status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, ["report.txt", "REPORT.TXT"]))
        self.assertCountEqual(results, [201, 409])
        self.assertEqual(self.documents()["total"], 1)

    def test_documents_are_listed_newest_first_with_matching_total(self):
        self.assertEqual(self.documents(), {"documents": [], "total": 0})
        older = self.upload("z.txt", b"one").json()["document"]
        newer = self.upload("a.txt", b"two").json()["document"]
        self.assertEqual(self.documents(), {"documents": [newer, older], "total": 2})

    def test_delete_removes_content_and_releases_filename(self):
        record = self.upload("notes.txt", b"first").json()["document"]
        doc_id = record["doc_id"]
        response = self.client.delete(f"/documents/{doc_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "doc_id": doc_id, "deleted": True, "message": "Document deleted.",
        })
        self.assertIsNone(self.store.get(UUID(doc_id)))
        self.assertEqual(self.documents(), {"documents": [], "total": 0})
        self.assert_api_error(self.client.delete(f"/documents/{doc_id}"), 404)
        uploaded = self.upload("notes.txt", b"replacement")
        self.assertEqual(uploaded.status_code, 201)
        self.assertNotEqual(uploaded.json()["document"]["doc_id"], doc_id)

    def test_unknown_document_returns_404(self):
        for doc_id in (str(uuid4()), "unknown-id"):
            with self.subTest(doc_id=doc_id):
                self.assert_api_error(self.client.delete(f"/documents/{doc_id}"), 404)

    def test_app_instances_are_isolated_and_repository_clear_releases_names(self):
        self.assertEqual(self.upload("test.txt", b"text").status_code, 201)
        with TestClient(create_app(settings=Settings())) as other:
            self.assertEqual(other.get("/documents").json(), {"documents": [], "total": 0})
        self.store.clear()
        self.assertFalse(self.store.exists_by_filename("test.txt"))
        self.assertEqual(self.documents(), {"documents": [], "total": 0})

    def test_cors_preflight_and_actual_response_headers(self):
        for origin in ("http://localhost:8501", "http://127.0.0.1:8501"):
            with self.subTest(origin=origin):
                response = self.client.options("/upload", headers={
                    "Origin": origin, "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization, Content-Type",
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["access-control-allow-origin"], origin)
                self.assertIn("POST", response.headers["access-control-allow-methods"])
                self.assertIn(
                    "authorization",
                    response.headers["access-control-allow-headers"].lower(),
                )
                actual = self.client.get("/documents", headers={"Origin": origin})
                self.assertEqual(actual.headers["access-control-allow-origin"], origin)
        denied = self.client.options("/upload", headers={
            "Origin": "https://other.example", "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(denied.status_code, 400)
        self.assertNotIn("access-control-allow-origin", denied.headers)

    def test_openapi_declares_multipart_models_and_error_responses(self):
        spec = self.client.get("/openapi.json").json()
        self.assertEqual(spec["info"]["version"], "0.2.0")
        upload = spec["paths"]["/upload"]["post"]
        self.assertIn("multipart/form-data", upload["requestBody"]["content"])
        self.assertIn("OCR", upload["description"])
        delete = spec["paths"]["/documents/{doc_id}"]["delete"]
        listing = spec["paths"]["/documents"]["get"]
        for operation, expected in [
            (upload, {"201": "UploadResponse", "400": "ErrorResponse",
                      "409": "ErrorResponse", "413": "ErrorResponse"}),
            (listing, {"200": "DocumentListResponse"}),
            (delete, {"200": "DeleteDocumentResponse", "404": "ErrorResponse"}),
        ]:
            for status, model in expected.items():
                schema = operation["responses"][status]["content"]["application/json"]["schema"]
                self.assertEqual(schema["$ref"], f"#/components/schemas/{model}")
        record = spec["components"]["schemas"]["DocumentRecord"]
        self.assertEqual(record["properties"]["doc_id"]["format"], "uuid")
        self.assertEqual(record["properties"]["uploaded_at"]["format"], "date-time")
        self.assertEqual(set(record["required"]), set(record["examples"][0]))


class SettingsTests(unittest.TestCase):
    def test_dotenv_types_origin_formats_and_environment_precedence(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            config_file = Path(directory) / "settings.env"
            config_file.write_text(
                'CORS_ORIGINS=["https://docs.example"]\nAPI_PORT=9001\nMAX_FILE_SIZE_MB=2\n',
                encoding="utf-8",
            )
            settings = Settings.from_env(config_file)
            self.assertEqual(settings.API_PORT, 9001)
            self.assertEqual(settings.CORS_ORIGINS, ("https://docs.example",))
            self.assertEqual(settings.max_file_size_bytes, 2 * 1024 * 1024)
            os.environ["CORS_ORIGINS"] = "http://localhost:8501, https://team.example"
            self.assertEqual(Settings.from_env(config_file).CORS_ORIGINS, (
                "http://localhost:8501", "https://team.example",
            ))


class UploadLimitTests(unittest.TestCase):
    """
    Focused tests for the upload body-size and multipart-field limits.

    These tests verify that all three enforcement layers work correctly
    with the installed FastAPI 0.165.0 / Starlette 1.10.0 stack:

    Layer 1 — max_body_size on include_router (api/main.py):
        Starlette's RequestBodyLimitMiddleware counts bytes from the live
        request stream and aborts with 413 mid-stream as soon as the limit
        is crossed — the body is never fully buffered.  Proven via direct
        ASGI calls that count exactly how many bytes the app consumed.

    Layer 2 — form_limits on the route (api/routers/documents.py):
        ``form_limits={"max_files": 1, "max_fields": 0}`` passes limits into
        Starlette's MultiPartParser, whose ``on_headers_finished`` callback
        raises ``MultiPartException`` as soon as a second file or any text
        field header is seen — before part data is written.

    Layer 3 — validate_upload (api/services/validation.py):
        Reads at most ``max_file_size_bytes + 1`` bytes and raises HTTP 413
        if that threshold is exceeded (byte-exact final check).
    """

    def setUp(self):
        self.store = InMemoryDocumentStore()
        self.app = create_app(settings=Settings(), document_store=self.store)
        self.client = self.enterContext(TestClient(self.app, raise_server_exceptions=False))
        self.limit = 10 * 1024 * 1024  # 10 MB
        # Patch ingest_document so upload tests are independent of live DB.
        self._ingest_patch = patch(
            "api.routers.documents.ingest_document",
            return_value=_INGEST_SKIPPED,
        )
        self._ingest_patch.start()

    def tearDown(self):
        self._ingest_patch.stop()

    def _upload(self, filename, content):
        return self.client.post("/upload", files={"file": (filename, content, "text/plain")})

    def _assert_error(self, response, status, fragment=None):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.headers.get("content-type"), "application/json")
        body = response.json()
        self.assertIn("detail", body)
        if fragment:
            self.assertIn(fragment, body["detail"])

    # ------------------------------------------------------------------
    # Layer 1: body-size limit (FastAPI max_body_size / Starlette
    # RequestBodyLimitMiddleware) — exercised through direct ASGI calls
    # so the receive channel is under our control.
    # ------------------------------------------------------------------

    @staticmethod
    def _multipart_body(payload: bytes, filename: str = "over.txt",
                        boundary: str = "testboundary") -> bytes:
        """Build a valid single-file multipart body."""
        b = boundary.encode()
        return (
            b"--" + b + b"\r\n"
            b'Content-Disposition: form-data; name="file"; filename="'
            + filename.encode() + b'"\r\n'
            b"Content-Type: text/plain\r\n\r\n"
            + payload
            + b"\r\n--" + b + b"--\r\n"
        )

    def _asgi_post_upload(self, body: bytes, *, content_length: bool = True,
                          chunk_size: int = 64 * 1024) -> tuple[int, bytes, int]:
        """
        Invoke the app's ASGI interface directly, bypassing TestClient.

        Returns ``(status, response_body, bytes_served)`` where
        ``bytes_served`` is the total body payload the application actually
        pulled from the receive channel before responding.  If the server
        rejects mid-stream, this is strictly less than ``len(body)``.

        Args:
            body:            Raw request body bytes.
            content_length:  When True, include a Content-Length header;
                             when False, send none (chunked-style stream).
            chunk_size:      Size of each http.request message body.
        """
        headers = [
            (b"content-type",
             f"multipart/form-data; boundary=testboundary".encode()),
        ]
        if content_length:
            headers.append((b"content-length", str(len(body)).encode()))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/upload",
            "raw_path": b"/upload",
            "query_string": b"",
            "root_path": "",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "headers": headers,
        }

        chunks = [body[i:i + chunk_size] for i in range(0, len(body), chunk_size)]
        state = {"index": 0, "served": 0}

        async def receive():
            if state["index"] >= len(chunks):
                return {"type": "http.disconnect"}
            chunk = chunks[state["index"]]
            state["index"] += 1
            state["served"] += len(chunk)
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": state["index"] < len(chunks),
            }

        messages = []

        async def send(message):
            messages.append(message)

        import asyncio
        asyncio.run(self.app(scope, receive, send))

        status = messages[0]["status"]
        response_body = b"".join(m.get("body", b"") for m in messages[1:])
        return status, response_body, state["served"]

    def test_oversized_body_rejected_413_before_fully_read(self):
        """
        An 11 MB multipart body must be rejected with 413, and the server
        must stop consuming the stream before the entire body has been read
        (bytes_served < len(body)) — proving the limit aborts before the
        whole request is buffered.

        With a declared Content-Length, Starlette's RequestBodyLimitMiddleware
        can reject from the header alone (observed: 0 bytes served).  Without
        one, it aborts mid-stream once the byte counter crosses the limit.
        Both variants are covered: this test declares the header; the
        no-content-length ASGI test below covers the streaming path.
        """
        body = self._multipart_body(b"a" * (self.limit + 1024 * 1024))
        status, response_body, served = self._asgi_post_upload(body)

        self.assertEqual(status, 413, response_body)
        self.assertIn(b"limit", response_body)
        # The core assertion: the app did not read the whole body.
        self.assertLess(
            served, len(body),
            f"Server consumed the full {len(body)} bytes ({served} served) "
            "before rejecting — the size limit did not abort early.",
        )

    def test_upload_without_content_length_header_asgi(self):
        """
        Genuine chunked-style request with NO Content-Length header,
        sent through the raw ASGI interface (TestClient always adds one).

        - A small valid upload must succeed with 201.
        - An oversized upload must still be rejected with 413, proving the
          body-size limit counts actual stream bytes, not the header.
        """
        # Small valid upload — no Content-Length.
        small = self._multipart_body(b"hello world", filename="hello.txt")
        status, response_body, served = self._asgi_post_upload(
            small, content_length=False
        )
        self.assertEqual(status, 201, response_body)
        self.assertEqual(served, len(small))

        # Oversized upload — no Content-Length, must still be rejected.
        big = self._multipart_body(b"a" * (self.limit + 1024 * 1024),
                                   filename="over.txt")
        status, response_body, served = self._asgi_post_upload(
            big, content_length=False
        )
        self.assertEqual(status, 413, response_body)
        # The stream counter engaged on actual bytes: the server pulled at
        # least the limit's worth before aborting, but never the whole body.
        self.assertGreater(served, self.limit,
                           "Server rejected without reading enough stream bytes "
                           "for the counter to have engaged.")
        self.assertLess(served, len(big),
                        "Server consumed the entire body before rejecting.")

    def test_body_at_limit_framing_headroom_is_accepted(self):
        """
        A file body at exactly the 10 MB limit, with multipart framing within
        the 64 KB headroom added to max_body_size, must not be rejected with 413.
        """
        # A valid single-file upload at exactly the size limit must succeed.
        response = self._upload("at-limit.txt", b"a" * self.limit)
        self.assertEqual(response.status_code, 201, response.text)

    # ------------------------------------------------------------------
    # Layer 2: MultiPartParser max_files / max_fields
    # ------------------------------------------------------------------

    def test_two_files_same_field_name_rejected_400(self):
        """
        Two files under the same field name ``file`` must be rejected
        during parsing, before any file is stored.
        """
        response = self.client.post("/upload", files=[
            ("file", ("one.txt", b"first file content", "text/plain")),
            ("file", ("two.txt", b"second file content", "text/plain")),
        ])
        self._assert_error(response, 400)
        self.assertEqual(self.store.list_all(), [])

    def test_two_files_different_field_names_rejected_400(self):
        """
        Two files under different field names are still two files and must
        be rejected during parsing.
        """
        response = self.client.post("/upload", files=[
            ("file",  ("a.txt", b"content a", "text/plain")),
            ("extra", ("b.txt", b"content b", "text/plain")),
        ])
        self._assert_error(response, 400)
        self.assertEqual(self.store.list_all(), [])

    def test_extra_text_field_alongside_file_rejected_400(self):
        """
        A text form field alongside the file must be rejected during parsing.
        """
        response = self.client.post(
            "/upload",
            data={"description": "some text"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self._assert_error(response, 400)
        self.assertEqual(self.store.list_all(), [])

    def test_text_only_field_no_file_rejected_400(self):
        """
        A request with only a text field (no file) is rejected during parsing.
        """
        response = self.client.post("/upload", data={"field": "value"})
        # Either 400 (zero files, so endpoint validation fails) or 422 (FastAPI
        # sees no file parameter).  Either way it must not be 201.
        self.assertIn(response.status_code, (400, 422))
        self.assertEqual(self.store.list_all(), [])

    def test_three_files_rejected_and_nothing_stored(self):
        """Three files must be rejected; the store remains empty."""
        response = self.client.post("/upload", files=[
            ("file", (f"f{i}.txt", f"content {i}".encode(), "text/plain"))
            for i in range(3)
        ])
        self._assert_error(response, 400)
        self.assertEqual(self.store.list_all(), [])

    def test_rejection_does_not_partially_store_first_file(self):
        """
        When a second file triggers rejection the first file must NOT have
        been committed to the store (atomicity guarantee).
        """
        self.client.post("/upload", files=[
            ("file", ("first.txt", b"first", "text/plain")),
            ("file", ("second.txt", b"second", "text/plain")),
        ])
        self.assertFalse(self.store.exists_by_filename("first.txt"))
        self.assertFalse(self.store.exists_by_filename("second.txt"))

    # ------------------------------------------------------------------
    # Layer 3: validate_upload byte-level size check
    # ------------------------------------------------------------------

    def test_file_one_byte_over_limit_rejected_413(self):
        """validate_upload rejects a file that is exactly one byte too large."""
        self._assert_error(
            self._upload("over.txt", b"a" * (self.limit + 1)),
            413, "limit",
        )
        self.assertEqual(self.store.list_all(), [])

    def test_file_at_exactly_limit_accepted(self):
        """A file of exactly 10 MB must be accepted (limit is inclusive)."""
        response = self._upload("at-limit.txt", b"a" * self.limit)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["document"]["size_bytes"], self.limit)

    def test_413_response_is_json_not_plaintext(self):
        """HTTP 413 responses must always have Content-Type: application/json."""
        response = self._upload("over.txt", b"a" * (self.limit + 1))
        self.assertEqual(response.status_code, 413)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertIn("detail", response.json())

    # ------------------------------------------------------------------
    # Valid upload — regression guard
    # ------------------------------------------------------------------

    def test_valid_single_pdf_upload_succeeds(self):
        """A correctly formed single-file PDF upload must still return 201."""
        response = self.client.post(
            "/upload", files={"file": ("report.pdf", VALID_PDF, "application/pdf")}
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["document"]["filename"], "report.pdf")

    def test_valid_single_txt_upload_succeeds(self):
        """A correctly formed single-file TXT upload must still return 201."""
        response = self._upload("notes.txt", b"Hello world.")
        self.assertEqual(response.status_code, 201)
        self.assertEqual(len(self.store.list_all()), 1)
