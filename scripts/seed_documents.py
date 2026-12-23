"""Generate and index three fictional policy PDFs into the Supabase RAG store.

Run from the project root with DATABASE_URL configured:
    python -m scripts.seed_documents

The script does not apply or modify database schema.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from dotenv import load_dotenv

from chunking.chunker import chunk_pages
from rag.supabase_store import DocumentInsertResult, SupabaseStore
from rag.supabase_storage import SupabaseObjectStorage

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "samples"


@dataclass(frozen=True)
class PolicyDocument:
    title: str
    filename: str
    sections: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class SeedResult:
    title: str
    status: str
    chunks: int = 0


POLICIES = (
    PolicyDocument(
        title="Employee Leave and Attendance Policy",
        filename="sample_employee_leave_attendance_policy.pdf",
        sections=(
            ("Purpose and scope", (
                "This fictional sample explains general leave and attendance practices. "
                "It is dummy content for software testing, not an actual employer policy.",
                "The example applies to fictional team members and does not replace "
                "local laws, an employment agreement, or guidance from a qualified professional.",
            )),
            ("Attendance", (
                "Team members should record working time accurately and notify their "
                "manager as early as practical when an unexpected absence or delay occurs.",
                "Managers should review attendance consistently, discuss recurring "
                "barriers respectfully, and protect personal information shared during "
                "an absence notification.",
            )),
            ("Leave requests", (
                "Planned leave should be requested through the fictional team calendar "
                "with reasonable notice. A request is confirmed only after the manager "
                "records approval in that calendar.",
                "For urgent illness or emergencies, the team member should use the "
                "usual contact channel as soon as practical. Medical details need not "
                "be shared beyond what is necessary to administer leave.",
            )),
            ("Records and questions", (
                "Leave records should be limited to scheduling and administration needs, "
                "kept in an access-controlled location, and retained only as long as needed.",
                "Questions about this sample should be directed to the fictional People "
                "Operations contact. This document contains no real company data.",
            )),
        ),
    ),
    PolicyDocument(
        title="Remote Work Policy",
        filename="sample_remote_work_policy.pdf",
        sections=(
            ("Purpose and scope", (
                "This fictional sample describes general expectations for remote work. "
                "It is dummy content created for document-search testing.",
                "Remote arrangements should support service quality, team collaboration, "
                "and the well-being of team members while following applicable law.",
            )),
            ("Work location and availability", (
                "A team member should keep their manager informed of their normal work "
                "location and working hours. Changes that affect availability or "
                "cross-border work require advance review under the fictional process.",
                "During agreed working hours, team members should be reachable through "
                "the team's approved communication channels and keep their calendar current.",
            )),
            ("Equipment and workspace", (
                "Use organization-approved devices for work and keep them physically "
                "secure. Report lost equipment promptly using the security contact route.",
                "Choose a workspace that supports privacy during calls. Avoid discussing "
                "confidential topics where they can be overheard or displayed to others.",
            )),
            ("Collaboration and review", (
                "Teams should document decisions, provide accessible meeting notes when "
                "appropriate, and agree on periodic check-ins. Remote work is evaluated "
                "by role needs and outcomes, not by continuous monitoring.",
                "This fictional policy does not promise a particular work arrangement "
                "and contains no real company data.",
            )),
        ),
    ),
    PolicyDocument(
        title="IT Security and Data Protection Policy",
        filename="sample_it_security_data_protection_policy.pdf",
        sections=(
            ("Purpose and data handling", (
                "This fictional sample provides basic security and privacy practices "
                "for testing. It contains dummy content and no actual company information.",
                "Access only the information needed for an assigned task. Store work "
                "information in approved locations and follow the applicable retention "
                "and deletion schedule.",
            )),
            ("Account and device security", (
                "Use unique passwords and multifactor authentication where available. "
                "Never share credentials or approve a sign-in prompt that you did not initiate.",
                "Install operating-system and application updates promptly. Lock devices "
                "when unattended and use approved encryption and endpoint protections.",
            )),
            ("Handling and sharing information", (
                "Verify recipients and sharing permissions before sending files. Use "
                "approved transfer tools for sensitive material and remove access when "
                "it is no longer required.",
                "Do not place confidential work data in personal email, unapproved "
                "cloud storage, or public AI services. Minimize personal data in notes "
                "and test datasets.",
            )),
            ("Incident reporting", (
                "Report suspected phishing, lost devices, unexpected disclosure, or "
                "unusual account activity promptly through the fictional security "
                "incident channel. Include relevant facts without forwarding secrets.",
                "Preserve evidence where safe to do so and follow incident-response "
                "instructions. Questions should go to the fictional security contact.",
            )),
        ),
    ),
)


def _policy_pdf_path(policy: PolicyDocument, samples_dir: Path) -> Path:
    return samples_dir / policy.filename


def _write_policy_pdf(policy: PolicyDocument, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#24364B"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "PolicySection",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#315B7D"),
        spaceBefore=8,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["BodyText"],
        leading=15,
        spaceAfter=8,
    )

    story: list[Any] = [
        Paragraph(escape(policy.title), title_style),
        Paragraph(
            "<b>FICTIONAL SAMPLE POLICY — DUMMY CONTENT FOR TESTING</b>",
            body_style,
        ),
        Spacer(1, 0.1 * inch),
    ]
    for heading, paragraphs in policy.sections:
        story.append(Paragraph(escape(heading), section_style))
        story.extend(Paragraph(escape(text), body_style) for text in paragraphs)

    SimpleDocTemplate(
        str(path),
        pagesize=letter,
        rightMargin=0.8 * inch,
        leftMargin=0.8 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=policy.title,
        author="AI-Query-Docs fictional sample generator",
    ).build(story)


def ensure_policy_pdfs(samples_dir: Path = SAMPLES_DIR) -> dict[str, Path]:
    """Create missing policy PDFs, leaving any existing files untouched."""
    paths: dict[str, Path] = {}
    for policy in POLICIES:
        path = _policy_pdf_path(policy, samples_dir)
        if not path.exists():
            _write_policy_pdf(policy, path)
        paths[policy.title] = path
    return paths


def extract_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract and clean text from a PDF while keeping one-based page numbers."""
    reader = PdfReader(BytesIO(pdf_path.read_bytes()))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = unicodedata.normalize("NFKC", raw_text)
        text = re.sub(r"[^\S\n]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append({"page": page_number, "text": text})
    if not any(page["text"] for page in pages):
        raise ValueError(f"No extractable text found in {pdf_path.name}.")
    return pages


def _seed_one(
    store: SupabaseStore,
    storage: SupabaseObjectStorage | None,
    policy: PolicyDocument,
    pdf_path: Path,
    embedder: Any,
) -> SeedResult:
    raw_bytes = pdf_path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    object_path = (
        storage.object_path(pdf_path.name, content_hash)
        if storage is not None
        else None
    )
    document = store.insert_document(
        filename=pdf_path.name,
        title=policy.title,
        document_type="policy",
        file_path=None,
        content_hash=content_hash,
    )

    if not document.created:
        if document.status == "active":
            return SeedResult(policy.title, "duplicate", 0)
        if document.status != "failed" or not store.retry_failed_document(document.document_id):
            return SeedResult(policy.title, "already_processing", 0)

    object_uploaded = False
    try:
        pages = extract_pdf_pages(pdf_path)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError(f"No text chunks produced for {pdf_path.name}.")
        embedded_chunks = embedder.embed_chunks(chunks, text_key="text")
        stored_chunks = [
            {
                "chunk_index": chunk["index"],
                "content": chunk["text"],
                "embedding": chunk["embedding"],
                "metadata": {"page_number": chunk["page"]},
            }
            for chunk in embedded_chunks
        ]
        if storage is not None:
            storage.upload(
                object_path,
                raw_bytes,
                content_type="application/pdf",
            )
            object_uploaded = True
        inserted_count = store.insert_chunks_and_activate(
            document.document_id,
            stored_chunks,
            file_path=object_path if storage is not None else None,
        )
    except Exception as exc:
        if object_uploaded and storage is not None:
            try:
                storage.delete(object_path)
            except Exception as cleanup_exc:
                logger.error(
                    "Supabase Storage compensation failed (%s).",
                    type(cleanup_exc).__name__,
                )
        store.mark_document_failed(document.document_id)
        logger.error(
            "Indexing failed for %s (%s).",
            policy.title,
            type(exc).__name__,
        )
        return SeedResult(policy.title, "failed", 0)

    return SeedResult(policy.title, "active", inserted_count)


def seed_documents(
    *,
    store: SupabaseStore | None = None,
    storage: SupabaseObjectStorage | None = None,
    samples_dir: Path = SAMPLES_DIR,
    embedder: Any | None = None,
) -> list[SeedResult]:
    """Generate absent samples, embed and persist policies with duplicate safety."""
    target_store = store if store is not None else SupabaseStore()
    pdf_paths = ensure_policy_pdfs(samples_dir)

    if embedder is None:
        from embeddings.service import EmbeddingService

        embedder = EmbeddingService()

    return [
        _seed_one(target_store, storage, policy, pdf_paths[policy.title], embedder)
        for policy in POLICIES
    ]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv(PROJECT_ROOT / ".env")
    try:
        results = seed_documents(storage=SupabaseObjectStorage())
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 2

    for result in results:
        print(f"{result.title}: {result.status} ({result.chunks} chunks)")
    return 1 if any(result.status == "failed" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
