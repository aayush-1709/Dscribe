"""
Pydantic v2 models for the ingestion pipeline.

These are separate from agent/state.py models intentionally:
  - Ingestion models are rich and carry pipeline-specific metadata
    (extraction method, per-page confidence, OCR errors, etc.)
  - Agent models (ExtractedDocument) are lean and carry only what the
    LLM loop needs (doc_type, content, metadata, confidence).

The IngestionPipeline is responsible for converting
  DocumentChunk → agent.state.ExtractedDocument
before storing to the session.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ─── Document type taxonomy ──────────────────────────────────────────────────

class DocumentType(str, Enum):
    """
    Controlled vocabulary for medical document types.
    These strings are used as doc_type in ExtractedDocument so the agent's
    planner can reference them by name when building extraction steps.
    """

    ADMISSION_NOTE       = "admission_note"
    PROGRESS_NOTE        = "progress_note"
    LAB_REPORT           = "lab_report"
    MEDICATION_CHART     = "medication_chart"
    NURSING_NOTES        = "nursing_notes"
    CONSULTATION_SHEET   = "consultation_sheet"
    RADIOLOGY_REPORT     = "radiology_report"
    DISCHARGE_SUMMARY    = "discharge_summary"
    ICU_CHART            = "icu_chart"
    PROCEDURE_CHART      = "procedure_chart"
    UNKNOWN              = "unknown"


# ─── Per-page extraction result ──────────────────────────────────────────────

class PageExtractionResult(BaseModel):
    """Stores the result of extracting text from a single PDF page."""

    page_number: int = Field(description="1-based page number")
    text: str = Field(default="", description="Extracted text for this page")
    method: Literal["pdfplumber", "gemini_vision", "extraction_failed"] = Field(
        description=(
            "pdfplumber  – standard text layer used\n"
            "gemini_vision – page was scanned; Gemini Vision used for OCR\n"
            "extraction_failed – all extraction methods failed"
        )
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description=(
            "Estimated confidence in the extracted text quality.\n"
            "pdfplumber pages get 0.95; Gemini Vision pages get 0.85;\n"
            "partial extractions get lower values."
        ),
    )
    char_count: int = Field(default=0)
    error: Optional[str] = Field(
        default=None,
        description="Error message if extraction failed for this page",
    )


# ─── Full ingested document (one per PDF) ────────────────────────────────────

class IngestedDocument(BaseModel):
    """
    Represents the full output of running a PDF through the extractor and
    classifier.  This is an intermediate model; the chunker converts it into
    DocumentChunk objects which are then converted to ExtractedDocument for
    the agent loop.
    """

    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_filename: str
    doc_type: DocumentType = DocumentType.UNKNOWN
    classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    classification_reasoning: str = ""
    # All pages combined with "--- PAGE N ---" markers
    full_text: str = ""
    pages: list[PageExtractionResult] = Field(default_factory=list)
    total_pages: int = 0
    # Mean confidence across all successfully extracted pages
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)


# ─── Document chunk ──────────────────────────────────────────────────────────

class DocumentChunk(BaseModel):
    """
    A contiguous slice of an IngestedDocument with a max of ~3 000 tokens.

    Each chunk maps 1-to-1 to an ExtractedDocument in the agent's session so
    the agent can target individual chunks when planning its extraction steps.
    """

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_doc_id: str = Field(description="doc_id of the parent IngestedDocument")
    source_filename: str = ""
    content: str = Field(description="The text content of this chunk")
    # Inclusive page range [start, end] (1-based)
    page_range: tuple[int, int] = Field(description="First and last page covered by this chunk")
    doc_type: DocumentType = DocumentType.UNKNOWN
    chunk_index: int = Field(description="0-based index within the parent document")
    # Rough token estimate (len(content) // 4)
    token_count: int = 0
    # Mean confidence of the pages that make up this chunk
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─── Classification result ───────────────────────────────────────────────────

class ClassificationResult(BaseModel):
    """Output of DocumentClassifier.classify()."""

    doc_type: DocumentType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


# ─── Ingestion errors ────────────────────────────────────────────────────────

class IngestionError(BaseModel):
    """Captures a per-file failure so the pipeline can continue past it."""

    filename: str
    error: str
    stage: Literal["extraction", "classification", "chunking", "storage"] = "extraction"
    details: Optional[str] = None


# ─── Doc-level summary included in IngestionResult ───────────────────────────

class IngestedDocSummary(BaseModel):
    """Lightweight summary of one successfully processed document."""

    doc_id: str
    filename: str
    doc_type: str
    total_pages: int
    chunks_produced: int
    overall_confidence: float
    classification_reasoning: str
    pages_via_pdfplumber: int = 0
    pages_via_gemini_vision: int = 0
    pages_failed: int = 0


# ─── Final ingestion result returned to the API caller ───────────────────────

class IngestionResult(BaseModel):
    """
    The JSON object returned by POST /api/ingest.

    `session_id` must be passed back in subsequent calls to POST /api/run-agent
    so the agent loop can retrieve the chunked documents from the session store.
    """

    session_id: str
    successful_docs: list[IngestedDocSummary] = Field(default_factory=list)
    failed_docs: list[IngestionError] = Field(default_factory=list)
    total_chunks: int = 0
    # e.g. {"lab_report": 2, "admission_note": 1}
    doc_type_summary: dict[str, int] = Field(default_factory=dict)
    total_files_received: int = 0
    total_files_succeeded: int = 0
    total_files_failed: int = 0
