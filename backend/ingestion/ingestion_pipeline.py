"""
IngestionPipeline – orchestrates extract → classify → chunk for a batch of
uploaded PDF files.

Design rules:
  - Per-file failures are caught and recorded in IngestionResult.failed_docs.
    The pipeline NEVER aborts because one file is broken.
  - All Gemini calls (classification, OCR) are async; CPU-bound PDF work
    (pdfplumber, fitz) runs in the default ThreadPoolExecutor via asyncio.to_thread().
  - Temporary files are created for each UploadFile and cleaned up whether the
    ingestion succeeds or fails.
  - The pipeline converts DocumentChunk → agent.state.ExtractedDocument so
    the session store only needs to know about one model type.

UploadFile → IngestedDocument (PDFExtractor)
         → ClassificationResult (DocumentClassifier)  [updates IngestedDocument.doc_type]
         → list[DocumentChunk] (DocumentChunker)
         → list[ExtractedDocument] (for agent session)
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
from collections import defaultdict
from typing import Any

from fastapi import UploadFile

from backend.agent.state import ExtractedDocument as AgentDocument
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.document_classifier import DocumentClassifier
from backend.ingestion.models import (
    DocumentChunk,
    DocumentType,
    IngestedDocument,
    IngestedDocSummary,
    IngestionError,
    IngestionResult,
)
from backend.ingestion.pdf_extractor import PDFExtractor

logger = logging.getLogger(__name__)


def _chunk_to_agent_document(chunk: DocumentChunk) -> AgentDocument:
    """
    Convert a DocumentChunk into the AgentDocument (agent.state.ExtractedDocument)
    that the AgentLoop expects.

    The doc_type string is the DocumentType enum value (e.g. "lab_report") which
    the planner uses when building extraction steps.
    """
    return AgentDocument(
        doc_id=chunk.chunk_id,
        doc_type=chunk.doc_type.value,
        content=chunk.content,
        confidence=chunk.confidence,
        metadata={
            **chunk.metadata,
            # Convenience fields the planner prompt can reference
            "chunk_id": chunk.chunk_id,
            "source_doc_id": chunk.source_doc_id,
            "source_filename": chunk.source_filename,
            "page_range": list(chunk.page_range),
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
        },
    )


class IngestionPipeline:
    """
    Processes a list of UploadFile objects and returns an IngestionResult plus
    the corresponding list of AgentDocument objects ready for the agent session.

    Usage
    ─────
        pipeline = IngestionPipeline()
        result, agent_docs = await pipeline.ingest_all(files)
        # Store agent_docs in the session and return result + session_id to client
    """

    def __init__(self) -> None:
        self._extractor = PDFExtractor()
        self._classifier = DocumentClassifier()
        self._chunker = DocumentChunker()

    # ─── Public API ──────────────────────────────────────────────────────────

    async def ingest_all(
        self,
        files: list[UploadFile],
        session_id: str | None = None,
    ) -> tuple[IngestionResult, list[AgentDocument]]:
        """
        Process all uploaded files.

        Parameters
        ──────────
        files       : List of FastAPI UploadFile objects (no maximum size limit).
        session_id  : Optional pre-existing session id.  A new UUID is generated
                      if not provided.

        Returns
        ───────
        (IngestionResult, list[AgentDocument])
          - IngestionResult is returned as the API response.
          - list[AgentDocument] is stored in the session for the agent loop.
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        successful_summaries: list[IngestedDocSummary] = []
        failed_docs: list[IngestionError] = []
        all_agent_docs: list[AgentDocument] = []
        doc_type_counts: defaultdict[str, int] = defaultdict(int)
        total_chunks = 0

        logger.info(
            "[session=%s] IngestionPipeline.ingest_all() – processing %d file(s)",
            session_id,
            len(files),
        )

        for upload_file in files:
            filename = upload_file.filename or "unknown.pdf"
            try:
                summary, agent_docs = await self._process_one_file(upload_file, filename)
                successful_summaries.append(summary)
                all_agent_docs.extend(agent_docs)
                total_chunks += summary.chunks_produced
                doc_type_counts[summary.doc_type] += 1
            except Exception as exc:
                logger.exception("[session=%s] Failed to process '%s': %s", session_id, filename, exc)
                failed_docs.append(
                    IngestionError(
                        filename=filename,
                        error=str(exc),
                        stage="extraction",
                        details="Unhandled exception – see server logs for traceback",
                    )
                )

        result = IngestionResult(
            session_id=session_id,
            successful_docs=successful_summaries,
            failed_docs=failed_docs,
            total_chunks=total_chunks,
            doc_type_summary=dict(doc_type_counts),
            total_files_received=len(files),
            total_files_succeeded=len(successful_summaries),
            total_files_failed=len(failed_docs),
        )

        logger.info(
            "[session=%s] Ingestion complete – %d succeeded, %d failed, %d chunks",
            session_id,
            len(successful_summaries),
            len(failed_docs),
            total_chunks,
        )
        return result, all_agent_docs

    # ─── Per-file processing ─────────────────────────────────────────────────

    async def _process_one_file(
        self, upload_file: UploadFile, filename: str
    ) -> tuple[IngestedDocSummary, list[AgentDocument]]:
        """
        Full pipeline for a single file: save → extract → classify → chunk → convert.

        A temporary file is used because pdfplumber and fitz both require a file
        path.  The temp file is always deleted even if an intermediate step fails.
        """
        tmp_path = await self._save_to_temp(upload_file, filename)

        try:
            # ── Stage 1: PDF extraction ───────────────────────────────────────
            ingested_doc: IngestedDocument = await self._extractor.extract(
                tmp_path, original_filename=filename
            )

            # ── Stage 2: Document classification ─────────────────────────────
            try:
                clf = await self._classifier.classify(ingested_doc.full_text)
                ingested_doc.doc_type = clf.doc_type
                ingested_doc.classification_confidence = clf.confidence
                ingested_doc.classification_reasoning = clf.reasoning
            except Exception as exc:
                logger.warning("Classification failed for '%s': %s – defaulting to UNKNOWN", filename, exc)
                ingested_doc.doc_type = DocumentType.UNKNOWN
                ingested_doc.classification_confidence = 0.0
                ingested_doc.classification_reasoning = f"Classification failed: {exc}"

            # ── Stage 3: Chunking ─────────────────────────────────────────────
            chunks: list[DocumentChunk] = self._chunker.chunk(ingested_doc)

            if not chunks:
                # Document exists but has no extractable text
                logger.warning("Document '%s' produced zero chunks (empty/corrupt?)", filename)
                chunks = [
                    DocumentChunk(
                        source_doc_id=ingested_doc.doc_id,
                        source_filename=filename,
                        content="[No text could be extracted from this document]",
                        page_range=(1, ingested_doc.total_pages or 1),
                        doc_type=ingested_doc.doc_type,
                        chunk_index=0,
                        token_count=0,
                        confidence=0.0,
                        metadata={
                            "source_doc_id": ingested_doc.doc_id,
                            "source_filename": filename,
                            "extraction_note": "empty_document",
                        },
                    )
                ]

            # ── Stage 4: Convert chunks to AgentDocument objects ──────────────
            agent_docs = [_chunk_to_agent_document(c) for c in chunks]

            # ── Build the summary for the API response ─────────────────────────
            methods = ingested_doc.extraction_metadata
            summary = IngestedDocSummary(
                doc_id=ingested_doc.doc_id,
                filename=filename,
                doc_type=ingested_doc.doc_type.value,
                total_pages=ingested_doc.total_pages,
                chunks_produced=len(chunks),
                overall_confidence=ingested_doc.overall_confidence,
                classification_reasoning=ingested_doc.classification_reasoning,
                pages_via_pdfplumber=methods.get("pages_via_pdfplumber", 0),
                pages_via_gemini_vision=methods.get("pages_via_gemini_vision", 0),
                pages_failed=methods.get("pages_failed", 0),
            )

            return summary, agent_docs

        finally:
            # Always clean up the temporary file
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ─── File I/O ────────────────────────────────────────────────────────────

    @staticmethod
    async def _save_to_temp(upload_file: UploadFile, filename: str) -> str:
        """
        Read the UploadFile content asynchronously and write it to a temp file.
        Returns the absolute path of the temp file.

        The suffix is preserved so pdfplumber / fitz can detect the format
        correctly.
        """
        content: bytes = await upload_file.read()

        # Derive extension from the original filename
        _, ext = os.path.splitext(filename)
        suffix = ext.lower() if ext else ".pdf"

        # delete=False: we need the path to exist after the with-block closes
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        logger.debug("Saved '%s' to temp file: %s (%d bytes)", filename, tmp_path, len(content))
        return tmp_path
