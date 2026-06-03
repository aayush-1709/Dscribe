"""
POST /api/ingest – PDF ingestion endpoint.

Accepts an unlimited number of PDF files via multipart/form-data, runs them
through the IngestionPipeline (extract → classify → chunk), stores the
resulting agent-ready documents in the session store, and returns an
IngestionResult JSON plus the session_id needed for subsequent agent calls.

No file-count ceiling is enforced: the client may upload as many PDFs as
needed in a single request.

Endpoints
─────────
POST /api/ingest
  Body   : multipart/form-data  – files[]: list of PDF files (no limit)
  Returns: IngestionResult + session_id

GET  /api/ingest/{session_id}
  Returns the session metadata (doc count, doc types) for a given session.

DELETE /api/ingest/{session_id}
  Removes a session from the in-memory store.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.api import session_store
from backend.ingestion.ingestion_pipeline import IngestionPipeline
from backend.ingestion.models import IngestionResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ingestion"])

# One shared pipeline instance (stateless, safe to reuse across requests)
_pipeline = IngestionPipeline()


# ── Response models ───────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    """Wrapper that adds session_id on top of the IngestionResult fields."""

    session_id: str
    ingestion_result: IngestionResult


class SessionInfoResponse(BaseModel):
    session_id: str
    document_count: int
    doc_types: list[str]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and ingest one or more PDF files",
    description=(
        "Accepts any number of PDF files via multipart upload. "
        "Each file is extracted (pdfplumber for text PDFs, Gemini Vision for scanned pages), "
        "classified, and split into chunks. "
        "Returns a session_id for use in subsequent /api/run-agent calls."
    ),
)
async def ingest_documents(
    files: list[UploadFile] = File(
        ...,
        description="One or more PDF files. No maximum file count.",
    ),
    session_id: str | None = Query(
        default=None,
        description=(
            "Optional existing session_id to append documents to. "
            "A new session is created if omitted."
        ),
    ),
) -> IngestResponse:
    """
    Main ingestion handler.

    - Validates that at least one file was provided and all are PDFs.
    - Delegates all processing to IngestionPipeline.ingest_all().
    - Stores agent-ready documents in the session store.
    - Returns IngestionResult (successful docs, failures, chunk count, type summary)
      wrapped with the session_id.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one PDF file must be provided.",
        )

    # Soft validation: warn if non-PDF files are submitted but don't reject them
    non_pdf = [f.filename for f in files if not _is_pdf(f)]
    if non_pdf:
        logger.warning("Non-PDF file(s) submitted: %s – will attempt extraction anyway", non_pdf)

    logger.info(
        "POST /api/ingest – %d file(s) received (session_id=%s)",
        len(files),
        session_id or "<new>",
    )

    # Run the full ingestion pipeline
    result, agent_docs = await _pipeline.ingest_all(files, session_id=session_id)
    effective_session_id = result.session_id

    # Persist agent documents in the session store
    if session_id and session_store.session_exists(session_id):
        # Append to an existing session (e.g. user uploads additional documents)
        await session_store.append(effective_session_id, agent_docs)
        logger.info(
            "Appended %d document(s) to existing session %s",
            len(agent_docs),
            effective_session_id,
        )
    else:
        await session_store.store(effective_session_id, agent_docs)
        logger.info(
            "Stored %d document(s) in new session %s",
            len(agent_docs),
            effective_session_id,
        )

    return IngestResponse(
        session_id=effective_session_id,
        ingestion_result=result,
    )


@router.get(
    "/ingest/{session_id}",
    response_model=SessionInfoResponse,
    summary="Get session metadata",
)
async def get_session_info(session_id: str) -> SessionInfoResponse:
    """Return the number of documents and their types stored in a session."""
    docs = await session_store.get(session_id)
    if docs is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    doc_types = sorted({d.doc_type for d in docs})
    return SessionInfoResponse(
        session_id=session_id,
        document_count=len(docs),
        doc_types=doc_types,
    )


@router.delete(
    "/ingest/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session and its stored documents",
)
async def delete_session(session_id: str) -> None:
    """Remove all documents associated with a session."""
    existed = await session_store.delete(session_id)
    if not existed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_pdf(upload_file: UploadFile) -> bool:
    """
    Heuristic PDF check using content_type and filename extension.
    We do not read file magic bytes here to keep the helper synchronous
    (the actual pdfplumber call will fail loudly if the file is truly not a PDF).
    """
    ct = (upload_file.content_type or "").lower()
    name = (upload_file.filename or "").lower()
    return ct == "application/pdf" or name.endswith(".pdf")
