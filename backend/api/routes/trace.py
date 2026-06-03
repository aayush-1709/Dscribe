"""
Trace inspection endpoints.

GET /api/session/{session_id}/trace
    Query: format=human|json|summary, since_index=int

GET /api/session/{session_id}/trace/flags
    Entries where at least one flag was raised.

GET /api/session/{session_id}/trace/critical
    Entries with severity WARNING, ERROR, or CRITICAL.

GET /api/session/{session_id}/trace/export
    Full human-readable trace as a downloadable .txt file.

GET /api/session/{session_id}/trace/health
    Completeness validation report.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from backend.agent.tracer import (
    TraceFormatter,
    TraceHealthReport,
    validate_trace_completeness,
    trace_store,
)
from backend.api import session_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["trace"])


def _require_trace(session_id: str) -> list:
    """Return the trace list or raise 404."""
    entries = trace_store.get_all(session_id)
    if entries is None:
        raise HTTPException(404, f"No trace found for session '{session_id}'")
    return entries


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/trace
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace",
    summary="Get agent trace",
    response_model=None,
)
async def get_trace(
    session_id: str,
    format: str = Query(default="json", regex="^(human|json|summary)$"),
    since_index: int = Query(default=0, ge=0),
) -> Any:
    """
    Return the trace for a session in the requested format.

    Parameters
    ──────────
    format       : `human` returns plain text, `json` returns a dict, `summary`
                   returns aggregated metrics.
    since_index  : Return only entries after this 0-based position (for polling).
    """
    entries = _require_trace(session_id)

    if since_index > 0:
        entries = entries[since_index:]

    if not entries and format != "summary":
        return {"session_id": session_id, "entries": [], "total": 0}

    if format == "human":
        return PlainTextResponse(
            content=TraceFormatter.format_human_readable(entries),
            media_type="text/plain",
        )

    if format == "summary":
        # Attempt to infer completion status from stored result
        stored = await session_store.get_result(session_id)
        completion_status = "UNKNOWN"
        if stored:
            reason = stored.get("termination_reason", "")
            if "complete" in reason or "compiled" in reason:
                completion_status = "COMPLETE"
            elif "error" in reason or "timeout" in reason:
                completion_status = "FAILED"
            else:
                completion_status = "PARTIAL"
        summary = TraceFormatter.format_summary(
            entries,
            session_id=session_id,
            completion_status=completion_status,
        )
        return summary.model_dump(mode="json")

    # Default: JSON
    return TraceFormatter.format_json(entries)


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/trace/flags
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace/flags",
    summary="Trace entries where flags were raised",
    response_model=dict,
)
async def get_flagged_entries(session_id: str) -> dict[str, Any]:
    """Return only entries that raised at least one clinical flag."""
    entries = _require_trace(session_id)
    flagged = [e for e in entries if e.flags_raised]
    return {
        "session_id": session_id,
        "total_flagged": len(flagged),
        "entries": [e.model_dump(mode="json") for e in flagged],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/trace/critical
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace/critical",
    summary="Trace entries with WARNING severity or above",
    response_model=dict,
)
async def get_critical_entries(session_id: str) -> dict[str, Any]:
    """Return only entries with severity WARNING, ERROR, or CRITICAL."""
    entries = _require_trace(session_id)
    critical = [e for e in entries if e.severity in ("WARNING", "ERROR", "CRITICAL")]
    return {
        "session_id": session_id,
        "total_critical": len(critical),
        "entries": [e.model_dump(mode="json") for e in critical],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/trace/export
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace/export",
    summary="Download full trace as a .txt file",
)
async def export_trace(session_id: str) -> PlainTextResponse:
    """
    Returns the full human-readable trace as a downloadable plain-text file.
    Useful for clinical audit trails and support tickets.
    """
    entries = _require_trace(session_id)
    text = TraceFormatter.format_human_readable(entries)
    filename = f"agent_trace_{session_id[:12]}.txt"
    return PlainTextResponse(
        content=text,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/trace/health
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/trace/health",
    summary="Trace completeness validation",
    response_model=dict,
)
async def get_trace_health(session_id: str) -> dict[str, Any]:
    """
    Validates the trace for completeness and returns a TraceHealthReport.

    Checks:
      - No gaps in iteration sequence
      - All tool calls have result entries
      - All agent flags appear in the trace
    """
    entries = trace_store.get_all(session_id)
    stored = await session_store.get_result(session_id)
    agent_flags: list[str] = stored.get("flags", []) if stored else []

    report = validate_trace_completeness(
        session_id=session_id,
        trace=entries,
        agent_flags=agent_flags,
    )
    return report.model_dump(mode="json")
