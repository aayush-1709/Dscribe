"""
GET /api/session/{session_id}/reconciliation

Returns the full ReconciliationResult for a session so the frontend can
display the medication diff table, flags, and summary counts.

The reconciliation result is populated by the agent loop's
_run_medication_reconciliation step and stored inside the AgentResult
under the key `reconciliation_result`.  It is retrieved here via the
session result store.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status

from backend.api import session_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["reconciliation"])


@router.get(
    "/session/{session_id}/reconciliation",
    summary="Get medication reconciliation result for a session",
    description=(
        "Returns the full ReconciliationResult including the medication diff table, "
        "change classifications (CONTINUED/MODIFIED/STOPPED/NEW), undocumented-change "
        "flags, insulin safety flag, and summary counts.\n\n"
        "Requires that the agent loop has already been run for this session "
        "(POST /api/run-agent)."
    ),
    response_model=dict,   # ReconciliationResult is returned as a plain dict
)
async def get_reconciliation(session_id: str) -> dict[str, Any]:
    """
    Retrieve the medication reconciliation result from the session store.

    Returns 404 if:
      - The session does not exist.
      - The agent loop has not run yet for this session.
      - The reconciliation step was not executed (no relevant documents).
    """
    result = await session_store.get_result(session_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No agent result found for session '{session_id}'. "
                "Run the agent first via POST /api/run-agent."
            ),
        )

    reconciliation = result.get("reconciliation_result")
    if reconciliation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Session '{session_id}' has an agent result but no reconciliation data. "
                "This happens when neither MEDICATION_CHART nor DISCHARGE_SUMMARY "
                "documents were present in the session."
            ),
        )

    return reconciliation


@router.get(
    "/session/{session_id}/reconciliation/diff-table",
    summary="Get just the medication diff table rows",
    response_model=list,
)
async def get_diff_table(session_id: str) -> list[dict[str, Any]]:
    """
    Lightweight endpoint that returns only the diff_table array.

    Useful for populating a compact medications table in the UI without
    transmitting the full reconciliation payload.
    """
    result = await session_store.get_result(session_id)
    if not result or not result.get("reconciliation_result"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No reconciliation data for session '{session_id}'.",
        )

    diff_table = result["reconciliation_result"].get("diff_table", [])
    return diff_table


@router.get(
    "/session/{session_id}/reconciliation/flags",
    summary="Get reconciliation flags only",
    response_model=list,
)
async def get_reconciliation_flags(session_id: str) -> list[dict[str, Any]]:
    """
    Returns only the list of ReconciliationFlag objects for this session.

    Use this for displaying a focused flag banner without the full payload.
    """
    result = await session_store.get_result(session_id)
    if not result or not result.get("reconciliation_result"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No reconciliation data for session '{session_id}'.",
        )

    flags = result["reconciliation_result"].get("flags", [])
    return flags
