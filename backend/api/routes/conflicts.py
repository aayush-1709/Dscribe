"""
GET /api/session/{session_id}/conflicts

Returns all detected cross-document clinical conflicts for a session.

The conflict list is populated by the agent loop's `conflict_detection` step
(always injected before `compile_summary`) and persisted inside the AgentResult
under the key `conflict_summary`.  It is retrieved via the session result store.

Endpoints
─────────
  GET /api/session/{session_id}/conflicts
      Full ConflictSummary payload.

  GET /api/session/{session_id}/conflicts/high
      Only HIGH severity conflicts — for a focused alert banner in the UI.

  GET /api/session/{session_id}/conflicts/{conflict_id}
      Single conflict by ID — for a detail panel.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Path, status

from backend.api import session_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["conflicts"])


# ── Shared retrieval helper ────────────────────────────────────────────────────

async def _fetch_conflict_summary(session_id: str) -> dict[str, Any]:
    """
    Retrieve `conflict_summary` from the stored AgentResult.
    Raises 404 if the session result is absent or has no conflict data.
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

    conflict_summary = result.get("conflict_summary")
    if conflict_summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Session '{session_id}' has an agent result but no conflict data. "
                "This happens when the conflict_detection step found no relevant "
                "documents to compare, or the step did not complete."
            ),
        )

    return conflict_summary


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get(
    "/session/{session_id}/conflicts",
    summary="Get all detected clinical conflicts for a session",
    description=(
        "Returns the full ConflictSummary including:\n"
        "- `total_conflicts`, `high_severity`, `medium_severity`, `low_severity`\n"
        "- `conflicts_by_type` dict (DIAGNOSIS_CONFLICT, MEDICATION_CONFLICT, etc.)\n"
        "- `all_conflicts`: complete list of Conflict objects\n\n"
        "Every Conflict object carries:\n"
        "- `values`: each conflicting statement with its source document\n"
        "- `flag_message`: human-readable text for UI display\n"
        "- `resolution`: always null — the agent never resolves conflicts\n"
        "- `clinician_action_required`: always true\n\n"
        "Requires: the agent loop must have completed for this session."
    ),
    response_model=dict,
)
async def get_conflicts(session_id: str) -> dict[str, Any]:
    """Return the full ConflictSummary for the session."""
    return await _fetch_conflict_summary(session_id)


@router.get(
    "/session/{session_id}/conflicts/high",
    summary="Get only HIGH severity conflicts",
    description=(
        "Returns the subset of conflicts with severity='HIGH'. "
        "Use this for rendering a top-of-page escalation banner without "
        "transmitting the full payload."
    ),
    response_model=list,
)
async def get_high_severity_conflicts(session_id: str) -> list[dict[str, Any]]:
    """Return only HIGH severity conflicts for the session."""
    summary = await _fetch_conflict_summary(session_id)
    return [c for c in summary.get("all_conflicts", []) if c.get("severity") == "HIGH"]


@router.get(
    "/session/{session_id}/conflicts/{conflict_id}",
    summary="Get a single conflict by its UUID",
    description=(
        "Returns one Conflict object identified by `conflict_id`. "
        "Use this for a conflict detail / resolution panel in the UI."
    ),
    response_model=dict,
)
async def get_conflict_detail(
    session_id: str,
    conflict_id: str = Path(description="UUID of the conflict to retrieve"),
) -> dict[str, Any]:
    """Return a single Conflict object by its conflict_id."""
    summary = await _fetch_conflict_summary(session_id)

    for conflict in summary.get("all_conflicts", []):
        if conflict.get("conflict_id") == conflict_id:
            return conflict

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Conflict '{conflict_id}' not found in session '{session_id}'.",
    )
