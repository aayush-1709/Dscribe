"""
Agent execution endpoints.

Endpoints
─────────
  POST  /api/session/{session_id}/run
        Start the agent loop for a session in the background.
        Returns immediately with {"session_id": ..., "status": "running"}.

  GET   /api/session/{session_id}/status/stream
        Server-Sent Events stream — pushes SessionLiveStatus every 500 ms
        while the agent is running.  Sends a final "complete" event when done.

  GET   /api/session/{session_id}/iterations
        Returns the full IterationStatus (with iteration_history) for debugging
        and the frontend's iteration counter.

  GET   /api/session/{session_id}/result
        Returns the ControlledResult once the agent has finished.
        Returns 202 Accepted if the agent is still running.

SSE event format
────────────────
  data: <SessionLiveStatus JSON>\n\n

Each message carries an `event` field inside the JSON:
  "iteration_update"  – normal progress event
  "economy_mode"      – first notification that economy mode was activated
  "complete"          – agent finished (check result_available / partial_result)
  "error"             – unexpected agent error
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse

from backend.agent.controller import (
    AgentController,
    ControlledResult,
    IterationStatus,
    SessionLiveStatus,
    clear_live_status,
    get_active_session_count,
    get_live_status,
    update_live_status,
)
from backend.agent.loop import AgentLoop
from backend.api import session_store
from backend.config import MAX_CONCURRENT_SESSIONS, SESSION_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["agent"])

# ── Per-session task and result tracking ─────────────────────────────────────

# { session_id: ControlledResult.model_dump() }
_controlled_results: dict[str, dict[str, Any]] = {}

# { session_id: asyncio.Task }  – live background tasks
_running_tasks: dict[str, asyncio.Task] = {}   # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# POST /api/session/{session_id}/run
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/session/{session_id}/run",
    summary="Start agent execution for a session",
    response_model=dict,
)
async def run_agent(session_id: str) -> dict[str, Any]:
    """
    Start the discharge summary agent for an existing session.

    Prerequisites
    ─────────────
    Documents must have been uploaded via POST /api/ingest first.

    The agent runs **in the background** — this endpoint returns immediately.
    Poll GET /api/session/{session_id}/status/stream (SSE) for live progress,
    or GET /api/session/{session_id}/result once the stream completes.
    """
    # ── Guard: session must have documents ───────────────────────────────────
    docs = await session_store.get(session_id)
    if not docs:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or has no documents. "
            "Upload documents first via POST /api/ingest.",
        )

    # ── Guard: already running ────────────────────────────────────────────────
    if session_id in _running_tasks and not _running_tasks[session_id].done():
        raise HTTPException(
            status_code=409,
            detail=f"Session '{session_id}' is already running. "
            "Connect to GET /api/session/{session_id}/status/stream to monitor it.",
        )

    # ── Guard: concurrency limit ──────────────────────────────────────────────
    active = get_active_session_count()
    if active >= MAX_CONCURRENT_SESSIONS:
        raise HTTPException(
            status_code=503,
            detail=f"Maximum concurrent sessions ({MAX_CONCURRENT_SESSIONS}) reached. "
            "Please retry after an active session completes.",
        )

    # ── Launch background task ────────────────────────────────────────────────
    async def _run_session() -> None:
        try:
            controller = AgentController(session_id=session_id)
            loop = AgentLoop(documents=docs, session_id=session_id)
            result = await controller.run_with_controls(loop)
            _controlled_results[session_id] = result.model_dump(mode="json")
            # Mirror into the existing session_store so other endpoints can access it
            if result.agent_result:
                await session_store.store_result(session_id, result.agent_result)
            logger.info(
                "[%s] Agent task completed – stop_reason=%s is_partial=%s",
                session_id,
                result.stop_reason,
                result.is_partial,
            )
        except Exception as exc:
            logger.exception("[%s] Agent background task raised: %s", session_id, exc)
            update_live_status(
                session_id,
                SessionLiveStatus(
                    event="error",
                    session_id=session_id,
                    is_complete=True,
                    partial_result=True,
                    result_available=False,
                    stop_reason="error",
                ),
            )

    task = asyncio.create_task(_run_session(), name=f"agent-{session_id}")
    _running_tasks[session_id] = task

    logger.info("[%s] Agent task started (%d document(s))", session_id, len(docs))
    return {
        "session_id": session_id,
        "status": "running",
        "message": (
            "Agent started. Connect to "
            f"GET /api/session/{session_id}/status/stream for live updates."
        ),
        "documents": len(docs),
        "stream_url": f"/api/session/{session_id}/status/stream",
        "result_url": f"/api/session/{session_id}/result",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/status/stream  (SSE)
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/status/stream",
    summary="Live SSE stream of agent progress",
    response_class=StreamingResponse,
)
async def stream_status(session_id: str) -> StreamingResponse:
    """
    Server-Sent Events stream for real-time agent progress.

    Emits a `SessionLiveStatus` JSON payload every 500 ms while the agent runs.
    Sends a final `{"event": "complete", ...}` event when the agent finishes.

    The stream automatically closes after SESSION_TIMEOUT_SECONDS + 60 s to
    prevent clients from hanging indefinitely on a crashed session.
    """
    return StreamingResponse(
        _sse_generator(session_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Disable nginx buffering for SSE
            "Connection": "keep-alive",
        },
    )


async def _sse_generator(session_id: str) -> AsyncGenerator[str, None]:
    """
    Async generator that yields SSE-formatted strings.

    Polls the module-level live status store every 500 ms.
    Stops when:
      - A 'complete' or 'error' event is seen.
      - The connection has been open for SESSION_TIMEOUT_SECONDS + 60 s.
    """
    max_stream_seconds = SESSION_TIMEOUT_SECONDS + 60.0
    start_time = time.monotonic()
    last_json: Optional[str] = None

    # Send an initial "connecting" heartbeat so the client knows the stream is live
    yield _sse_event(
        SessionLiveStatus(
            event="iteration_update",
            session_id=session_id,
            current_step="Connecting to agent…",
        ).model_dump_json()
    )

    while time.monotonic() - start_time < max_stream_seconds:
        await asyncio.sleep(0.5)

        status = get_live_status(session_id)
        if status is None:
            # Session not yet started or already cleaned up — keep waiting
            continue

        current_json = status.model_dump_json()

        # Only push when the status has actually changed (reduces noise)
        if current_json != last_json:
            last_json = current_json
            yield _sse_event(current_json)

        # Stop streaming once the agent is done
        if status.is_complete:
            break

    # Final keepalive in case the loop exits without a 'complete' event
    if last_json is None or not _is_complete_event(last_json):
        yield _sse_event(
            json.dumps({
                "event": "complete",
                "session_id": session_id,
                "result_available": session_id in _controlled_results,
                "partial_result": True,
                "stop_reason": "stream_timeout",
                "is_complete": True,
            })
        )


def _sse_event(data: str) -> str:
    """Format a string as a proper SSE data message."""
    return f"data: {data}\n\n"


def _is_complete_event(json_str: str) -> bool:
    """Quick check if a JSON string represents a completion event."""
    try:
        return json.loads(json_str).get("is_complete", False)
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/iterations
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/iterations",
    summary="Iteration history and progress metrics",
    response_model=dict,
)
async def get_iterations(session_id: str) -> dict[str, Any]:
    """
    Returns the full IterationStatus for a session, including:
      - current_iteration, remaining_iterations, is_at_risk
      - estimated_completion (0.0 – 1.0)
      - full iteration_history (one record per executed step)
      - token budget usage

    Works both while the agent is running (live data) and after completion
    (from the stored ControlledResult).
    """
    # ── Live data from the SSE store ─────────────────────────────────────────
    live = get_live_status(session_id)

    # ── Completed data from the controlled result ─────────────────────────────
    stored = _controlled_results.get(session_id)
    history = stored.get("iteration_history", []) if stored else []

    if live is None and stored is None:
        raise HTTPException(
            status_code=404,
            detail=f"No iteration data found for session '{session_id}'. "
            "Start the agent first via POST /api/session/{session_id}/run.",
        )

    return {
        "session_id": session_id,
        "current_iteration": live.iteration if live else (stored or {}).get("total_iterations", 0),
        "max_iterations": 25,
        "remaining_iterations": max(
            0, 25 - (live.iteration if live else (stored or {}).get("total_iterations", 0))
        ),
        "is_at_risk": (live.iteration if live else 0) >= 20,
        "estimated_completion": live.progress_percent / 100 if live else 1.0,
        "tokens_used": live.tokens_used if live else (stored or {}).get("total_tokens_estimated", 0),
        "economy_mode": live.economy_mode if live else (stored or {}).get("economy_mode_triggered", False),
        "is_running": session_id in _running_tasks and not _running_tasks[session_id].done(),
        "stop_reason": (stored or {}).get("stop_reason"),
        "iteration_history": history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/session/{session_id}/result
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/session/{session_id}/result",
    summary="Retrieve the agent result for a session",
    response_model=dict,
)
async def get_result(session_id: str) -> dict[str, Any]:
    """
    Returns the full ControlledResult once the agent has finished.

    Returns HTTP 202 Accepted if the agent is still running, so the client
    knows to keep polling.
    """
    # ── Still running ─────────────────────────────────────────────────────────
    task = _running_tasks.get(session_id)
    if task and not task.done():
        live = get_live_status(session_id)
        return {
            "status": "running",
            "session_id": session_id,
            "iteration": live.iteration if live else 0,
            "progress_percent": live.progress_percent if live else 0.0,
            "message": "Agent is still running. Poll again or use the SSE stream.",
        }

    # ── Completed result ──────────────────────────────────────────────────────
    stored = _controlled_results.get(session_id)
    if stored:
        return {"status": "complete", "session_id": session_id, **stored}

    # ── Try the session_store fallback (result stored by other means) ─────────
    fallback = await session_store.get_result(session_id)
    if fallback:
        return {"status": "complete", "session_id": session_id, "agent_result": fallback}

    raise HTTPException(
        status_code=404,
        detail=f"No result found for session '{session_id}'. "
        "The agent may not have run yet.",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# POST /api/session/{session_id}/generate
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/session/{session_id}/generate",
    summary="Run agent loop synchronously and return the full structured result",
    response_model=dict,
)
async def generate_summary(session_id: str) -> dict[str, Any]:
    """
    Main generation endpoint.

    Flow
    ────
    a) Retrieves ingested documents from the session store.
    b) Creates AgentLoop, AgentController, and AgentTracer.
    c) Runs the controlled agent loop (blocking until complete or timeout).
    d) Returns a structured AgentResult with trace summary, safety flags, and
       a mandatory "DRAFT ONLY" warning.

    Prerequisites
    ─────────────
    Documents must have been uploaded via POST /api/ingest first, providing
    this `session_id`.

    Response shape
    ──────────────
    {
      session_id: str,
      status: "COMPLETE" | "PARTIAL" | "FAILED",
      discharge_summary: dict,
      validation_result: dict | null,
      reconciliation_result: dict | null,
      conflicts: list,
      missing_data_report: dict | null,
      trace_summary: dict,
      trace_url: str,
      flags: list,
      warning: "DRAFT ONLY — All content requires clinician verification"
    }
    """
    # ── Concurrent session limit ──────────────────────────────────────────────
    active = get_active_session_count()
    if active >= MAX_CONCURRENT_SESSIONS:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Maximum concurrent sessions ({MAX_CONCURRENT_SESSIONS}) reached. "
                "Please retry in a moment."
            ),
        )

    # ── Retrieve ingested documents ───────────────────────────────────────────
    docs_raw = await session_store.get(session_id)
    if docs_raw is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Session '{session_id}' not found. "
                "Upload documents via POST /api/ingest first."
            ),
        )

    from backend.agent.state import ExtractedDocument
    try:
        documents: list[ExtractedDocument] = [
            ExtractedDocument(**d) if isinstance(d, dict) else d  # type: ignore[arg-type]
            for d in docs_raw
        ]
    except Exception as parse_exc:
        logger.error("[%s] generate: failed to parse documents: %s", session_id, parse_exc)
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse stored documents: {parse_exc}",
        )

    if not documents:
        raise HTTPException(
            status_code=422,
            detail="No documents found in this session. Upload PDFs via POST /api/ingest first.",
        )

    # ── Build and wire agent components ──────────────────────────────────────
    loop = AgentLoop(documents=documents, session_id=session_id)
    controller = AgentController(session_id=session_id)

    logger.info(
        "[%s] generate: starting synchronous agent run (%d document(s), timeout=%.0fs)",
        session_id,
        len(documents),
        SESSION_TIMEOUT_SECONDS,
    )
    t_start = time.time()

    # run_with_controls creates+wires the AgentTracer, enforces all limits,
    # and blocks until completion or timeout.
    controlled: ControlledResult = await controller.run_with_controls(loop)

    elapsed = time.time() - t_start
    logger.info(
        "[%s] generate: completed in %.1fs (stop_reason=%s partial=%s)",
        session_id,
        elapsed,
        controlled.stop_reason,
        controlled.is_partial,
    )

    # ── Store result for /result and /iterations endpoints ────────────────────
    _controlled_results[session_id] = controlled.model_dump(mode="json")
    await session_store.store_result(session_id, controlled.model_dump(mode="json"))

    # ── Build structured response ─────────────────────────────────────────────
    agent_result: dict[str, Any] = controlled.agent_result or {}

    status = (
        "FAILED"   if controlled.stop_reason == "error"
        else "PARTIAL"  if controlled.is_partial
        else "COMPLETE"
    )

    from backend.agent.tracer import trace_store, TraceFormatter, validate_trace_completeness
    trace_entries = trace_store.get_all(session_id)
    trace_summary = controlled.trace_summary or TraceFormatter.format_summary(
        trace_entries,
        session_id=session_id,
        completion_status=status,
    ).model_dump(mode="json")

    response: dict[str, Any] = {
        "session_id": session_id,
        "status": status,
        "discharge_summary": agent_result.get("compiled_summary"),
        "validation_result": agent_result.get("validation_result"),
        "reconciliation_result": agent_result.get("reconciliation_result"),
        "conflicts": agent_result.get("conflict_summary", {}).get("all_conflicts", []),
        "missing_data_report": agent_result.get("missing_data_report"),
        "trace_summary": trace_summary,
        "trace_url": f"/api/session/{session_id}/trace",
        "flags": agent_result.get("flags", []),
        "warning": "DRAFT ONLY — All content requires clinician verification",
        # Additional metadata for transparency
        "total_iterations": controlled.total_iterations,
        "total_tokens_estimated": controlled.total_tokens_estimated,
        "economy_mode_triggered": controlled.economy_mode_triggered,
        "is_partial": controlled.is_partial,
        "partial_warning": controlled.partial_warning,
        "elapsed_seconds": round(elapsed, 1),
    }

    return response
