"""
In-memory session store for the ingestion pipeline.

Stores the list of agent-ready ExtractedDocument objects produced by the
IngestionPipeline keyed by session_id.  The agent loop retrieves them later
via GET or a run-agent endpoint.

Production note
───────────────
This implementation is intentionally simple: a module-level dict guarded by an
asyncio.Lock.  Replace with Redis or a database-backed store when horizontal
scaling is needed.  The interface (store / get / delete / list_sessions) is
stable so the callers don't need to change.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from backend.agent.state import ExtractedDocument

logger = logging.getLogger(__name__)

# ── Storage ───────────────────────────────────────────────────────────────────

# { session_id: list[ExtractedDocument] }
_sessions: dict[str, list[ExtractedDocument]] = {}
_lock = asyncio.Lock()

# { session_id: AgentResult.model_dump() }  – stores completed agent run results
_results: dict[str, dict[str, Any]] = {}
_results_lock = asyncio.Lock()


# ── Public API ────────────────────────────────────────────────────────────────

async def store(session_id: str, documents: list[ExtractedDocument]) -> None:
    """Persist a list of documents under `session_id`, overwriting any existing entry."""
    async with _lock:
        _sessions[session_id] = documents
    logger.debug("Session %s stored with %d document(s)", session_id, len(documents))


async def get(session_id: str) -> Optional[list[ExtractedDocument]]:
    """Return the document list for `session_id`, or None if the session doesn't exist."""
    return _sessions.get(session_id)


async def append(session_id: str, documents: list[ExtractedDocument]) -> None:
    """Append more documents to an existing session (useful for multi-batch uploads)."""
    async with _lock:
        if session_id in _sessions:
            _sessions[session_id].extend(documents)
        else:
            _sessions[session_id] = list(documents)
    logger.debug("Session %s now has %d document(s) after append", session_id, len(_sessions[session_id]))


async def delete(session_id: str) -> bool:
    """Remove a session.  Returns True if the session existed."""
    async with _lock:
        existed = session_id in _sessions
        _sessions.pop(session_id, None)
    return existed


def list_sessions() -> list[str]:
    """Return all active session IDs (synchronous – safe for use in health checks)."""
    return list(_sessions.keys())


def session_exists(session_id: str) -> bool:
    """Fast synchronous existence check."""
    return session_id in _sessions


# ── Agent result storage (keyed by session_id) ────────────────────────────────

async def store_result(session_id: str, result_dict: dict[str, Any]) -> None:
    """
    Persist a serialised AgentResult (model_dump()) under `session_id`.
    Called by the run-agent endpoint after AgentLoop.run() completes.
    """
    async with _results_lock:
        _results[session_id] = result_dict
    logger.debug("Agent result stored for session %s", session_id)


async def get_result(session_id: str) -> Optional[dict[str, Any]]:
    """Return the stored AgentResult dict for `session_id`, or None."""
    return _results.get(session_id)


async def delete_result(session_id: str) -> None:
    """Remove the stored result for `session_id`."""
    async with _results_lock:
        _results.pop(session_id, None)
