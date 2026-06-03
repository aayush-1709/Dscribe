"""
Health check endpoint.

GET /api/health
  Returns service status, Gemini availability, active session count, and uptime.

GET /api/health/gemini
  Pings Gemini directly and returns a more detailed connectivity report.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import google.generativeai as genai
from fastapi import APIRouter

from backend.agent.resilience import get_gemini_stats
from backend.api.session_store import list_sessions
from backend.config import GEMINI_API_KEY, MODEL_NAME

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["health"])

# Module-level app-start timestamp (set once at import time)
import time as _time
_APP_START_TIME: float = _time.monotonic()


async def _ping_gemini(timeout: float = 10.0) -> tuple[bool, str]:
    """
    Send a trivial prompt to Gemini to confirm API connectivity.
    Returns (available, message).
    """
    if not GEMINI_API_KEY:
        return False, "GEMINI_API_KEY is not configured"
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(model_name=MODEL_NAME)
        response = await asyncio.wait_for(
            model.generate_content_async("Reply with the single word: ok"),
            timeout=timeout,
        )
        text = (response.text or "").strip().lower()
        return bool(text), f"Response: {text[:30]!r}"
    except asyncio.TimeoutError:
        return False, f"Gemini ping timed out after {timeout}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


@router.get(
    "/health",
    summary="Service health check",
    description=(
        "Returns overall service status including Gemini connectivity (from cache), "
        "active session count, and uptime.  Does NOT ping Gemini on every call — "
        "use GET /api/health/gemini for a live connectivity check."
    ),
    response_model=dict,
)
async def health_check() -> dict[str, Any]:
    """
    Lightweight health endpoint.  Safe to call frequently (no Gemini round-trip).
    """
    stats = get_gemini_stats()
    uptime = _time.monotonic() - _APP_START_TIME

    return {
        "status": "ok",
        "service": "dscribe-backend",
        "uptime_seconds": round(uptime, 1),
        "sessions_active": len(list_sessions()),
        "gemini": {
            "last_call_ts": stats.get("last_call_ts"),
            "last_success_ts": stats.get("last_success_ts"),
            "total_calls": stats.get("total_calls", 0),
            "successful_calls": stats.get("successful_calls", 0),
            "failed_calls": stats.get("failed_calls", 0),
            "timed_out_calls": stats.get("timed_out_calls", 0),
            "blocked_calls": stats.get("blocked_calls", 0),
        },
    }


@router.get(
    "/health/gemini",
    summary="Live Gemini connectivity check",
    description=(
        "Sends a trivial prompt to Gemini and reports whether the API is reachable. "
        "Use this endpoint to diagnose connectivity problems — it makes one real API call."
    ),
    response_model=dict,
)
async def gemini_health_check() -> dict[str, Any]:
    """
    Live Gemini ping.  Makes one real API call — do not call this in a tight loop.
    """
    available, message = await _ping_gemini(timeout=10.0)
    stats = get_gemini_stats()
    uptime = _time.monotonic() - _APP_START_TIME

    return {
        "gemini_available": available,
        "gemini_message": message,
        "last_gemini_call": stats.get("last_call_ts"),
        "sessions_active": len(list_sessions()),
        "uptime_seconds": round(uptime, 1),
    }
