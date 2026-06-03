"""
FastAPI application entry point.

Run with:
    uvicorn backend.main:app --reload --port 8000

Or from the project root:
    python -m uvicorn backend.main:app --reload
"""

from __future__ import annotations

import logging
import logging.config
import traceback

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import ALLOWED_ORIGINS, LOG_LEVEL
from backend.api.routes.ingest import router as ingest_router
from backend.api.routes.reconciliation import router as reconciliation_router
from backend.api.routes.conflicts import router as conflicts_router
from backend.api.routes.tools import router as tools_router
from backend.api.routes.health import router as health_router
from backend.api.routes.agent import router as agent_router
from backend.api.routes.trace import router as trace_router
from backend.api.routes.chat import router as chat_router

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Dscribe – Medical Discharge Summary API",
    description=(
        "AI-powered backend for generating clinical discharge summaries. "
        "Upload PDFs, run the agentic loop, and retrieve structured summaries."
    ),
    version="0.1.0",
)

# ── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all for any unhandled exception that escapes route handlers.

    Logs the full traceback, then returns a structured 500 response that:
      - Never leaks internal stack traces to the client.
      - Signals whether partial results are available for the session.
      - Includes the session_id so the client can poll for partial data.

    HTTPException and RequestValidationError are handled by FastAPI before
    reaching this handler, so they are NOT caught here.
    """
    # Extract session_id from path params or query string if available
    session_id: str | None = (
        request.path_params.get("session_id")
        or request.query_params.get("session_id")
    )

    # Check whether a partial agent result exists for this session
    partial_available = False
    if session_id:
        try:
            from backend.api import session_store
            result = await session_store.get_result(session_id)
            partial_available = result is not None
        except Exception:
            pass

    # Log the full traceback server-side (never sent to client)
    logger.critical(
        "Unhandled exception on %s %s (session=%s): %s\n%s",
        request.method,
        request.url.path,
        session_id,
        exc,
        traceback.format_exc(),
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal agent error",
            "session_id": session_id,
            "message": (
                "The agent encountered an error. "
                "Partial results may be available."
            ),
            "partial_result_available": partial_available,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clean 422 for malformed request bodies."""
    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed",
            "details": exc.errors(),
        },
    )

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(ingest_router)
app.include_router(reconciliation_router)
app.include_router(conflicts_router)
app.include_router(tools_router)
app.include_router(health_router)
app.include_router(agent_router)
app.include_router(trace_router)
app.include_router(chat_router)


logger.info("Dscribe backend initialised – CORS origins: %s", ALLOWED_ORIGINS)
