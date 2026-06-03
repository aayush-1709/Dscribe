"""
Tool management API endpoints.

GET  /api/tools
    Lists all registered tools with their names, descriptions, and JSON schemas.

POST /api/tools/{tool_name}/execute
    Manually trigger a tool invocation.  Useful for testing individual tools
    without running a full agent session.

    For tools that need document chunks (e.g. extract_field, check_conflict),
    pass `session_id` in the request body and chunks will be loaded from the
    session store automatically.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Path, status
from pydantic import BaseModel, Field

from backend.agent.tools import ToolRegistry
from backend.api import session_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["tools"])

# One shared registry instance for the tools API
# (AgentLoop instances own their own registry; this one is only for the API)
_api_registry = ToolRegistry()


# ── Request / response models ─────────────────────────────────────────────────

class ToolExecuteRequest(BaseModel):
    """
    Request body for POST /api/tools/{tool_name}/execute.

    `params` maps directly to the tool's `parameters_schema`.
    `session_id` is optional — when provided, document chunks are loaded from
    the session store and injected into `params["chunks"]` automatically
    (only relevant for tools like extract_field that accept chunks).
    """

    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool parameters matching the tool's parameters_schema",
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "If provided, document chunks for this session are loaded from the "
            "session store and injected into params['chunks']."
        ),
    )


class ToolExecuteResponse(BaseModel):
    """Response envelope for tool execution."""

    tool_name: str
    success: bool
    data: dict[str, Any]
    error: Optional[str] = None
    execution_time_ms: float


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get(
    "/tools",
    summary="List all available agent tools",
    description=(
        "Returns the complete catalogue of registered tools with their names, "
        "one-sentence descriptions, and JSON parameter schemas.\n\n"
        "The agent loop queries this same catalogue (via ToolRegistry) when "
        "deciding which tool to call after each extraction step."
    ),
    response_model=dict,
)
async def list_tools() -> dict[str, Any]:
    """Return all tool schemas keyed by tool name."""
    schemas = _api_registry.get_schemas()
    descriptions = _api_registry.get_descriptions()
    return {
        "tools": schemas,
        "descriptions": descriptions,
        "total": len(schemas),
    }


@router.post(
    "/tools/{tool_name}/execute",
    summary="Manually execute an agent tool",
    description=(
        "Directly invoke a registered tool with the provided parameters. "
        "Useful for testing or debugging individual tools outside a full agent run.\n\n"
        "**Notes:**\n"
        "- For `extract_field`: include `session_id` or pass `chunks` directly in params.\n"
        "- For `check_conflict`: include at least 2 items in `params.values`.\n"
        "- For `drug_interaction_check`: include at least 2 items in `params.medications`.\n"
        "- `escalate_for_review` does not persist flags when called via this endpoint "
        "(no live agent state to modify); the returned `clinical_flag` shows what "
        "would have been created."
    ),
    response_model=ToolExecuteResponse,
)
async def execute_tool(
    tool_name: str = Path(description="Name of the tool to execute"),
    body: ToolExecuteRequest = ...,
) -> ToolExecuteResponse:
    """Execute a tool by name and return the result."""
    # Validate tool exists
    if _api_registry.get_tool(tool_name) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Tool '{tool_name}' not found. "
                f"Available tools: {_api_registry.list_tool_names()}"
            ),
        )

    params = dict(body.params)

    # If session_id is provided, inject document chunks for chunk-dependent tools
    _CHUNK_TOOLS = {"extract_field"}
    if body.session_id and tool_name in _CHUNK_TOOLS:
        docs = await session_store.get(body.session_id)
        if docs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{body.session_id}' not found.",
            )
        # Inject serialised chunks into params
        if "chunks" not in params:
            params["chunks"] = [d.model_dump() for d in docs]

    try:
        result = await _api_registry.execute(tool_name, params)
        return ToolExecuteResponse(
            tool_name=tool_name,
            success=result.success,
            data=result.data,
            error=result.error,
            execution_time_ms=result.execution_time_ms,
        )
    except Exception as exc:
        logger.error("Tool API execution failed for '%s': %s", tool_name, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tool execution error: {exc}",
        )
