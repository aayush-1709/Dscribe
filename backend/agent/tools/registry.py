"""
ToolRegistry – central catalogue of all agent-callable tools.

The registry:
  • Holds one instance of every tool.
  • Exposes TOOL_DESCRIPTIONS (sent to Gemini in every tool-decision prompt).
  • Provides execute(name, params) for the agent loop.
  • Provides get_schemas() for the /api/tools GET endpoint.

Adding a new tool
─────────────────
1. Create a subclass of BaseTool in this package.
2. Import it here and add an entry to _REGISTRY_MAP.
That is all — the registry wires everything else automatically.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

from backend.agent.tools.base import BaseTool, ToolCallResult
from backend.agent.tools.drug_interaction import DrugInteractionTool
from backend.agent.tools.escalation import EscalationTool
from backend.agent.tools.field_extractor import FieldExtractorTool
from backend.agent.tools.conflict_checker import ConflictCheckerTool
from backend.agent.resilience import ToolExecutionGuard

logger = logging.getLogger(__name__)

# ── Tool descriptions as sent verbatim to Gemini ────────────────────────────
# These are the strings that inform the LLM about what each tool does so it can
# decide whether and when to call one.

TOOL_DESCRIPTIONS: dict[str, str] = {
    "drug_interaction_check": (
        "Check a list of medications for known drug interactions. "
        "Call this when you have a complete medication list."
    ),
    "escalate_for_review": (
        "Flag a clinical concern for mandatory clinician review. "
        "Call this for conflicts, missing critical data, or safety concerns."
    ),
    "extract_field": (
        "Extract a specific clinical field from target document types. "
        "Use when a required field is missing or needs re-verification."
    ),
    "check_conflict": (
        "Check if two values for the same clinical field conflict with each other."
    ),
}


def _build_registry() -> dict[str, BaseTool]:
    """Instantiate all tools, catching individual failures gracefully."""
    instances: dict[str, BaseTool] = {}
    tool_classes = [
        DrugInteractionTool,
        EscalationTool,
        FieldExtractorTool,
        ConflictCheckerTool,
    ]
    for cls in tool_classes:
        try:
            tool = cls()
            instances[tool.name] = tool
            logger.debug("Tool registered: %s", tool.name)
        except Exception as exc:
            logger.error("Failed to instantiate tool %s: %s", cls.__name__, exc)
    return instances


class ToolRegistry:
    """
    Central registry for all agent-callable tools.

    One instance is created per AgentLoop.  Calling `execute` is the only
    way the loop should interact with tools — never call tool methods directly.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = _build_registry()
        self._guard = ToolExecutionGuard()
        logger.info(
            "ToolRegistry initialised with %d tool(s): %s",
            len(self._tools),
            list(self._tools.keys()),
        )

    # ── Queries ───────────────────────────────────────────────────────────────

    def list_tool_names(self) -> list[str]:
        """Return sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Return the tool with the given name, or None if not found."""
        return self._tools.get(name)

    def get_descriptions(self) -> dict[str, str]:
        """Return the TOOL_DESCRIPTIONS dict for inclusion in Gemini prompts."""
        return {k: v for k, v in TOOL_DESCRIPTIONS.items() if k in self._tools}

    def get_schemas(self) -> dict[str, dict[str, Any]]:
        """Return full schema dict keyed by tool name (for /api/tools)."""
        return {name: tool.to_schema_dict() for name, tool in self._tools.items()}

    # ── Execution ─────────────────────────────────────────────────────────────

    async def execute(
        self,
        name: str,
        params: dict[str, Any],
        trace: Optional[list[dict[str, Any]]] = None,
        tracer: Optional["AgentTracer"] = None,
    ) -> ToolCallResult:
        """
        Execute a tool by name through ToolExecutionGuard.

        The guard validates params, enforces a timeout, and catches all exceptions.
        Returns a failure ToolCallResult if the tool does not exist or fails.
        `tracer` is forwarded to tool.execute() for per-tool observability.
        """
        tool = self._tools.get(name)
        if tool is None:
            logger.warning("ToolRegistry.execute: unknown tool '%s'", name)
            return ToolCallResult(
                success=False,
                error=f"Unknown tool: '{name}'. Available: {self.list_tool_names()}",
                tool_name=name,
            )
        logger.debug("ToolRegistry: executing '%s' with params=%s", name, list(params.keys()))
        safe_result = await self._guard.safe_execute(tool, params, trace, tracer=tracer)
        # Convert SafeToolResult → ToolCallResult for backward compat
        return ToolCallResult(
            success=safe_result.success,
            data=safe_result.data,
            error=safe_result.error or safe_result.validation_error,
            tool_name=name,
        )
