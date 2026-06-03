"""
Base types for the agent tool system.

Every tool the agent can call inherits from BaseTool and produces a
ToolCallResult.

Naming note
───────────
`ToolCallResult` is deliberately distinct from `agent.state.ToolResult`, which
represents the output of executing a full PlanStep inside the agent loop.
ToolCallResult is the lightweight output of a single tool invocation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer


class ToolCallResult(BaseModel):
    """
    Output of a single tool invocation.

    `data` may contain arbitrary key-value pairs depending on which tool was
    called.  The agent loop inspects well-known keys (e.g. `clinical_flag`,
    `interactions`) to apply side-effects to agent state.
    """

    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    tool_name: str


class BaseTool(ABC):
    """
    Abstract base class for all agent-callable tools.

    Subclasses must define three class-level attributes and override `execute`.

    Attributes
    ──────────
    name              : snake_case identifier sent to Gemini in the tool list.
    description       : One-sentence description sent to Gemini.
    parameters_schema : JSON Schema object describing the tool's input.
    """

    # Subclasses override these at the class level
    name: str = ""
    description: str = ""
    parameters_schema: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Enforce that every concrete subclass declares name and description."""
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", None):
            # Only check concrete (non-abstract) subclasses
            if not cls.name:
                raise TypeError(f"{cls.__name__} must define a non-empty 'name' class attribute")
            if not cls.description:
                raise TypeError(
                    f"{cls.__name__} must define a non-empty 'description' class attribute"
                )

    @abstractmethod
    async def execute(
        self,
        params: dict[str, Any],
        tracer: Optional["AgentTracer"] = None,
    ) -> ToolCallResult:
        """
        Execute the tool with the given parameters.

        Parameters are pre-validated by the caller against `parameters_schema`
        (best-effort; tools should handle missing/extra keys gracefully).

        `tracer` is optional; when provided the tool should log its execution
        via tracer.log_step() for full observability.

        Must never raise — return ToolCallResult(success=False, error=...) instead.
        """
        ...

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialise the tool's full schema for API responses."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }
