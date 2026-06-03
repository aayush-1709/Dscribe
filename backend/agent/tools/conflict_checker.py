"""
ConflictCheckerTool

Wraps ConflictDetector._compare_field_across_docs for use as an agent-callable
tool.  Lets the agent request a targeted conflict check for a specific field
without running the full five-type scan.

Parameters schema:
  field_name : str             – the clinical field being compared
  values     : list[dict]      – each with "source" and "value" keys
    e.g. [{"source": "admission_note", "value": "03/02/2026"},
          {"source": "discharge_summary", "value": "04/02/2026"}]
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Optional

from backend.agent.conflict_detector import ConflictDetector
from backend.agent.tools.base import BaseTool, ToolCallResult

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

logger = logging.getLogger(__name__)


class ConflictCheckerTool(BaseTool):
    """
    Check if two or more values for the same clinical field conflict.

    Thin wrapper around ConflictDetector._compare_field_across_docs, which uses
    Gemini to determine if the values "cannot both be true simultaneously".
    """

    name = "check_conflict"
    description = (
        "Check if two values for the same clinical field conflict with each other. "
        "Use when the same field appears with different values in different documents."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "field_name": {
                "type": "string",
                "description": "The clinical field being compared (e.g. 'admission_date')",
            },
            "values": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "value": {"type": "string"},
                        "context_quote": {"type": "string"},
                    },
                    "required": ["source", "value"],
                },
                "description": "List of (source, value) pairs to compare",
                "minItems": 2,
            },
        },
        "required": ["field_name", "values"],
    }

    def __init__(self) -> None:
        self._detector = ConflictDetector()

    async def execute(
        self,
        params: dict[str, Any],
        tracer: Optional["AgentTracer"] = None,
    ) -> ToolCallResult:
        start = time.monotonic()
        field_name: str = params.get("field_name", "")
        value_list: list[dict] = params.get("values", [])

        if not field_name or len(value_list) < 2:
            return ToolCallResult(
                success=False,
                error="field_name and at least 2 values are required",
                tool_name=self.name,
            )

        doc_extractions = [(v["source"], v["value"]) for v in value_list if v.get("value")]
        context_quotes = {
            v["source"]: v.get("context_quote", "") for v in value_list
        }

        try:
            conflict = await self._detector._compare_field_across_docs(
                field_name,
                doc_extractions,
                context_quotes=context_quotes,
            )

            elapsed = (time.monotonic() - start) * 1000

            if conflict is None:
                logger.debug(
                    "ConflictCheckerTool: no conflict in field '%s'", field_name
                )
                result = ToolCallResult(
                    success=True,
                    data={"field_name": field_name, "conflict_detected": False},
                    tool_name=self.name,
                    execution_time_ms=elapsed,
                )
            else:
                logger.info(
                    "ConflictCheckerTool: CONFLICT in '%s' severity=%s",
                    field_name,
                    conflict.severity,
                )
                result = ToolCallResult(
                    success=True,
                    data={
                        "field_name": field_name,
                        "conflict_detected": True,
                        "conflict": conflict.model_dump(),
                        "flag_message": conflict.flag_message,
                        "requires_escalation": conflict.severity == "HIGH",
                    },
                    tool_name=self.name,
                    execution_time_ms=elapsed,
                )

            if tracer is not None:
                from backend.agent.tracer import StepType
                conflict_detected = conflict is not None
                tracer.log_step(
                    iteration=0,
                    step_type=StepType.CONFLICT_CHECK,
                    reasoning=f"Conflict check for field '{field_name}'",
                    action_chosen=f"check_conflict({field_name})",
                    inputs={"field_name": field_name, "values_count": len(doc_extractions)},
                    result={"conflict_detected": conflict_detected, "severity": conflict.severity if conflict else None},
                    next_decision="Escalation required" if (conflict and conflict.severity == "HIGH") else "",
                    duration_ms=int(elapsed),
                    flags_raised=[conflict.flag_message[:80]] if conflict else [],
                    severity="WARNING" if conflict_detected else "INFO",
                )

            return result

        except Exception as exc:
            elapsed = (time.monotonic() - start) * 1000
            logger.error("ConflictCheckerTool failed for '%s': %s", field_name, exc)
            if tracer is not None:
                from backend.agent.tracer import StepType
                tracer.log_step(
                    iteration=0,
                    step_type=StepType.CONFLICT_CHECK,
                    reasoning=f"Conflict check for field '{field_name}' failed",
                    action_chosen=f"check_conflict({field_name})",
                    inputs={"field_name": field_name},
                    result={"error": str(exc)},
                    next_decision="",
                    duration_ms=int(elapsed),
                    severity="ERROR",
                )
            return ToolCallResult(
                success=False,
                error=str(exc),
                tool_name=self.name,
                execution_time_ms=elapsed,
            )
