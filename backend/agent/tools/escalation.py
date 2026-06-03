"""
EscalationTool

Creates a typed ClinicalFlag for a safety concern and returns it in the result
data so the agent loop can:
  1. Append the flag message to AgentState.flags
  2. Append the ClinicalFlag object to AgentState.structured_flags
  3. Emit an escalation trace entry

The tool itself is stateless — it builds the flag and returns it; the loop is
responsible for applying side effects to the shared state.

Parameters
──────────
  reason   : Short description of the clinical concern.
  severity : "HIGH" | "MEDIUM" | "LOW"  (mapped to ClinicalFlag severity)
  field    : Which discharge summary field this concerns.
  details  : Extended description or quotes.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal, Optional

from backend.agent.tools.base import BaseTool, ToolCallResult

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

logger = logging.getLogger(__name__)

_SEVERITY_MAP: dict[str, Literal["critical", "warning", "info"]] = {
    "HIGH": "critical",
    "MEDIUM": "warning",
    "LOW": "info",
    "REVIEW_REQUIRED": "critical",
    "CRITICAL": "critical",
    "WARNING": "warning",
    "INFO": "info",
}


class EscalationTool(BaseTool):
    """
    Flag a clinical concern for mandatory clinician review.

    Returns a `clinical_flag` dict in the result data.  The loop checks for
    this key and adds it to AgentState before continuing execution.

    Logging
    ───────
    Every escalation is logged at WARNING level with a human-readable trace
    message:  "ESCALATION: {reason} — field {field} flagged for clinician review"
    """

    name = "escalate_for_review"
    description = (
        "Flag a clinical concern for mandatory clinician review. "
        "Call this for conflicts, missing critical data, or safety concerns."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Short description of the clinical concern",
            },
            "severity": {
                "type": "string",
                "enum": ["HIGH", "MEDIUM", "LOW"],
                "description": "Escalation severity level",
            },
            "field": {
                "type": "string",
                "description": "Discharge summary field this concerns",
            },
            "details": {
                "type": "string",
                "description": "Extended description, evidence quotes, or context",
            },
        },
        "required": ["reason", "severity", "field"],
    }

    async def execute(
        self,
        params: dict[str, Any],
        tracer: Optional["AgentTracer"] = None,
    ) -> ToolCallResult:
        start = time.monotonic()
        reason = params.get("reason", "Clinical concern")
        severity_raw = str(params.get("severity", "MEDIUM")).upper()
        field = params.get("field", "unknown")
        details = params.get("details", "")

        flag_id = str(uuid.uuid4())
        clinical_severity = _SEVERITY_MAP.get(severity_raw, "warning")

        # Build the flag message in the standard format
        flag_message = (
            f"ESCALATION: {reason} — field '{field}' flagged for clinician review. "
            f"{details}".strip()
        )

        # Structured ClinicalFlag dict (matches ClinicalFlag model in state.py)
        clinical_flag = {
            "flag_id": flag_id,
            "flag_type": "escalation",
            "severity": clinical_severity,
            "description": flag_message,
            "details": {
                "reason": reason,
                "field": field,
                "details": details,
                "severity_input": severity_raw,
            },
        }

        elapsed = (time.monotonic() - start) * 1000

        # Log at WARNING so it appears in every observability tool
        logger.warning(
            "ESCALATION: %s — field '%s' flagged for clinician review (flag_id=%s)",
            reason,
            field,
            flag_id,
        )

        result = ToolCallResult(
            success=True,
            data={
                "flag_id": flag_id,
                "flag_message": flag_message,
                "clinical_flag": clinical_flag,   # loop picks this up
                "field": field,
                "severity": clinical_severity,
                "trace_message": (
                    f"ESCALATION: {reason} — field {field} flagged for clinician review"
                ),
            },
            tool_name=self.name,
            execution_time_ms=elapsed,
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            tracer.log_step(
                iteration=0,
                step_type=StepType.ESCALATION,
                reasoning=f"Escalation triggered: {reason}",
                action_chosen=f"escalate_for_review(field={field}, severity={severity_raw})",
                inputs={"reason": reason, "field": field, "severity": severity_raw, "details": details[:200]},
                result={"flag_id": flag_id, "severity": clinical_severity, "success": True},
                next_decision=f"Field '{field}' marked for mandatory clinician review",
                duration_ms=int(elapsed),
                flags_raised=[flag_message[:80]],
                severity="WARNING" if clinical_severity == "warning" else "CRITICAL",
            )

        return result
