"""
DrugInteractionTool

Uses Gemini to screen a list of medications for clinically significant drug
interactions.  This is a mock/AI-based tool — it does NOT call an external
pharmacology database.  Every result carries a mandatory disclaimer.

MAJOR interactions are flagged in the returned data with `major_interactions`
so the agent loop can automatically trigger EscalationTool for each one.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import google.generativeai as genai

from backend.agent.tools.base import BaseTool, ToolCallResult
from backend.agent.resilience import GeminiCallHandler
from backend.config import GEMINI_API_KEY, MODEL_NAME
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

logger = logging.getLogger(__name__)

# Disclaimer appended to every interaction check result
_DISCLAIMER = (
    "Drug interaction check is based on AI knowledge and is not a substitute "
    "for clinical pharmacist review."
)

_SYSTEM_INSTRUCTION = (
    "You are a clinical pharmacology assistant. "
    "You have knowledge of common drug interactions. "
    "This is for a DRAFT clinical document — always flag uncertainty. "
    "Never invent interactions. Only report well-established pharmacological facts. "
    "Always respond with valid JSON."
)

_PROMPT_TEMPLATE = (
    "Check these medications for significant interactions: {med_list}\n\n"
    "Return a JSON array of interactions found:\n"
    '[{{\n'
    '  "drug_a": str,\n'
    '  "drug_b": str,\n'
    '  "severity": "MAJOR|MODERATE|MINOR",\n'
    '  "mechanism": str,\n'
    '  "clinical_effect": str,\n'
    '  "management_recommendation": str\n'
    '}}]\n\n'
    "If no significant interactions found, return [].\n"
    "Base this only on well-established pharmacological knowledge."
)


class DrugInteractionTool(BaseTool):
    """
    Screen a list of medications for clinically significant drug interactions.

    Parameters schema:
      medications: list[str]  – drug names (as written in the discharge summary)

    Returns:
      interactions: list of interaction objects
      major_interactions: subset with severity == "MAJOR" (used for auto-escalation)
      disclaimer: mandatory AI-limitation notice
    """

    name = "drug_interaction_check"
    description = (
        "Check a list of medications for known drug interactions. "
        "Call this when you have a complete medication list."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "medications": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of drug names to screen for interactions",
                "minItems": 2,
            }
        },
        "required": ["medications"],
    }

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set.")
        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=_SYSTEM_INSTRUCTION,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        self._gemini = GeminiCallHandler(model=self._model)

    async def execute(
        self,
        params: dict[str, Any],
        tracer: Optional["AgentTracer"] = None,
    ) -> ToolCallResult:
        start = time.monotonic()
        medications: list[str] = params.get("medications", [])

        if len(medications) < 2:
            return ToolCallResult(
                success=True,
                data={"interactions": [], "major_interactions": [], "disclaimer": _DISCLAIMER},
                tool_name=self.name,
                execution_time_ms=0.0,
            )

        med_list = ", ".join(medications)
        prompt = _PROMPT_TEMPLATE.format(med_list=med_list)

        gem_result = await self._gemini.call(
            prompt=prompt,
            operation_name="drug_interaction_check",
            fallback_response={"interactions": []},
        )
        elapsed = (time.monotonic() - start) * 1000

        if not gem_result.success:
            return ToolCallResult(
                success=False,
                error=gem_result.error or "Gemini call failed",
                tool_name=self.name,
                execution_time_ms=elapsed,
            )

        data = gem_result.data
        # Normalise: may be wrapped in an object
        if isinstance(data, dict):
            data = data.get("interactions") or data.get("items") or []

        interactions: list[dict] = [
            item for item in data
            if isinstance(item, dict) and item.get("drug_a") and item.get("drug_b")
        ]
        major = [i for i in interactions if i.get("severity") == "MAJOR"]

        logger.info(
            "DrugInteractionTool: %d medication(s) → %d interaction(s) (%d MAJOR) in %.0fms",
            len(medications), len(interactions), len(major), elapsed,
        )

        result = ToolCallResult(
            success=True,
            data={
                "interactions": interactions,
                "major_interactions": major,
                "medications_checked": medications,
                "disclaimer": _DISCLAIMER,
            },
            tool_name=self.name,
            execution_time_ms=elapsed,
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            tracer.log_step(
                iteration=0,
                step_type=StepType.TOOL_CALL,
                reasoning=f"Drug interaction check for {len(medications)} medication(s)",
                action_chosen=f"drug_interaction_check({', '.join(medications[:5])})",
                inputs={"medications": medications},
                result={
                    "interactions_found": len(interactions),
                    "major": len(major),
                    "success": True,
                },
                next_decision="MAJOR interactions will trigger escalation" if major else "",
                duration_ms=int(elapsed),
                flags_raised=[f"MAJOR interaction: {i.get('drug_a')} + {i.get('drug_b')}" for i in major],
                severity="ERROR" if major else "INFO",
            )

        return result
