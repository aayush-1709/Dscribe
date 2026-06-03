"""
FieldExtractorTool

Targeted extraction of a single clinical field from specified document types.

The agent calls this when it wants to re-extract or verify a specific field
against a subset of documents — for example after a conflict is detected or
when a required field is missing.

Uses the same strict no-fabrication system prompt as the main extraction loop.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

import google.generativeai as genai

from backend.agent.tools.base import BaseTool, ToolCallResult
from backend.agent.resilience import GeminiCallHandler, CLINICAL_EXTRACTION_FALLBACK
from backend.config import GEMINI_API_KEY, MODEL_NAME

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are a clinical data extraction assistant. "
    "Extract ONLY what is explicitly written in the provided source documents. "
    "NEVER invent, infer, or guess clinical values. "
    "If the requested field is not explicitly present, return null for its value. "
    "Always respond with valid JSON."
)

_PROMPT_TEMPLATE = (
    "Extract the field '{field_name}' from the following clinical document excerpts.\n\n"
    "Documents:\n{context}\n\n"
    "Return JSON:\n"
    '{{\n'
    '  "field_name": "{field_name}",\n'
    '  "extracted_value": <string or null>,\n'
    '  "source_document": <string>,\n'
    '  "source_quote": <exact quote or null>,\n'
    '  "confidence": <0.0-1.0>\n'
    '}}\n\n'
    "If the field is not explicitly stated in any document, "
    'set extracted_value to null and confidence to 0.0. '
    "NEVER guess."
)


class FieldExtractorTool(BaseTool):
    """
    Extract a specific clinical field from target document types.

    Parameters schema:
      field_name       : str    – name of the clinical field to extract
      target_doc_types : list[str] – doc_type filters (e.g. ["admission_note"])
      chunks           : list[dict] – ExtractedDocument dicts from the session
    """

    name = "extract_field"
    description = (
        "Extract a specific clinical field from target document types. "
        "Use when a required field is missing or needs re-verification."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "field_name": {
                "type": "string",
                "description": "The clinical field to extract (e.g. 'admission_date')",
            },
            "target_doc_types": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Document types to search (empty = search all)",
            },
            "chunks": {
                "type": "array",
                "items": {"type": "object"},
                "description": "List of ExtractedDocument dicts from the session",
            },
        },
        "required": ["field_name"],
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
        field_name: str = params.get("field_name", "")
        target_doc_types: list[str] = params.get("target_doc_types") or []
        chunks: list[dict] = params.get("chunks") or []

        if not field_name:
            return ToolCallResult(
                success=False,
                error="field_name parameter is required",
                tool_name=self.name,
            )

        if not chunks:
            return ToolCallResult(
                success=False,
                error="No document chunks provided for extraction",
                tool_name=self.name,
            )

        # Filter by doc type if specified
        filtered = self._filter_chunks(chunks, target_doc_types)
        if not filtered:
            filtered = chunks  # fall back to all

        context = self._build_context(filtered)
        # Escape braces in context for safe format insertion
        context_escaped = context.replace("{", "{{").replace("}", "}}")
        prompt = _PROMPT_TEMPLATE.replace("{context}", context_escaped).format(
            field_name=field_name
        )

        gem_result = await self._gemini.call(
            prompt=prompt,
            operation_name=f"extract_field:{field_name}",
            fallback_response=CLINICAL_EXTRACTION_FALLBACK,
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
        extracted_value = data.get("extracted_value")
        logger.info(
            "FieldExtractorTool: field='%s' → '%s' (confidence=%.2f) in %.0fms",
            field_name,
            str(extracted_value)[:60] if extracted_value else "null",
            float(data.get("confidence", 0)),
            elapsed,
        )

        result = ToolCallResult(
            success=True,
            data={
                "field_name": field_name,
                "extracted_value": extracted_value,
                "source_document": data.get("source_document"),
                "source_quote": data.get("source_quote"),
                "confidence": float(data.get("confidence", 0.0)),
            },
            tool_name=self.name,
            execution_time_ms=elapsed,
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            tracer.log_step(
                iteration=0,
                step_type=StepType.EXTRACT,
                reasoning=f"Targeted extraction of field '{field_name}'",
                action_chosen=f"extract_field({field_name}, {target_doc_types})",
                inputs={"field_name": field_name, "target_doc_types": target_doc_types, "chunks_count": len(chunks)},
                result={"extracted_value": str(extracted_value)[:200] if extracted_value else None, "confidence": float(data.get("confidence", 0.0))},
                next_decision="",
                duration_ms=int(elapsed),
            )

        return result

    @staticmethod
    def _filter_chunks(
        chunks: list[dict], target_types: list[str]
    ) -> list[dict]:
        if not target_types:
            return chunks
        types_lower = {t.lower() for t in target_types}
        return [
            c for c in chunks
            if any(t in (c.get("doc_type", "")).lower() for t in types_lower)
        ]

    @staticmethod
    def _build_context(chunks: list[dict], max_chars: int = 6000) -> str:
        parts: list[str] = []
        total = 0
        for c in chunks:
            label = f"[{c.get('doc_type', 'UNKNOWN').upper()}]"
            body = str(c.get("content", ""))[:1500]
            if total + len(label) + len(body) > max_chars:
                break
            parts.append(f"{label}\n{body}")
            total += len(label) + len(body) + 2
        return "\n\n".join(parts)
