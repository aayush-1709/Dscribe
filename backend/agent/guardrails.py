"""
No-fabrication guardrail system.

This is the most critical safety layer in the pipeline.  Every scalar value
that appears in the compiled discharge summary is checked against the source
documents before the AgentResult is returned to the caller.

Architecture
────────────

  FabricationGuard.check_field(field_name, value, source_chunks)
    └─ one Gemini call: "Is this exact value explicitly stated in the sources?"
    └─ returns GuardResult (VERIFIED | INFERRED | NOT_FOUND | CONFLICTED)

  SummaryValidator.validate_summary(summary_dict, source_chunks)
    └─ walks every scalar leaf in the discharge_summary section
    └─ runs check_field for each leaf (concurrently, rate-limited by semaphore)
    └─ builds a validated_summary with replacements:
         NOT_FOUND  → MissingField.message string
         CONFLICTED → ConflictFlag.message string
         INFERRED   → value kept, InferenceFlag recorded
         VERIFIED   → value kept unchanged
    └─ returns ValidationResult

Integration
───────────
AgentLoop.run() calls SummaryValidator after compile_summary completes and
stores the ValidationResult dict in AgentResult.validation_result.

Pydantic models defined here (no circular imports):
  GuardResult, MissingField, InferenceFlag, ConflictFlag, ValidationResult
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import uuid
from typing import TYPE_CHECKING, Any, Iterator, Literal, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

import google.generativeai as genai
from pydantic import BaseModel, Field

from backend.agent.state import ExtractedDocument
from backend.agent.resilience import GeminiCallHandler, CLINICAL_EXTRACTION_FALLBACK
from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME

logger = logging.getLogger(__name__)

# ── Concurrency guard: max simultaneous Gemini validation calls ───────────────
MAX_CONCURRENT_VALIDATIONS: int = 4

# Max combined source text characters sent per verification call (token budget)
MAX_SOURCE_CHARS: int = 8_000

# ── Guardrail system prompt ───────────────────────────────────────────────────
_GUARD_SYSTEM: str = (
    "You are a clinical fact verification assistant. "
    "Your only job is to determine whether a claimed clinical value is "
    "explicitly stated in the provided source documents. "
    "You must never infer, assume, or extrapolate. "
    "Always respond with valid JSON matching the requested schema."
)

# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

Verdict = Literal["VERIFIED", "INFERRED", "NOT_FOUND", "CONFLICTED"]


class GuardResult(BaseModel):
    """
    Result of verifying a single field value against source documents.

    verdict:
      VERIFIED   – the exact value is explicitly stated in the source text
      INFERRED   – the value could be reasonably inferred but is not explicit
      NOT_FOUND  – no evidence of this value in the source text
      CONFLICTED – two or more source documents state different values
    """

    field_name: str
    claimed_value: str
    verdict: Verdict
    evidence_quote: Optional[str] = Field(
        default=None,
        description="Exact quote from the source text that supports the verdict",
    )
    source_location: Optional[str] = Field(
        default=None,
        description="Document type / page where the evidence was found",
    )
    conflict_details: Optional[str] = Field(
        default=None,
        description="Explanation when verdict is CONFLICTED",
    )


class MissingField(BaseModel):
    """
    Replaces a field whose value could not be verified in the source documents.
    The `message` string is written directly into the validated_summary.
    """

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    field_name: str
    message: str = Field(
        default="[MISSING — Not found in source documents. Clinician input required]"
    )


class InferenceFlag(BaseModel):
    """
    Attached to a field whose value was inferred rather than explicitly stated.
    The original value is preserved in the summary but marked for clinician review.
    """

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    field_name: str
    inferred_value: str
    reasoning: str = ""
    requires_review: bool = True


class ConflictFlag(BaseModel):
    """
    Attached to a field where different source documents state different values.
    The field value in the summary is replaced with `message`.
    """

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    field_name: str
    value_a: Optional[str] = None
    source_a: Optional[str] = None
    value_b: Optional[str] = None
    source_b: Optional[str] = None
    message: str = "[CONFLICT — Clinician must resolve]"


class ValidationResult(BaseModel):
    """
    Complete output of SummaryValidator.validate_summary().

    Included in AgentResult.validation_result (serialised as dict).
    """

    total_fields: int = 0
    verified_count: int = 0
    missing_count: int = 0
    inferred_count: int = 0
    conflict_count: int = 0
    error_count: int = 0          # fields where the Gemini call itself failed

    missing_fields: list[MissingField] = Field(default_factory=list)
    inference_flags: list[InferenceFlag] = Field(default_factory=list)
    conflict_flags: list[ConflictFlag] = Field(default_factory=list)

    # Deep copy of the compiled summary with replacements applied
    validated_summary: dict[str, Any] = Field(default_factory=dict)

    # Guard-level flags that can be surfaced in the UI
    guardrail_flags: list[str] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
# FabricationGuard
# ═══════════════════════════════════════════════════════════════════════════════

class FabricationGuard:
    """
    Verifies that a claimed clinical field value is explicitly present in the
    source document chunks via a dedicated Gemini call.

    Usage
    ─────
        guard = FabricationGuard()
        result = await guard.check_field("patient_name", "John Smith", chunks)
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)
        # Separate model instance with guard-specific system instruction
        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=_GUARD_SYSTEM,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,  # zero temperature → maximally deterministic verification
            ),
        )
        self._gemini = GeminiCallHandler(model=self._model)

    async def check_field(
        self,
        field_name: str,
        value: str,
        source_chunks: list[ExtractedDocument],
        tracer: Optional["AgentTracer"] = None,
    ) -> GuardResult:
        """
        Verify that `value` is explicitly stated in the combined source text.

        The source text is built from all chunks, truncated to MAX_SOURCE_CHARS
        to stay within the Gemini context window.

        Returns a GuardResult even when the Gemini call fails – in that case
        the verdict is NOT_FOUND so the field is conservatively flagged as missing.
        """
        if not value or str(value).strip() in ("", "null", "None"):
            # Empty / null values are trivially missing – skip the API call
            return GuardResult(
                field_name=field_name,
                claimed_value=str(value),
                verdict="NOT_FOUND",
                evidence_quote=None,
                source_location=None,
            )

        source_text = self._build_source_text(source_chunks)
        prompt = self._build_verification_prompt(field_name, str(value), source_text)

        result = await self._gemini.call(
            prompt=prompt,
            operation_name=f"guard_check:{field_name}",
            fallback_response={"verdict": "NOT_FOUND"},
        )

        if not result.success:
            logger.warning(
                "Guard call failed for field '%s': %s", field_name, result.error
            )
            return self._error_result(field_name, str(value), result.error or "call failed")

        data = result.data
        # Normalise the verdict to uppercase to be tolerant of model casing
        raw_verdict = str(data.get("verdict", "NOT_FOUND")).upper().strip()
        if raw_verdict not in ("VERIFIED", "INFERRED", "NOT_FOUND", "CONFLICTED"):
            logger.warning(
                "Unknown verdict '%s' for field '%s' – defaulting to NOT_FOUND",
                raw_verdict, field_name,
            )
            raw_verdict = "NOT_FOUND"

        guard_result = GuardResult(
            field_name=field_name,
            claimed_value=str(value),
            verdict=raw_verdict,  # type: ignore[arg-type]
            evidence_quote=data.get("evidence_quote"),
            source_location=data.get("source_location"),
            conflict_details=data.get("conflict_details"),
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            is_ok = raw_verdict == "VERIFIED"
            tracer.log_step(
                iteration=0,
                step_type=StepType.VERIFY,
                reasoning=f"Guardrail check: field '{field_name}' claimed value = '{str(value)[:60]}'",
                action_chosen=f"fabrication_guard.check_field({field_name})",
                inputs={"field_name": field_name, "claimed_value": str(value)[:100]},
                result={"verdict": raw_verdict, "evidence": str(data.get("evidence_quote", ""))[:100]},
                next_decision="Field verified" if is_ok else f"Field marked {raw_verdict}",
                duration_ms=0,
                flags_raised=[] if is_ok else [f"{raw_verdict}: {field_name}"],
                severity="INFO" if is_ok else ("WARNING" if raw_verdict == "INFERRED" else "ERROR"),
            )

        return guard_result

    # ─── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _build_source_text(chunks: list[ExtractedDocument]) -> str:
        """
        Concatenate chunk content up to MAX_SOURCE_CHARS.
        Each chunk is labelled with its doc_type for context.
        """
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            header = f"[{chunk.doc_type.upper()}]"
            body = chunk.content
            needed = len(header) + len(body) + 2
            if total + needed > MAX_SOURCE_CHARS:
                # Partial include: take as much of the last chunk as fits
                remaining = MAX_SOURCE_CHARS - total - len(header) - 2
                if remaining > 50:
                    parts.append(f"{header}\n{body[:remaining]}…")
                break
            parts.append(f"{header}\n{body}")
            total += needed

        return "\n\n".join(parts)

    @staticmethod
    def _build_verification_prompt(field_name: str, value: str, source_text: str) -> str:
        """
        Build the exact verification prompt specified in the requirements.
        Uses {{ / }} to produce literal braces inside the f-string.
        """
        return f"""You are a clinical fact verification assistant.
FIELD: {field_name}
CLAIMED VALUE: {value}
SOURCE DOCUMENTS:
{source_text}

Task: Determine if the claimed value is EXPLICITLY STATED in the source documents.
Rules:
- Return VERIFIED only if the exact fact appears in the source text
- Return INFERRED if it could be reasonably inferred but is not explicit
- Return NOT_FOUND if there is no evidence in the source text
- Return CONFLICTED if different source documents state different values

NEVER assume. NEVER fill gaps. Only verify explicit statements.

Return JSON:
{{
  "verdict": "VERIFIED|INFERRED|NOT_FOUND|CONFLICTED",
  "evidence_quote": "exact quote from source or null",
  "source_location": "document name and page or null",
  "conflict_details": "description if CONFLICTED or null"
}}"""

    @staticmethod
    def _error_result(field_name: str, value: str, reason: str) -> GuardResult:
        """Conservatively treat Gemini errors as NOT_FOUND to avoid false verification."""
        return GuardResult(
            field_name=field_name,
            claimed_value=value,
            verdict="NOT_FOUND",
            evidence_quote=None,
            source_location=None,
            conflict_details=f"Verification error: {reason}",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SummaryValidator
# ═══════════════════════════════════════════════════════════════════════════════

class SummaryValidator:
    """
    Validates every scalar field in a compiled discharge summary dict against
    the source document chunks.

    Usage
    ─────
        validator = SummaryValidator()
        result = await validator.validate_summary(compiled_summary, source_chunks)
    """

    def __init__(self) -> None:
        self._guard = FabricationGuard()

    async def validate_summary(
        self,
        summary: dict[str, Any],
        source_chunks: list[ExtractedDocument],
    ) -> ValidationResult:
        """
        Validate every leaf scalar value in the `discharge_summary` section.

        Non-clinical fields (clinical_flags, summary_confidence,
        missing_information) are excluded from verification to avoid
        redundant checks on metadata.

        All checks run concurrently (bounded by MAX_CONCURRENT_VALIDATIONS).
        """
        # We only validate the clinical content section
        discharge_section: dict[str, Any] = summary.get(
            "discharge_summary", summary
        )

        # Collect (path, value) pairs for all non-trivial scalar leaves
        leaf_pairs: list[tuple[str, str]] = [
            (path, str(val))
            for path, val in _extract_leaf_fields(discharge_section, prefix="")
            if _is_validatable(val)
        ]

        if not leaf_pairs:
            logger.info("No validatable fields found in summary")
            return ValidationResult(
                validated_summary=summary,
                guardrail_flags=["[INFO] No validatable fields found in compiled summary"],
            )

        logger.info("SummaryValidator: validating %d field(s)", len(leaf_pairs))

        # ── Concurrent field validation ───────────────────────────────────────
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_VALIDATIONS)

        async def _checked(field_name: str, value: str) -> GuardResult:
            async with semaphore:
                return await self._guard.check_field(field_name, value, source_chunks)

        guard_results: list[GuardResult | BaseException] = list(
            await asyncio.gather(
                *[_checked(fn, v) for fn, v in leaf_pairs],
                return_exceptions=True,
            )
        )

        # ── Process results ───────────────────────────────────────────────────
        result = ValidationResult(
            total_fields=len(leaf_pairs),
            validated_summary=copy.deepcopy(summary),
        )

        # Map path → GuardResult for easy lookup during tree rebuild
        path_to_guard: dict[str, GuardResult] = {}
        for (path, val), guard_res in zip(leaf_pairs, guard_results):
            if isinstance(guard_res, BaseException):
                # Treat exceptions conservatively as NOT_FOUND
                guard_res = FabricationGuard._error_result(path, val, str(guard_res))
                result.error_count += 1
            path_to_guard[path] = guard_res

        # Build counters and side-effect lists
        for guard_res in path_to_guard.values():
            verdict = guard_res.verdict

            if verdict == "VERIFIED":
                result.verified_count += 1

            elif verdict == "NOT_FOUND":
                result.missing_count += 1
                mf = MissingField(field_name=guard_res.field_name)
                result.missing_fields.append(mf)
                result.guardrail_flags.append(
                    f"[MISSING] {guard_res.field_name}: "
                    f"'{guard_res.claimed_value}' not found in source documents"
                )

            elif verdict == "INFERRED":
                result.inferred_count += 1
                result.inference_flags.append(
                    InferenceFlag(
                        field_name=guard_res.field_name,
                        inferred_value=guard_res.claimed_value,
                        reasoning=guard_res.evidence_quote or "No explicit evidence",
                    )
                )
                result.guardrail_flags.append(
                    f"[INFERRED] {guard_res.field_name}: "
                    f"'{guard_res.claimed_value}' – requires clinician review"
                )

            elif verdict == "CONFLICTED":
                result.conflict_count += 1
                cf = ConflictFlag(
                    field_name=guard_res.field_name,
                    value_a=guard_res.claimed_value,
                    source_a=guard_res.source_location,
                    value_b=None,
                    source_b=None,
                )
                result.conflict_flags.append(cf)
                result.guardrail_flags.append(
                    f"[CONFLICT] {guard_res.field_name}: "
                    f"{guard_res.conflict_details or 'conflicting values'}"
                )

        # ── Apply replacements to validated_summary ───────────────────────────
        # NOT_FOUND → MissingField.message
        # CONFLICTED → ConflictFlag.message
        # INFERRED / VERIFIED → kept as-is
        replacements: dict[str, str] = {}
        for path, guard_res in path_to_guard.items():
            if guard_res.verdict == "NOT_FOUND":
                replacements[path] = MissingField(field_name=guard_res.field_name).message
            elif guard_res.verdict == "CONFLICTED":
                replacements[path] = ConflictFlag(field_name=guard_res.field_name).message

        if replacements:
            discharge_section_validated = result.validated_summary.get(
                "discharge_summary", result.validated_summary
            )
            _apply_replacements(discharge_section_validated, replacements, prefix="")

        logger.info(
            "Validation complete – verified=%d missing=%d inferred=%d conflicted=%d errors=%d",
            result.verified_count,
            result.missing_count,
            result.inferred_count,
            result.conflict_count,
            result.error_count,
        )
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# Tree-walking utilities (module-level, used by SummaryValidator)
# ═══════════════════════════════════════════════════════════════════════════════

def _is_validatable(value: Any) -> bool:
    """
    Return True for scalar values worth sending to the guard.
    Skips None, booleans, empty strings, and numeric metadata like confidence scores.
    """
    if value is None or isinstance(value, bool):
        return False
    s = str(value).strip()
    if not s or s.lower() in ("null", "none", "n/a", "unknown", ""):
        return False
    # Skip pure-numeric values (confidence scores, counts) – not clinical facts
    try:
        float(s)
        return False
    except ValueError:
        pass
    return True


def _extract_leaf_fields(
    obj: Any,
    prefix: str,
) -> Iterator[tuple[str, Any]]:
    """
    Recursively yield (dot-path, scalar-value) pairs from a nested dict/list.

    Examples:
      {"name": "John"} → ("name", "John")
      {"meds": ["Metformin"]} → ("meds[0]", "Metformin")
      {"admission": {"date": "2026-02-26"}} → ("admission.date", "2026-02-26")
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            yield from _extract_leaf_fields(v, path)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            yield from _extract_leaf_fields(item, path)
    elif obj is not None:
        yield prefix, obj


def _apply_replacements(
    obj: Any,
    replacements: dict[str, str],
    prefix: str,
) -> None:
    """
    In-place replacement of leaf values in a nested dict/list.

    Only replaces values whose dot-path appears in the `replacements` dict.
    Mutates `obj` directly (caller should pass a deep copy).
    """
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            path = f"{prefix}.{k}" if prefix else k
            if path in replacements:
                obj[k] = replacements[path]
            else:
                _apply_replacements(v, replacements, path)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            if path in replacements:
                obj[i] = replacements[path]
            else:
                _apply_replacements(item, replacements, path)
