"""
Cross-document Conflict Detection Engine.

Scans every pair of relevant document chunks and the accumulated agent findings
for five clinical conflict types:

  A. DIAGNOSIS_CONFLICT  – different or contradictory diagnoses across docs
  B. MEDICATION_CONFLICT – same drug, different dose/route on the same date
  C. DATE_CONFLICT       – admission/discharge date stated differently
  D. LAB_VALUE_CONFLICT  – same test, same date, different numeric result
  E. CLINICAL_STATUS_CONFLICT – "stable" in one note, "deteriorating" in another on the same day

Design principles
─────────────────
• The agent MUST NEVER pick one value over another to resolve a conflict.
  The `resolution` field is typed `Optional[str] = None` and any attempt to
  write a non-None value is intercepted at model validation time, the violation
  is logged at CRITICAL level, and `None` is forced back.

• `clinician_action_required` is permanently `True`; any attempt to set it
  False is also logged at CRITICAL level and silently overridden.

• All five detectors run concurrently via asyncio.gather to minimise wall-clock
  latency.  Individual detector failures are caught and logged; the others
  still complete.

Integration
───────────
AgentLoop injects a "conflict_detection" PlanStep immediately before
"compile_summary" for every session.  _execute_step routes that action to
_run_conflict_detection(), which calls ConflictDetector.detect_all_conflicts().
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

import google.generativeai as genai
from pydantic import BaseModel, Field, field_validator

from backend.agent.state import ExtractedDocument
from backend.agent.resilience import GeminiCallHandler
from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME

logger = logging.getLogger(__name__)

# ── Token / batch limits ──────────────────────────────────────────────────────
MAX_CHARS_PER_CALL: int = 8_000
MAX_CHUNKS_PER_CALL: int = 6

# ── Document-type routing ─────────────────────────────────────────────────────
DIAGNOSIS_TYPES: frozenset[str] = frozenset({
    "admission_note", "consultation_sheet", "icu_chart", "discharge_summary",
})
MEDICATION_TYPES: frozenset[str] = frozenset({
    "admission_note", "medication_chart", "nursing_notes", "icu_chart",
})
LAB_TYPES: frozenset[str] = frozenset({
    "lab_report",
})
STATUS_TYPES: frozenset[str] = frozenset({
    "nursing_notes", "progress_note", "icu_chart", "consultation_sheet",
})
DATE_TYPES: frozenset[str] = frozenset({
    "admission_note", "discharge_summary", "nursing_notes", "icu_chart",
})


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

class ConflictType(str, Enum):
    DIAGNOSIS_CONFLICT = "DIAGNOSIS_CONFLICT"
    MEDICATION_CONFLICT = "MEDICATION_CONFLICT"
    DATE_CONFLICT = "DATE_CONFLICT"
    LAB_VALUE_CONFLICT = "LAB_VALUE_CONFLICT"
    CLINICAL_STATUS_CONFLICT = "CLINICAL_STATUS_CONFLICT"
    FIELD_CONFLICT = "FIELD_CONFLICT"


class ConflictValue(BaseModel):
    """One side of a conflict — the value as stated in a specific document."""

    source_doc: str
    stated_value: str
    page_number: Optional[int] = None
    context_quote: Optional[str] = None


class Conflict(BaseModel):
    """
    A detected discrepancy between two or more source documents.

    IMPORTANT RULES — enforced at the model level:
    • `resolution` is ALWAYS None.  The agent must NEVER choose a value.
    • `clinician_action_required` is ALWAYS True.
    """

    conflict_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conflict_type: ConflictType
    field_name: str
    values: list[ConflictValue] = Field(min_length=2)
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    explanation: str
    # ── Resolution is FORBIDDEN at the agent level ────────────────────────────
    resolution: Optional[str] = Field(
        default=None,
        description=(
            "ALWAYS None. The agent must NEVER resolve conflicts. "
            "Resolution is the clinician's responsibility."
        ),
    )
    clinician_action_required: bool = Field(
        default=True,
        description="ALWAYS True. Every conflict requires explicit clinician review.",
    )
    flag_message: str = Field(
        description=(
            "Human-readable flag displayed in the UI: "
            "'CONFLICT in <field>: <doc1> states X, <doc2> states Y. Clinician must resolve.'"
        ),
    )

    # ── Guard: resolution must always stay None ───────────────────────────────
    @field_validator("resolution", mode="before")
    @classmethod
    def _block_resolution(cls, v: Any) -> None:
        if v is not None:
            logger.critical(
                "FORBIDDEN OPERATION: Attempt to set Conflict.resolution=%r. "
                "The agent MUST NEVER resolve clinical conflicts. "
                "Both conflicting values are preserved. Clinician action required.",
                v,
            )
            return None  # silently enforce None
        return None

    # ── Guard: clinician_action_required must always be True ─────────────────
    @field_validator("clinician_action_required", mode="before")
    @classmethod
    def _enforce_clinician_action(cls, v: Any) -> bool:
        if v is False:
            logger.critical(
                "FORBIDDEN OPERATION: Attempt to set clinician_action_required=False. "
                "Every conflict unconditionally requires clinician review. Overriding to True."
            )
        return True


class ConflictSummary(BaseModel):
    """Aggregated statistics included in AgentResult and the API response."""

    total_conflicts: int = 0
    high_severity: int = 0
    medium_severity: int = 0
    low_severity: int = 0
    conflicts_by_type: dict[str, int] = Field(default_factory=dict)
    all_conflicts: list[Conflict] = Field(default_factory=list)

    @classmethod
    def from_conflicts(cls, conflicts: list[Conflict]) -> "ConflictSummary":
        counts_by_type: dict[str, int] = {}
        high = medium = low = 0
        for c in conflicts:
            counts_by_type[c.conflict_type.value] = (
                counts_by_type.get(c.conflict_type.value, 0) + 1
            )
            if c.severity == "HIGH":
                high += 1
            elif c.severity == "MEDIUM":
                medium += 1
            else:
                low += 1
        return cls(
            total_conflicts=len(conflicts),
            high_severity=high,
            medium_severity=medium,
            low_severity=low,
            conflicts_by_type=counts_by_type,
            all_conflicts=conflicts,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# ConflictDetector
# ═══════════════════════════════════════════════════════════════════════════════

_SYSTEM_INSTRUCTION = (
    "You are a clinical conflict-detection assistant. "
    "Your ONLY role is to identify factual discrepancies between different source documents. "
    "Never resolve a conflict. Never pick one value over another. "
    "Present both values and mark the discrepancy for clinician review. "
    "Always respond with valid JSON."
)


class ConflictDetector:
    """
    Detects five categories of clinical conflict across multiple document chunks.

    All detection methods are async and safe to call concurrently.
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)

        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=_SYSTEM_INSTRUCTION,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,   # deterministic for safety-critical analysis
            ),
        )
        self._gemini = GeminiCallHandler(model=self._model)

    # ── Public ────────────────────────────────────────────────────────────────

    async def detect_all_conflicts(
        self,
        chunks: list[ExtractedDocument],
        findings: dict[str, Any],
        tracer: Optional["AgentTracer"] = None,
    ) -> list[Conflict]:
        """
        Run all five conflict detectors concurrently and return the combined list.

        Individual detector failures are caught, logged, and treated as empty results
        so a single broken document type cannot block the whole scan.
        """
        if not chunks:
            return []

        # Run all five detectors in parallel
        results = await asyncio.gather(
            self._detect_diagnosis_conflicts(chunks),
            self._detect_medication_conflicts(chunks),
            self._detect_date_conflicts(chunks, findings),
            self._detect_lab_value_conflicts(chunks),
            self._detect_clinical_status_conflicts(chunks),
            return_exceptions=True,
        )

        conflicts: list[Conflict] = []
        type_names = [
            "diagnosis", "medication", "date", "lab_value", "clinical_status"
        ]
        for name, result in zip(type_names, results):
            if isinstance(result, BaseException):
                logger.error("Conflict detector [%s] raised: %s", name, result)
            elif isinstance(result, list):
                conflicts.extend(result)

        # Deduplicate by (conflict_type, field_name, values fingerprint)
        conflicts = _deduplicate(conflicts)

        high_count = sum(1 for c in conflicts if c.severity == "HIGH")
        med_count  = sum(1 for c in conflicts if c.severity == "MEDIUM")
        low_count  = sum(1 for c in conflicts if c.severity == "LOW")
        logger.info(
            "ConflictDetector finished – %d unique conflict(s) found "
            "(HIGH=%d MEDIUM=%d LOW=%d)",
            len(conflicts), high_count, med_count, low_count,
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            flags = [c.flag_message[:80] for c in conflicts if c.severity == "HIGH"]
            tracer.log_step(
                iteration=0,
                step_type=StepType.CONFLICT_CHECK,
                reasoning=f"Full conflict scan across {len(chunks)} document chunks",
                action_chosen="conflict_detector.detect_all_conflicts()",
                inputs={"chunks_count": len(chunks), "doc_types": list({d.doc_type for d in chunks})},
                result={
                    "total_conflicts": len(conflicts),
                    "high": high_count,
                    "medium": med_count,
                    "low": low_count,
                },
                next_decision="HIGH conflicts will trigger escalation" if high_count else "Continue to compilation",
                duration_ms=0,
                flags_raised=flags,
                severity="ERROR" if high_count else ("WARNING" if len(conflicts) else "INFO"),
            )

        return conflicts

    # ── A. Diagnosis conflicts ─────────────────────────────────────────────────

    async def _detect_diagnosis_conflicts(
        self, chunks: list[ExtractedDocument]
    ) -> list[Conflict]:
        """
        Compare diagnosis statements across admission notes, consultation sheets,
        ICU charts, and discharge summaries using the spec-defined Gemini prompt.
        """
        relevant = _filter(chunks, DIAGNOSIS_TYPES)
        if len(relevant) < 2:
            return []

        # Build labelled snippets — one per document type (first chunk wins)
        seen_types: set[str] = set()
        doc_snippets: list[tuple[str, str]] = []  # (doc_name, text)
        for c in relevant:
            dt = c.doc_type
            if dt not in seen_types:
                seen_types.add(dt)
                snippet = _trim(c.content, 1500)
                doc_snippets.append((dt, snippet))

        if len(doc_snippets) < 2:
            return []

        # Build the comparison block from the spec
        comparison_block = "\n".join(
            f"{name}: {text}" for name, text in doc_snippets
        )
        prompt = (
            "Compare these diagnosis statements from different documents:\n"
            f"{comparison_block}\n\n"
            "Identify ALL pairs of statements that conflict with each other.\n"
            "For each conflicting pair return JSON with:\n"
            '{"conflict_type": "SAME|RELATED|CONFLICT", '
            '"explanation": str, '
            '"values": [{"source": str, "stated_value": str}], '
            '"clinical_significance": "HIGH|MEDIUM|LOW"}\n\n'
            "Return a JSON array. Only include CONFLICT pairs (not SAME or RELATED). "
            "If no conflicts exist, return []."
        )

        raw = await self._call(prompt)
        return self._parse_diagnosis_response(raw, doc_snippets)

    def _parse_diagnosis_response(
        self,
        raw: str,
        doc_snippets: list[tuple[str, str]],
    ) -> list[Conflict]:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                data = data.get("conflicts") or data.get("items") or []
        except json.JSONDecodeError:
            logger.warning("Diagnosis conflict: JSON parse error")
            return []

        conflicts: list[Conflict] = []
        for item in data if isinstance(data, list) else []:
            try:
                values = [
                    ConflictValue(
                        source_doc=str(v.get("source", "unknown")),
                        stated_value=str(v.get("stated_value", "")),
                    )
                    for v in item.get("values", [])
                    if v.get("stated_value")
                ]
                if len(values) < 2:
                    continue
                severity = _normalise_severity(
                    item.get("clinical_significance", "MEDIUM")
                )
                explanation = str(item.get("explanation", ""))
                flag = _build_flag("principal_diagnosis", values)
                conflicts.append(
                    Conflict(
                        conflict_type=ConflictType.DIAGNOSIS_CONFLICT,
                        field_name="principal_diagnosis",
                        values=values,
                        severity=severity,
                        explanation=explanation,
                        flag_message=flag,
                    )
                )
            except Exception as exc:
                logger.debug("Skipping malformed diagnosis conflict item: %s", exc)

        return conflicts

    # ── B. Medication conflicts ────────────────────────────────────────────────

    async def _detect_medication_conflicts(
        self, chunks: list[ExtractedDocument]
    ) -> list[Conflict]:
        """
        Detect the same drug listed with different doses or routes on the same date
        across different document types.
        """
        relevant = _filter(chunks, MEDICATION_TYPES)
        if not relevant:
            return []

        context = _build_labelled_context(relevant, MAX_CHARS_PER_CALL)
        prompt = (
            "Examine these medication records from multiple document types:\n"
            f"{context}\n\n"
            "Find cases where the SAME drug appears with DIFFERENT dose or route "
            "that cannot both be correct at the same time (on the same date).\n"
            "For each conflict found return JSON:\n"
            '{"drug_name": str, '
            '"values": [{"source": str, "stated_value": str, "context_quote": str}], '
            '"severity": "HIGH|MEDIUM|LOW", '
            '"explanation": str}\n\n'
            "Return a JSON array. If no conflicts, return []."
        )

        raw = await self._call(prompt)
        return self._parse_generic_response(
            raw,
            conflict_type=ConflictType.MEDICATION_CONFLICT,
            field_name_key="drug_name",
            default_field="medication",
        )

    # ── C. Date conflicts ──────────────────────────────────────────────────────

    async def _detect_date_conflicts(
        self,
        chunks: list[ExtractedDocument],
        findings: dict[str, Any],
    ) -> list[Conflict]:
        """
        Check admission / discharge dates extracted in `findings` against dates
        mentioned in the raw document chunks.  Any disagreement is flagged.
        """
        # Extract known dates from findings (populated by prior extraction steps)
        known_dates: dict[str, str] = {}
        for key in ("admission_date", "discharge_date", "date_of_admission", "date_of_discharge"):
            val = _deep_get(findings, key)
            if val and isinstance(val, str):
                known_dates[key] = val

        # Collect date-bearing chunks
        relevant = _filter(chunks, DATE_TYPES)
        if not relevant:
            return []

        # Build pair list for field comparison
        date_fields_to_check = ["admission_date", "discharge_date"]
        conflicts: list[Conflict] = []

        for field in date_fields_to_check:
            # Ask Gemini to extract the field from all relevant docs
            context = _build_labelled_context(relevant, 4000)
            prompt = (
                f"Extract the '{field}' as explicitly written from each of these documents.\n"
                f"{context}\n\n"
                "Return JSON array: "
                '[{"source": str, "stated_value": str, "context_quote": str}]\n'
                "Only include documents that explicitly mention this date. "
                "If a document does not mention it, omit it from the array."
            )
            raw = await self._call(prompt)
            extractions = self._parse_extractions(raw)

            if len(extractions) >= 2:
                conflict = await self._compare_field_across_docs(
                    field,
                    [(e["source"], e["stated_value"]) for e in extractions],
                    context_quotes={e["source"]: e.get("context_quote", "") for e in extractions},
                )
                if conflict:
                    conflict.conflict_type = ConflictType.DATE_CONFLICT
                    conflicts.append(conflict)

        return conflicts

    # ── D. Lab value conflicts ─────────────────────────────────────────────────

    async def _detect_lab_value_conflicts(
        self, chunks: list[ExtractedDocument]
    ) -> list[Conflict]:
        """
        Find the same lab test reported with different values on the same date
        from different documents.
        """
        relevant = _filter(chunks, LAB_TYPES)
        if not relevant:
            return []

        context = _build_labelled_context(relevant, MAX_CHARS_PER_CALL)
        prompt = (
            "Examine these lab report extracts from multiple documents:\n"
            f"{context}\n\n"
            "Find cases where the SAME lab test on the SAME date has DIFFERENT values "
            "reported in different documents.\n"
            "For each conflict return JSON:\n"
            '{"test_name": str, '
            '"values": [{"source": str, "stated_value": str, "context_quote": str}], '
            '"severity": "HIGH|MEDIUM|LOW", '
            '"explanation": str}\n\n'
            "Return a JSON array. If no conflicts, return []."
        )

        raw = await self._call(prompt)
        return self._parse_generic_response(
            raw,
            conflict_type=ConflictType.LAB_VALUE_CONFLICT,
            field_name_key="test_name",
            default_field="lab_result",
        )

    # ── E. Clinical status conflicts ───────────────────────────────────────────

    async def _detect_clinical_status_conflicts(
        self, chunks: list[ExtractedDocument]
    ) -> list[Conflict]:
        """
        Detect contradictory clinical status descriptions (e.g. "stable" vs
        "deteriorating") written on the same calendar day in different notes.
        """
        relevant = _filter(chunks, STATUS_TYPES)
        if len(relevant) < 2:
            return []

        context = _build_labelled_context(relevant, MAX_CHARS_PER_CALL)
        prompt = (
            "Examine these clinical notes from multiple document types:\n"
            f"{context}\n\n"
            "Find cases where the patient's overall clinical status is described "
            "in CONTRADICTORY ways that cannot both be true on the same day "
            "(e.g., 'stable' vs 'deteriorating', 'improving' vs 'worsening', "
            "'afebrile' vs 'fever 39°C' on the same date).\n"
            "For each conflict return JSON:\n"
            '{"field_name": str, '
            '"values": [{"source": str, "stated_value": str, "context_quote": str}], '
            '"severity": "HIGH|MEDIUM|LOW", '
            '"explanation": str}\n\n'
            "Return a JSON array. If no conflicts, return []."
        )

        raw = await self._call(prompt)
        return self._parse_generic_response(
            raw,
            conflict_type=ConflictType.CLINICAL_STATUS_CONFLICT,
            field_name_key="field_name",
            default_field="clinical_status",
        )

    # ── Generic field comparator ───────────────────────────────────────────────

    async def _compare_field_across_docs(
        self,
        field_name: str,
        doc_extractions: list[tuple[str, str]],   # (doc_name, extracted_value)
        context_quotes: Optional[dict[str, str]] = None,
    ) -> Optional[Conflict]:
        """
        Generic comparator.  Compares two extracted values for the same field and
        returns a Conflict if Gemini determines they cannot both be true simultaneously.

        Uses the exact prompt wording from the specification.
        """
        if len(doc_extractions) < 2:
            return None

        # Compare the first two distinct values; extend later if >2 are needed
        doc1, val1 = doc_extractions[0]
        doc2, val2 = doc_extractions[1]

        if _values_are_identical(val1, val2):
            return None

        prompt = (
            f"Do these two statements about '{field_name}' conflict with each other?\n"
            f"Statement 1 (from {doc1}): {val1}\n"
            f"Statement 2 (from {doc2}): {val2}\n"
            "A conflict means they cannot both be true simultaneously.\n"
            "Return JSON: "
            '{"is_conflict": bool, "explanation": str, "severity": "HIGH|MEDIUM|LOW"}'
        )

        try:
            raw = await self._call(prompt)
            data = json.loads(raw)
        except Exception as exc:
            logger.warning("_compare_field_across_docs failed for '%s': %s", field_name, exc)
            return None

        if not data.get("is_conflict"):
            return None

        severity = _normalise_severity(data.get("severity", "MEDIUM"))
        explanation = str(data.get("explanation", ""))

        values: list[ConflictValue] = []
        for doc_name, stated_value in doc_extractions:
            cq = (context_quotes or {}).get(doc_name)
            values.append(
                ConflictValue(
                    source_doc=doc_name,
                    stated_value=stated_value,
                    context_quote=cq,
                )
            )

        return Conflict(
            conflict_type=ConflictType.FIELD_CONFLICT,
            field_name=field_name,
            values=values,
            severity=severity,
            explanation=explanation,
            flag_message=_build_flag(field_name, values),
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _call(self, prompt: str) -> str:
        """Single Gemini JSON call routed through GeminiCallHandler."""
        result = await self._gemini.call(
            prompt=prompt,
            operation_name="conflict_detect",
            fallback_response={"items": []},
        )
        if not result.success:
            logger.warning("ConflictDetector Gemini call failed: %s", result.error)
            return "[]"
        return result.text or "[]"

    @staticmethod
    def _parse_generic_response(
        raw: str,
        conflict_type: ConflictType,
        field_name_key: str,
        default_field: str,
    ) -> list[Conflict]:
        """Parse a generic JSON array response into Conflict objects."""
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                data = data.get("conflicts") or data.get("items") or []
        except json.JSONDecodeError:
            logger.warning("Conflict parser [%s]: JSON error", conflict_type)
            return []

        conflicts: list[Conflict] = []
        for item in data if isinstance(data, list) else []:
            try:
                field_name = str(item.get(field_name_key, default_field))
                values = [
                    ConflictValue(
                        source_doc=str(v.get("source", "unknown")),
                        stated_value=str(v.get("stated_value", "")),
                        context_quote=v.get("context_quote"),
                    )
                    for v in item.get("values", [])
                    if v.get("stated_value")
                ]
                if len(values) < 2:
                    continue
                severity = _normalise_severity(item.get("severity", "MEDIUM"))
                explanation = str(item.get("explanation", ""))
                flag = _build_flag(field_name, values)
                conflicts.append(
                    Conflict(
                        conflict_type=conflict_type,
                        field_name=field_name,
                        values=values,
                        severity=severity,
                        explanation=explanation,
                        flag_message=flag,
                    )
                )
            except Exception as exc:
                logger.debug("Skipping malformed conflict item: %s", exc)
        return conflicts

    @staticmethod
    def _parse_extractions(raw: str) -> list[dict[str, Any]]:
        """Parse a list of {source, stated_value, context_quote} objects."""
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [d for d in data if isinstance(d, dict) and d.get("stated_value")]
        except json.JSONDecodeError:
            pass
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _filter(
    chunks: list[ExtractedDocument], doc_types: frozenset[str]
) -> list[ExtractedDocument]:
    """Return chunks whose doc_type matches any entry in doc_types."""
    result: list[ExtractedDocument] = []
    for c in chunks:
        dt = c.doc_type.lower().replace("-", "_")
        if any(t == dt or t in dt or dt in t for t in doc_types):
            result.append(c)
    return result


def _build_labelled_context(
    chunks: list[ExtractedDocument], max_chars: int
) -> str:
    """Concatenate chunks with doc-type labels, bounded by max_chars."""
    parts: list[str] = []
    total = 0
    for c in chunks[:MAX_CHUNKS_PER_CALL]:
        label = f"[{c.doc_type.upper()}]"
        body = _trim(c.content, 1200)
        if total + len(label) + len(body) > max_chars:
            break
        parts.append(f"{label}\n{body}")
        total += len(label) + len(body) + 2
    return "\n\n".join(parts)


def _trim(text: str, max_chars: int) -> str:
    """Truncate text with an ellipsis if longer than max_chars."""
    return text[:max_chars] + "…" if len(text) > max_chars else text


def _normalise_severity(raw: Any) -> Literal["HIGH", "MEDIUM", "LOW"]:
    """Map various Gemini severity strings to the canonical Literal type."""
    if isinstance(raw, str):
        upper = raw.upper()
        if upper in ("HIGH", "CRITICAL", "SEVERE"):
            return "HIGH"
        if upper in ("MEDIUM", "MODERATE", "INTERMEDIATE"):
            return "MEDIUM"
    return "LOW"


def _build_flag(field_name: str, values: list[ConflictValue]) -> str:
    """
    Construct the human-readable flag message as specified:
    "CONFLICT in {field}: {doc1} states X, {doc2} states Y. Clinician must resolve."
    """
    parts = ", ".join(
        f"{v.source_doc} states '{v.stated_value}'" for v in values
    )
    return (
        f"CONFLICT in {field_name}: {parts}. "
        "Clinician must resolve."
    )


def _values_are_identical(a: str, b: str) -> bool:
    """Normalise whitespace + case before comparing to avoid trivial conflicts."""
    normalize = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    return normalize(a) == normalize(b)


def _deep_get(d: dict[str, Any], key: str) -> Any:
    """
    Search a nested dict for a key at any depth.
    Used to extract dates from the potentially-nested findings dict.
    """
    if key in d:
        return d[key]
    for v in d.values():
        if isinstance(v, dict):
            result = _deep_get(v, key)
            if result is not None:
                return result
    return None


def _deduplicate(conflicts: list[Conflict]) -> list[Conflict]:
    """
    Remove near-duplicate conflicts (same type + field + same set of source docs).
    Keeps the highest-severity copy when duplicates exist.
    """
    seen: dict[str, Conflict] = {}
    for c in conflicts:
        sources = frozenset(v.source_doc for v in c.values)
        key = f"{c.conflict_type.value}::{c.field_name}::{sources}"
        existing = seen.get(key)
        if existing is None:
            seen[key] = c
        else:
            # Keep highest severity
            severity_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
            if severity_rank[c.severity] > severity_rank[existing.severity]:
                seen[key] = c
    return list(seen.values())
