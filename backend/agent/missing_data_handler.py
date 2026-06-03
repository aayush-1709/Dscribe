"""
Missing / pending data handler.

Two classes plus a report generator cover the full "what's missing?" pipeline:

  MissingDataHandler
    scan_for_pending(chunks)
      └─ Gemini scans source documents for tests/referrals with no result yet
      └─ returns list[PendingItem]

    scan_for_missing_sections(findings, required_sections)
      └─ pure local check — no Gemini call needed
      └─ compares accumulated agent findings against the mandatory section list
      └─ returns list[MissingSection]

    generate_missing_data_report(pending, missing, errors)
      └─ builds human-readable MissingDataReport + plain-text narrative

  FieldValidator
    validate_required_fields(summary_dict)
      └─ walks the compiled summary dict
      └─ flags None / empty / placeholder values at CRITICAL or WARNING severity
      └─ returns list[FieldValidationError]

Integration with the agent loop
────────────────────────────────
Phase 4 in AgentLoop.run() (after guardrail validation):
  a) handler.scan_for_pending(self.documents)
  b) handler.scan_for_missing_sections(self._state.findings, REQUIRED_SECTIONS)
  c) field_validator.validate_required_fields(compiled_summary)
  d) report = handler.generate_missing_data_report(pending, missing, errors)
  Append report flags → self._state.flags
  Store report.model_dump() → AgentResult.missing_data_report
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Literal, Optional

import google.generativeai as genai
from pydantic import BaseModel, Field

from backend.agent.state import ExtractedDocument
from backend.agent.resilience import GeminiCallHandler
from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME

logger = logging.getLogger(__name__)

# ── Source text budget for the pending-scan Gemini call ──────────────────────
MAX_PENDING_SCAN_CHARS: int = 12_000

# ── Required sections that MUST always be present in a discharge summary ─────
REQUIRED_SECTIONS: list[str] = [
    "patient_name",
    "mrn",
    "admission_date",
    "discharge_date",
    "principal_diagnosis",
    "discharge_medications",
    "allergies",
    "follow_up_instructions",
    "discharge_condition",
    "attending_physician",
]

# Sections whose absence is CRITICAL (patient safety impact)
CRITICAL_SECTIONS: frozenset[str] = frozenset({
    "patient_name",
    "mrn",
    "admission_date",
    "discharge_date",
    "principal_diagnosis",
    "discharge_medications",
})

# Required fields for FieldValidator – must exist with a non-placeholder value
CRITICAL_FIELDS: frozenset[str] = frozenset({
    "principal_diagnosis",
    "discharge_medications",
    "admission_date",
})
WARNING_FIELDS: frozenset[str] = frozenset({
    "blood_group",
    "attending_physician",
    "follow_up_date",
})

# Values treated as absent / placeholder
PLACEHOLDER_VALUES: frozenset[str] = frozenset({
    "", "null", "none", "n/a", "na", "unknown", "not available",
    "not provided", "not recorded", "not documented", "missing",
    "[missing", "[conflict",  # guard sentinel prefixes
})

# ── Gemini system instruction for the pending-scan call ──────────────────────
_PENDING_SCAN_SYSTEM: str = (
    "You are a medical document analysis assistant. "
    "Your task is to identify investigations, tests, or referrals that were ordered "
    "or sent but whose results are NOT YET AVAILABLE in the provided document extracts. "
    "Always respond with valid JSON."
)


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

class PendingItem(BaseModel):
    """
    A test, investigation, culture, or referral that was sent/ordered but whose
    result is not yet available in the source documents.
    """

    item_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    test_name: str = Field(description="Exact name as written in the source document")
    date_sent: Optional[str] = Field(
        default=None,
        description="Date the test/referral was sent, if mentioned",
    )
    source_document: Optional[str] = Field(
        default=None,
        description="Document type / name that mentioned this pending item",
    )
    context_quote: Optional[str] = Field(
        default=None,
        description="Exact phrase from the source that indicates the item is pending",
    )
    status: Literal["PENDING"] = "PENDING"


class MissingSection(BaseModel):
    """
    A required section of the discharge summary that has no data in the agent findings.
    """

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    section_name: str
    severity: Literal["CRITICAL", "WARNING"] = "WARNING"
    message: str = ""

    def __init__(self, **data: Any) -> None:
        if "message" not in data or not data["message"]:
            section = data.get("section_name", "")
            severity = data.get("severity", "WARNING")
            data["message"] = (
                f"[{severity}] {section}: "
                "Required section not found in any uploaded document"
            )
        super().__init__(**data)


class FieldValidationError(BaseModel):
    """
    A required field that is absent, null, or set to a placeholder value.
    """

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    field_name: str
    severity: Literal["CRITICAL", "WARNING"]
    current_value: Optional[str] = Field(
        default=None,
        description="The actual value found (may be None, empty string, or placeholder)",
    )
    message: str = ""

    def __init__(self, **data: Any) -> None:
        if "message" not in data or not data["message"]:
            field = data.get("field_name", "")
            severity = data.get("severity", "WARNING")
            current = data.get("current_value")
            data["message"] = (
                f"[{severity}] {field}: "
                f"Required field is missing or invalid (current value: {current!r})"
            )
        super().__init__(**data)


class MissingDataReport(BaseModel):
    """
    Human-readable + machine-readable report of all missing / pending items
    discovered after the agent compiles the discharge summary.
    """

    pending_items: list[PendingItem] = Field(default_factory=list)
    missing_sections: list[MissingSection] = Field(default_factory=list)
    field_errors: list[FieldValidationError] = Field(default_factory=list)
    total_issues: int = 0
    critical_issue_count: int = 0
    # Plain text narrative suitable for rendering in the UI
    human_readable: str = ""
    # Flat list of flag strings for quick aggregation in AgentState.flags
    flag_strings: list[str] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
# MissingDataHandler
# ═══════════════════════════════════════════════════════════════════════════════

class MissingDataHandler:
    """
    Scans source documents and agent findings for missing or pending data.

    scan_for_pending   – async, makes one Gemini call
    scan_for_missing_sections – sync, no Gemini call
    generate_missing_data_report – sync, no Gemini call
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=_PENDING_SCAN_SYSTEM,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        self._gemini = GeminiCallHandler(model=self._model)

    # ─── Public: async Gemini scan ────────────────────────────────────────────

    async def scan_for_pending(
        self, chunks: list[ExtractedDocument]
    ) -> list[PendingItem]:
        """
        Ask Gemini to scan the source documents for any tests, cultures, referrals,
        or investigations that were ordered but whose results are not yet available.

        Uses the exact prompt from the requirements specification.

        Returns an empty list if nothing pending is found or if the call fails.
        """
        if not chunks:
            return []

        source_text = self._build_source_text(chunks)
        prompt = self._build_pending_scan_prompt(source_text)

        result = await self._gemini.call(
            prompt=prompt,
            operation_name="scan_for_pending",
            fallback_response={"items": []},
        )
        if not result.success:
            logger.warning("scan_for_pending Gemini call failed: %s", result.error)
            return []

        data = result.data
        # Normalise: response may be a list in result.data["items"] or directly
        if isinstance(data, dict):
            data_list = data.get("items", data.get("pending_items", []))
        else:
            data_list = []

        items: list[PendingItem] = []
        for raw_item in data_list:
            if not isinstance(raw_item, dict):
                continue
            try:
                items.append(
                    PendingItem(
                        test_name=str(raw_item.get("test_name", "Unknown test")),
                        date_sent=raw_item.get("date_sent"),
                        source_document=raw_item.get("source_document"),
                        context_quote=raw_item.get("context_quote"),
                    )
                )
            except Exception as item_exc:
                logger.warning("Could not parse pending item %s: %s", raw_item, item_exc)

        logger.info("scan_for_pending: found %d pending item(s)", len(items))
        return items

    # ─── Public: sync section check ───────────────────────────────────────────

    def scan_for_missing_sections(
        self,
        findings: dict[str, Any],
        required_sections: list[str] | None = None,
    ) -> list[MissingSection]:
        """
        Compare the agent's accumulated findings against the required section list.

        `findings` is the AgentState.findings dict (keys are action names like
        "extract_demographics", values are the extracted data dicts).  We flatten
        all keys and values to search for each required section.

        No Gemini call – this is a pure local check.
        """
        if required_sections is None:
            required_sections = REQUIRED_SECTIONS

        # Build a flat map of all keys and values from the findings
        flat = _flatten_dict_keys(findings)

        missing: list[MissingSection] = []
        for section in required_sections:
            found = _section_found_in_flat(section, flat)
            if not found:
                severity: Literal["CRITICAL", "WARNING"] = (
                    "CRITICAL" if section in CRITICAL_SECTIONS else "WARNING"
                )
                missing.append(
                    MissingSection(section_name=section, severity=severity)
                )
                logger.debug("Missing section: %s (%s)", section, severity)

        logger.info(
            "scan_for_missing_sections: %d/%d required sections missing",
            len(missing),
            len(required_sections),
        )
        return missing

    # ─── Public: report generator ─────────────────────────────────────────────

    def generate_missing_data_report(
        self,
        pending_items: list[PendingItem],
        missing_sections: list[MissingSection],
        field_errors: list[FieldValidationError],
    ) -> MissingDataReport:
        """
        Assemble a structured MissingDataReport from the collected findings.

        Produces both:
          - Machine-readable typed lists (pending_items, missing_sections, field_errors)
          - Human-readable plain-text narrative for the frontend banner
          - flat flag_strings for AgentState.flags
        """
        lines: list[str] = [
            "The following information could not be sourced from the provided documents:"
        ]
        flag_strings: list[str] = []
        critical_count = 0

        # ── Pending items ─────────────────────────────────────────────────────
        for item in pending_items:
            date_info = f", sent on {item.date_sent}" if item.date_sent else ""
            line = (
                f"  - [PENDING] {item.test_name}{date_info}: "
                "result not yet available"
            )
            lines.append(line)
            flag_strings.append(f"[PENDING] {item.test_name}: result not yet available")

        # ── Missing sections ──────────────────────────────────────────────────
        for sec in missing_sections:
            line = f"  - [{sec.severity}] {sec.section_name}: Not found in any uploaded document"
            lines.append(line)
            flag_strings.append(f"[{sec.severity}] {sec.section_name}: missing from source documents")
            if sec.severity == "CRITICAL":
                critical_count += 1

        # ── Field validation errors ───────────────────────────────────────────
        for err in field_errors:
            line = (
                f"  - [{err.severity}] {err.field_name}: "
                f"Required field absent or set to placeholder ({err.current_value!r})"
            )
            lines.append(line)
            flag_strings.append(
                f"[{err.severity}] {err.field_name}: required field invalid"
            )
            if err.severity == "CRITICAL":
                critical_count += 1

        total = len(pending_items) + len(missing_sections) + len(field_errors)
        if total == 0:
            narrative = "All required discharge summary fields are present and accounted for."
        else:
            narrative = "\n".join(lines)

        return MissingDataReport(
            pending_items=pending_items,
            missing_sections=missing_sections,
            field_errors=field_errors,
            total_issues=total,
            critical_issue_count=critical_count,
            human_readable=narrative,
            flag_strings=flag_strings,
        )

    # ─── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _build_source_text(chunks: list[ExtractedDocument]) -> str:
        """Concatenate chunk content for the Gemini pending-scan call."""
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            label = f"[{chunk.doc_type.upper()}]"
            body = chunk.content
            if total + len(label) + len(body) > MAX_PENDING_SCAN_CHARS:
                remaining = MAX_PENDING_SCAN_CHARS - total - len(label) - 2
                if remaining > 50:
                    parts.append(f"{label}\n{body[:remaining]}…")
                break
            parts.append(f"{label}\n{body}")
            total += len(label) + len(body) + 2
        return "\n\n".join(parts)

    @staticmethod
    def _build_pending_scan_prompt(source_text: str) -> str:
        """Build the exact pending-item scan prompt from the requirements spec."""
        return f"""Scan these medical document extracts for any investigations, lab tests, cultures, \
referrals, or reports that were sent/ordered but results are NOT YET AVAILABLE at the time of writing.

Look for phrases: 'report awaited', 'sent to lab', 'pending', 'culture sent', \
'opinion awaited', 'report due', 'result pending'.

For each pending item found, return:
- test_name: exact name as written
- date_sent: when it was sent (if mentioned)
- source_document: which document mentioned it
- context_quote: the exact phrase that indicates it is pending

DOCUMENT EXTRACTS:
{source_text}

Return a JSON array. If nothing pending found, return an empty array [].
Example format:
[
  {{
    "test_name": "Urine Culture & Sensitivity",
    "date_sent": "27/02/2026",
    "source_document": "nursing_notes",
    "context_quote": "culture sent to lab, report awaited"
  }}
]"""


# ═══════════════════════════════════════════════════════════════════════════════
# FieldValidator
# ═══════════════════════════════════════════════════════════════════════════════

class FieldValidator:
    """
    Validates that required fields in the compiled summary are not absent,
    null, or set to generic placeholder values.

    No Gemini calls – this is purely local heuristic validation.
    """

    def validate_required_fields(
        self, summary_dict: dict[str, Any]
    ) -> list[FieldValidationError]:
        """
        Walk `summary_dict` (the full compiled summary from the agent, including
        the `discharge_summary` sub-key) and flag any required field that is:
          - None
          - Empty string
          - A recognised placeholder value (see PLACEHOLDER_VALUES)

        CRITICAL fields: principal_diagnosis, discharge_medications, admission_date
        WARNING fields:  blood_group, attending_physician, follow_up_date
        """
        all_required = CRITICAL_FIELDS | WARNING_FIELDS
        flat = _flatten_dict_keys(summary_dict)

        errors: list[FieldValidationError] = []
        for field in all_required:
            severity: Literal["CRITICAL", "WARNING"] = (
                "CRITICAL" if field in CRITICAL_FIELDS else "WARNING"
            )
            current_value = _find_field_value(field, flat)
            if _is_placeholder(current_value):
                errors.append(
                    FieldValidationError(
                        field_name=field,
                        severity=severity,
                        current_value=str(current_value) if current_value is not None else None,
                    )
                )
                logger.debug(
                    "FieldValidator: %s (%s) has invalid value %r",
                    field, severity, current_value,
                )

        logger.info(
            "FieldValidator: %d error(s) found (%d critical)",
            len(errors),
            sum(1 for e in errors if e.severity == "CRITICAL"),
        )
        return errors


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level utilities
# ═══════════════════════════════════════════════════════════════════════════════

def _flatten_dict_keys(obj: Any, prefix: str = "") -> dict[str, Any]:
    """
    Recursively flatten a nested dict/list into a single dict of
    dot-path keys → leaf values.

    Example:
      {"discharge_summary": {"demographics": {"name": "John"}}}
      → {"discharge_summary.demographics.name": "John"}
    """
    result: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            result.update(_flatten_dict_keys(v, path))
            result[path] = v   # also store the intermediate node
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            path = f"{prefix}[{i}]"
            result.update(_flatten_dict_keys(item, path))
    else:
        result[prefix] = obj
    return result


def _section_found_in_flat(section: str, flat: dict[str, Any]) -> bool:
    """
    Return True if `section` is referenced in the flat dict and has a
    non-placeholder value.
    """
    section_lower = section.lower().replace("_", "")
    for key, val in flat.items():
        key_norm = key.lower().replace("_", "").replace(".", "")
        if section_lower in key_norm:
            if not _is_placeholder(val):
                return True
    return False


def _find_field_value(field: str, flat: dict[str, Any]) -> Any:
    """
    Return the first value whose key matches `field`, or None if not found.
    """
    field_lower = field.lower().replace("_", "")
    for key, val in flat.items():
        key_norm = key.lower().replace("_", "").replace(".", "")
        if field_lower in key_norm:
            if not isinstance(val, (dict, list)):
                return val
    return None


def _is_placeholder(value: Any) -> bool:
    """
    Return True if the value is None, empty, or a known placeholder string.
    Preserves MissingField-style sentinel strings by detecting the "[MISSING" prefix.
    """
    if value is None:
        return True
    s = str(value).strip().lower()
    if not s:
        return True
    # The value is a MissingField / ConflictFlag sentinel → still "missing"
    if s.startswith("[missing") or s.startswith("[conflict"):
        return True
    return s in PLACEHOLDER_VALUES
