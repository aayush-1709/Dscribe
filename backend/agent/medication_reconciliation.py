"""
Medication Reconciliation Engine.

Compares what a patient was on at admission against what they are prescribed
at discharge, explains every change, and flags any change without a documented
clinical reason.

Architecture
────────────

  MedicationExtractor
    extract_admission_medications(chunks)  →  list[Medication]
    extract_discharge_medications(chunks)  →  list[Medication]
      Both make one Gemini call on the filtered relevant chunks.

  ReconciliationEngine
    reconcile(admission_meds, discharge_meds, clinical_notes)  →  ReconciliationResult
      a) Fuzzy-matches admission ↔ discharge medications
      b) Classifies each match: CONTINUED / MODIFIED / STOPPED / NEW
      c) For MODIFIED / STOPPED / NEW: Gemini searches clinical notes for reason
      d) Un-explained changes → ReconciliationFlag (REVIEW_REQUIRED)
      e) Insulin check → always adds a mandatory safety flag

Integration with agent loop
────────────────────────────
The loop injects a "medication_reconciliation" PlanStep automatically when
MEDICATION_CHART or DISCHARGE_SUMMARY documents are present (before
compile_summary).  _execute_step routes that action to
_run_medication_reconciliation which calls this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

import google.generativeai as genai
from pydantic import BaseModel, Field

from backend.agent.state import ExtractedDocument
from backend.agent.resilience import GeminiCallHandler, CLINICAL_EXTRACTION_FALLBACK
from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME

logger = logging.getLogger(__name__)

# ── Document type sets ────────────────────────────────────────────────────────

ADMISSION_DOC_TYPES: frozenset[str] = frozenset({
    "admission_note", "icu_chart", "nursing_notes",
})
DISCHARGE_DOC_TYPES: frozenset[str] = frozenset({
    "discharge_summary", "medication_chart", "nursing_notes",
})
CLINICAL_NOTE_TYPES: frozenset[str] = frozenset({
    "progress_note", "consultation_sheet", "nursing_notes",
    "admission_note", "discharge_summary",
})
# Triggers that cause the plan-injection logic in loop.py
TRIGGER_DOC_TYPES: frozenset[str] = frozenset({
    "medication_chart", "discharge_summary",
})

# ── Token budget ──────────────────────────────────────────────────────────────
MAX_EXTRACTION_CHARS: int = 10_000
MAX_NOTES_CHARS: int = 8_000

# ── Concurrent reason-search calls ───────────────────────────────────────────
MAX_CONCURRENT_REASON_SEARCHES: int = 4

# ── Insulin keyword patterns ──────────────────────────────────────────────────
_INSULIN_PATTERN = re.compile(
    r"\b(insulin|lantus|actrapid|h\.?\s*actrapid|humalog|novorapid|novomix"
    r"|humulin|glargine|detemir|degludec|lispro|aspart|glulisine|mixtard)\b",
    re.IGNORECASE,
)

# ── Route/form prefix normalisation ──────────────────────────────────────────
_ROUTE_PREFIX = re.compile(
    r"^(inj\.?\s*|tab\.?\s*|cap\.?\s*|syr\.?\s*|oint\.?\s*|drops\.?\s*"
    r"|sol\.?\s*|susp\.?\s*|liq\.?\s*|gel\.?\s*|cream\.?\s*|patch\.?\s*)",
    re.IGNORECASE,
)


def _normalize(name: str) -> str:
    """Strip route prefix and lowercase for comparison."""
    return re.sub(r"\s+", " ", _ROUTE_PREFIX.sub("", name).strip()).lower()


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

class Medication(BaseModel):
    """A single medication as extracted from a document."""

    name: str
    dose: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    indication: Optional[str] = None
    source_quote: Optional[str] = None
    source_document: Optional[str] = None


class ReconciliationFlag(BaseModel):
    """A medication reconciliation safety flag requiring clinician attention."""

    flag_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    medication_name: str
    status: str
    message: str
    severity: Literal["REVIEW_REQUIRED", "WARNING", "INFO"] = "REVIEW_REQUIRED"


class MedicationChange(BaseModel):
    """
    The outcome of reconciling one medication across admission and discharge.

    `medication` is the canonical reference (admission version for STOPPED/MODIFIED,
    discharge version for NEW, either for CONTINUED).
    """

    medication: Medication
    status: Literal["CONTINUED", "MODIFIED", "STOPPED", "NEW"]
    admission_details: Optional[Medication] = None
    discharge_details: Optional[Medication] = None
    # Clinical reason found in notes (None if not searched or not found)
    reason: Optional[str] = None
    reason_source: Optional[str] = None
    # Populated when the change has no documented reason
    flag: Optional[ReconciliationFlag] = None


class DiffTableRow(BaseModel):
    """One row in the human-readable medication diff table."""

    drug: str
    change: str
    reason: str
    flag_id: Optional[str] = None   # set when a ReconciliationFlag exists for this row


class ReconciliationResult(BaseModel):
    """Complete output of the reconciliation engine for one patient session."""

    admission_medications: list[Medication] = Field(default_factory=list)
    discharge_medications: list[Medication] = Field(default_factory=list)
    changes: list[MedicationChange] = Field(default_factory=list)
    flags: list[ReconciliationFlag] = Field(default_factory=list)
    # {"CONTINUED": n, "MODIFIED": n, "STOPPED": n, "NEW": n}
    summary_counts: dict[str, int] = Field(default_factory=dict)
    # Structured diff table for the frontend
    diff_table: list[DiffTableRow] = Field(default_factory=list)
    # Insulin-specific safety flag (always present when insulin is detected)
    insulin_flag: Optional[ReconciliationFlag] = None


# ═══════════════════════════════════════════════════════════════════════════════
# MedicationExtractor
# ═══════════════════════════════════════════════════════════════════════════════

_EXTRACTION_SYSTEM: str = (
    "You are a clinical pharmacist assistant. "
    "Extract medication lists from medical documents with maximum precision. "
    "Never invent doses, routes, or frequencies. "
    "If a field is not explicitly stated, set it to null. "
    "Always respond with valid JSON."
)

_EXTRACTION_PROMPT_TEMPLATE = """Extract all medications from this medical document section.
For each medication found, extract:
- name: exact drug name as written
- dose: exact dose as written (e.g. '40mg', '1g')
- route: IV / oral / SC / topical / etc
- frequency: e.g. '1-0-1', 'TID', 'OD', 'SOS', '8 hourly'
- duration: if specified
- indication: if documented
- source_quote: exact text this was extracted from
- source_document: document name

IMPORTANT: Only extract what is explicitly written.
If dose is not written, set dose to null, not a guess.

DOCUMENT SECTION ({context}):
{text}

Return a JSON array of medication objects. If no medications found, return [].
"""


class MedicationExtractor:
    """
    Extracts structured medication lists from document chunks using Gemini.

    Two methods mirror the two points-in-time we care about:
      extract_admission_medications  – what the patient was on at/near admission
      extract_discharge_medications  – what they are going home with
    """

    def __init__(self, model: genai.GenerativeModel) -> None:
        self._model = model
        self._gemini = GeminiCallHandler(model=model)

    # ─── Public ──────────────────────────────────────────────────────────────

    async def extract_admission_medications(
        self, chunks: list[ExtractedDocument]
    ) -> list[Medication]:
        """
        Extract medications from admission-phase documents:
          ADMISSION_NOTE, ICU_CHART, NURSING_NOTES
        """
        relevant = self._filter_chunks(chunks, ADMISSION_DOC_TYPES)
        return await self._extract(relevant, context="admission")

    async def extract_discharge_medications(
        self, chunks: list[ExtractedDocument]
    ) -> list[Medication]:
        """
        Extract medications from discharge-phase documents:
          DISCHARGE_SUMMARY, MEDICATION_CHART (last entry), NURSING_NOTES (last day)
        """
        relevant = self._filter_chunks(chunks, DISCHARGE_DOC_TYPES)
        # Sort MEDICATION_CHART and NURSING_NOTES chunks so the latest come last
        # (highest chunk_index = most recent entry for the same doc_type)
        relevant = self._prioritise_last_entries(relevant)
        return await self._extract(relevant, context="discharge")

    # ─── Internal ────────────────────────────────────────────────────────────

    @staticmethod
    def _filter_chunks(
        chunks: list[ExtractedDocument], doc_types: frozenset[str]
    ) -> list[ExtractedDocument]:
        """Return chunks whose doc_type (case-insensitive) matches any entry in doc_types."""
        result: list[ExtractedDocument] = []
        for c in chunks:
            dt = c.doc_type.lower().replace("-", "_")
            if any(dt == t or t in dt for t in doc_types):
                result.append(c)
        return result

    @staticmethod
    def _prioritise_last_entries(
        chunks: list[ExtractedDocument],
    ) -> list[ExtractedDocument]:
        """
        For MEDICATION_CHART and NURSING_NOTES, prefer the latest chunk (highest
        chunk_index) to avoid reconciling against stale early medication charts.
        Other doc types are included unchanged.
        """
        priority_types = {"medication_chart", "nursing_notes"}
        by_type: dict[str, list[ExtractedDocument]] = {}
        others: list[ExtractedDocument] = []

        for c in chunks:
            dt = c.doc_type.lower()
            if any(pt in dt for pt in priority_types):
                by_type.setdefault(dt, []).append(c)
            else:
                others.append(c)

        result = list(others)
        for dt_chunks in by_type.values():
            # Sort by chunk_index in metadata; take the last N (3) to capture the
            # most recent entries while still giving context
            sorted_chunks = sorted(
                dt_chunks,
                key=lambda c: c.metadata.get("chunk_index", 0),
            )
            result.extend(sorted_chunks[-3:])
        return result

    async def _extract(
        self, chunks: list[ExtractedDocument], context: str
    ) -> list[Medication]:
        """Single Gemini extraction call over the filtered chunks."""
        if not chunks:
            logger.debug("MedicationExtractor [%s]: no relevant chunks", context)
            return []

        text = self._build_text(chunks)
        prompt = _EXTRACTION_PROMPT_TEMPLATE.format(context=context, text=text)

        try:
            gem_result = await self._gemini.call(
                prompt=prompt,
                operation_name=f"extract_medications:{context}",
                fallback_response={"medications": []},
            )
            if not gem_result.success:
                logger.warning(
                    "MedicationExtractor [%s]: Gemini call failed: %s", context, gem_result.error
                )
                return []
            data = gem_result.data

            # Normalise: Gemini sometimes wraps the array
            if isinstance(data, dict):
                data = (
                    data.get("medications")
                    or data.get("medication_list")
                    or data.get("items")
                    or []
                )

            meds: list[Medication] = []
            for item in data:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                try:
                    meds.append(
                        Medication(
                            name=str(item["name"]),
                            dose=item.get("dose"),
                            route=item.get("route"),
                            frequency=item.get("frequency"),
                            duration=item.get("duration"),
                            indication=item.get("indication"),
                            source_quote=item.get("source_quote"),
                            source_document=item.get("source_document"),
                        )
                    )
                except Exception as item_exc:
                    logger.warning("Skipping malformed medication item: %s", item_exc)

            logger.info(
                "MedicationExtractor [%s]: extracted %d medication(s)", context, len(meds)
            )
            return meds

        except json.JSONDecodeError as exc:
            logger.warning("MedicationExtractor JSON error [%s]: %s", context, exc)
            return []
        except Exception as exc:
            logger.error("MedicationExtractor Gemini call failed [%s]: %s", context, exc)
            return []

    @staticmethod
    def _build_text(chunks: list[ExtractedDocument]) -> str:
        """Concatenate chunk content with doc-type labels, bounded by MAX_EXTRACTION_CHARS."""
        parts: list[str] = []
        total = 0
        for c in chunks:
            label = f"[{c.doc_type.upper()}]"
            body = c.content
            if total + len(label) + len(body) > MAX_EXTRACTION_CHARS:
                rem = MAX_EXTRACTION_CHARS - total - len(label) - 2
                if rem > 50:
                    parts.append(f"{label}\n{body[:rem]}…")
                break
            parts.append(f"{label}\n{body}")
            total += len(label) + len(body) + 2
        return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# ReconciliationEngine
# ═══════════════════════════════════════════════════════════════════════════════

_REASON_SEARCH_SYSTEM: str = (
    "You are a clinical documentation assistant. "
    "Search clinical notes for documented reasons behind medication changes. "
    "Only cite explicit physician statements. Never infer or assume. "
    "Always respond with valid JSON."
)

_FUZZY_MATCH_SYSTEM: str = (
    "You are a clinical pharmacist. "
    "Determine whether two drug name strings refer to the same active molecule. "
    "Always respond with valid JSON."
)


class ReconciliationEngine:
    """
    Compares admission and discharge medication lists and produces a full
    reconciliation result with change classifications and reason lookups.
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)

        self._json_model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        self._gemini = GeminiCallHandler(model=self._json_model)

    # ─── Public ──────────────────────────────────────────────────────────────

    async def reconcile(
        self,
        admission_meds: list[Medication],
        discharge_meds: list[Medication],
        clinical_notes: list[ExtractedDocument],
        tracer: Optional["AgentTracer"] = None,
    ) -> ReconciliationResult:
        """
        Full reconciliation pipeline:

        1. Match admission ↔ discharge medications (fuzzy).
        2. Classify each as CONTINUED / MODIFIED / STOPPED / NEW.
        3. For MODIFIED / STOPPED / NEW: search clinical notes for reason.
        4. Un-explained changes → ReconciliationFlag.
        5. Insulin safety check → mandatory flag if any insulin present.
        6. Build diff table.
        """
        changes: list[MedicationChange] = []
        used_discharge_indices: set[int] = set()

        # ── Step 1 & 2: Match and classify ───────────────────────────────────
        for adm_med in admission_meds:
            match_idx, match_type = await self._find_match(
                adm_med, discharge_meds, used_discharge_indices
            )

            if match_idx is None:
                # Not in discharge → STOPPED
                changes.append(
                    MedicationChange(
                        medication=adm_med,
                        status="STOPPED",
                        admission_details=adm_med,
                        discharge_details=None,
                    )
                )
            else:
                used_discharge_indices.add(match_idx)
                dis_med = discharge_meds[match_idx]

                if match_type == "same":
                    # Same drug, same details → CONTINUED
                    changes.append(
                        MedicationChange(
                            medication=adm_med,
                            status="CONTINUED",
                            admission_details=adm_med,
                            discharge_details=dis_med,
                        )
                    )
                else:
                    # Same drug, different dose/route/freq → MODIFIED
                    changes.append(
                        MedicationChange(
                            medication=adm_med,
                            status="MODIFIED",
                            admission_details=adm_med,
                            discharge_details=dis_med,
                        )
                    )

        # New discharge medications not matched to any admission med
        for idx, dis_med in enumerate(discharge_meds):
            if idx not in used_discharge_indices:
                changes.append(
                    MedicationChange(
                        medication=dis_med,
                        status="NEW",
                        admission_details=None,
                        discharge_details=dis_med,
                    )
                )

        # ── Step 3: Reason search for non-CONTINUED changes ───────────────────
        notes_text = self._build_notes_text(clinical_notes)
        needs_reason = [c for c in changes if c.status in ("MODIFIED", "STOPPED", "NEW")]

        if needs_reason and notes_text:
            semaphore = asyncio.Semaphore(MAX_CONCURRENT_REASON_SEARCHES)

            async def _search(change: MedicationChange) -> MedicationChange:
                async with semaphore:
                    reason, source = await self._search_reason(
                        change.medication.name, change.status, notes_text
                    )
                    change.reason = reason
                    change.reason_source = source
                    return change

            updated = await asyncio.gather(
                *[_search(c) for c in needs_reason], return_exceptions=True
            )
            # Apply results back (gather preserves order)
            for original, result in zip(needs_reason, updated):
                if isinstance(result, MedicationChange):
                    original.reason = result.reason
                    original.reason_source = result.reason_source

        # ── Step 4: Flag undocumented changes ─────────────────────────────────
        all_flags: list[ReconciliationFlag] = []
        for change in changes:
            if change.status in ("MODIFIED", "STOPPED", "NEW") and not change.reason:
                flag = ReconciliationFlag(
                    medication_name=change.medication.name,
                    status=change.status,
                    message=(
                        f"Medication {change.medication.name!r} was {change.status} "
                        "with no documented clinical reason. "
                        "Pharmacist/clinician review required."
                    ),
                    severity="REVIEW_REQUIRED",
                )
                change.flag = flag
                all_flags.append(flag)

        # ── Step 5: Insulin safety check ──────────────────────────────────────
        all_meds = admission_meds + discharge_meds
        insulin_flag = _check_insulin(all_meds)
        if insulin_flag:
            all_flags.insert(0, insulin_flag)  # insulin flag always first

        # ── Step 6: Summary counts + diff table ───────────────────────────────
        counts: dict[str, int] = {"CONTINUED": 0, "MODIFIED": 0, "STOPPED": 0, "NEW": 0}
        for c in changes:
            counts[c.status] = counts.get(c.status, 0) + 1

        diff_table = _build_diff_table(changes)

        logger.info(
            "Reconciliation complete – CONTINUED=%d MODIFIED=%d STOPPED=%d NEW=%d flags=%d",
            counts.get("CONTINUED", 0),
            counts.get("MODIFIED", 0),
            counts.get("STOPPED", 0),
            counts.get("NEW", 0),
            len(all_flags),
        )

        if tracer is not None:
            from backend.agent.tracer import StepType
            review_flags = [f.message[:80] for f in all_flags if f.severity == "REVIEW_REQUIRED"]
            tracer.log_step(
                iteration=0,
                step_type=StepType.RECONCILE,
                reasoning=(
                    f"Reconciling {len(admission_meds)} admission med(s) with "
                    f"{len(discharge_meds)} discharge med(s)"
                ),
                action_chosen="reconciliation_engine.reconcile()",
                inputs={
                    "admission_count": len(admission_meds),
                    "discharge_count": len(discharge_meds),
                },
                result={
                    "continued": counts.get("CONTINUED", 0),
                    "modified": counts.get("MODIFIED", 0),
                    "stopped": counts.get("STOPPED", 0),
                    "new": counts.get("NEW", 0),
                    "flags": len(all_flags),
                },
                next_decision="Review flagged changes before discharge" if all_flags else "Reconciliation clean",
                duration_ms=0,
                flags_raised=review_flags,
                severity="WARNING" if all_flags else "INFO",
            )

        return ReconciliationResult(
            admission_medications=admission_meds,
            discharge_medications=discharge_meds,
            changes=changes,
            flags=all_flags,
            summary_counts=counts,
            diff_table=diff_table,
            insulin_flag=insulin_flag,
        )

    # ─── Matching ─────────────────────────────────────────────────────────────

    async def _find_match(
        self,
        adm_med: Medication,
        discharge_meds: list[Medication],
        used_indices: set[int],
    ) -> tuple[Optional[int], Optional[str]]:
        """
        Try to find a matching discharge medication for `adm_med`.

        Returns (index, match_type) where match_type is:
          "same"     – same drug, same dose/route/freq
          "modified" – same drug, different dose/route/freq
          None       – no match found
        """
        adm_norm = _normalize(adm_med.name)

        # Pass 1: exact normalised name match
        for idx, dis_med in enumerate(discharge_meds):
            if idx in used_indices:
                continue
            if _normalize(dis_med.name) == adm_norm:
                match_type = _classify_details(adm_med, dis_med)
                return idx, match_type

        # Pass 2: one name contains the other (after normalisation)
        candidates: list[tuple[int, Medication]] = []
        for idx, dis_med in enumerate(discharge_meds):
            if idx in used_indices:
                continue
            dis_norm = _normalize(dis_med.name)
            if adm_norm in dis_norm or dis_norm in adm_norm:
                candidates.append((idx, dis_med))

        if len(candidates) == 1:
            idx, dis_med = candidates[0]
            return idx, _classify_details(adm_med, dis_med)

        # Pass 3: Gemini fuzzy match for ambiguous cases (only if candidates > 1)
        if candidates:
            best = await self._gemini_fuzzy_match(adm_med, [d for _, d in candidates])
            if best is not None:
                idx = candidates[best][0]
                return idx, _classify_details(adm_med, candidates[best][1])

        return None, None

    async def _gemini_fuzzy_match(
        self, adm_med: Medication, candidates: list[Medication]
    ) -> Optional[int]:
        """
        Ask Gemini to select the best match from a list of candidates.
        Returns the 0-based index into `candidates`, or None if no confident match.
        """
        candidate_names = [{"index": i, "name": c.name} for i, c in enumerate(candidates)]
        prompt = (
            f"Are any of these discharge medications the same drug as:\n"
            f"ADMISSION MED: {adm_med.name}\n\n"
            f"CANDIDATES:\n{json.dumps(candidate_names, indent=2)}\n\n"
            "Return JSON: "
            '{"best_match_index": <integer or null>, "confidence": <0.0-1.0>, '
            '"reasoning": "<brief>"}'
        )
        try:
            gem_result = await self._gemini.call(
                prompt=prompt,
                operation_name="fuzzy_match",
                fallback_response={"best_match_index": None, "confidence": 0.0},
            )
            if gem_result.success:
                data = gem_result.data
                idx = data.get("best_match_index")
                confidence = float(data.get("confidence", 0))
                if idx is not None and confidence >= 0.75:
                    return int(idx)
        except Exception as exc:
            logger.warning("Gemini fuzzy match failed: %s", exc)
        return None

    # ─── Reason search ────────────────────────────────────────────────────────

    async def _search_reason(
        self, med_name: str, status: str, notes_text: str
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Search clinical notes for a documented reason why the medication was changed.

        Returns (reason_text, source) or (None, None) if not found.
        """
        prompt = (
            f"Search these clinical notes for a documented reason why medication "
            f"{med_name!r} was {status}. "
            "Look for explicit statements by physicians.\n\n"
            f"CLINICAL NOTES:\n{notes_text}\n\n"
            "Return JSON: "
            '{"reason_found": bool, "reason_text": <str or null>, "source": <str or null>}'
        )
        try:
            gem_result = await self._gemini.call(
                prompt=prompt,
                operation_name=f"reason_search:{med_name}",
                fallback_response={"reason_found": False, "reason_text": None, "source": None},
            )
            if gem_result.success:
                data = gem_result.data
                if data.get("reason_found") and data.get("reason_text"):
                    return str(data["reason_text"]), data.get("source")
        except Exception as exc:
            logger.warning("Reason search failed for '%s': %s", med_name, exc)
        return None, None

    # ─── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _build_notes_text(chunks: list[ExtractedDocument]) -> str:
        """Concatenate clinical note chunks for reason search."""
        relevant = [
            c for c in chunks
            if any(t in c.doc_type.lower() for t in CLINICAL_NOTE_TYPES)
        ]
        parts: list[str] = []
        total = 0
        for c in relevant:
            label = f"[{c.doc_type.upper()}]"
            body = c.content
            if total + len(label) + len(body) > MAX_NOTES_CHARS:
                rem = MAX_NOTES_CHARS - total - len(label) - 2
                if rem > 50:
                    parts.append(f"{label}\n{body[:rem]}…")
                break
            parts.append(f"{label}\n{body}")
            total += len(label) + len(body) + 2
        return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _classify_details(adm: Medication, dis: Medication) -> str:
    """
    Return "same" if dose/route/frequency are all identical (or both null),
    "modified" if any of them differ.
    """
    def _norm_val(v: Optional[str]) -> str:
        return (v or "").strip().lower()

    same = (
        _norm_val(adm.dose) == _norm_val(dis.dose)
        and _norm_val(adm.route) == _norm_val(dis.route)
        and _norm_val(adm.frequency) == _norm_val(dis.frequency)
    )
    return "same" if same else "modified"


def _check_insulin(medications: list[Medication]) -> Optional[ReconciliationFlag]:
    """
    If any insulin product is detected in the combined medication list, return a
    mandatory safety flag.  This flag is ALWAYS added regardless of whether the
    insulin is CONTINUED, MODIFIED, or NEW.
    """
    insulin_names = [
        m.name for m in medications if _INSULIN_PATTERN.search(m.name)
    ]
    if not insulin_names:
        return None

    names_str = ", ".join(dict.fromkeys(insulin_names))  # deduplicate, preserve order
    return ReconciliationFlag(
        medication_name=names_str,
        status="INSULIN_PRESENT",
        message=(
            f"Insulin present ({names_str}) — verify dose and timing with prescriber "
            "before discharge counselling."
        ),
        severity="WARNING",
    )


def _build_diff_table(changes: list[MedicationChange]) -> list[DiffTableRow]:
    """
    Build the structured diff table for frontend display.

    Format:
      {drug: "Inj. Meropenem 1g", change: "STOPPED", reason: "Not documented ⚑"}
      {drug: "Tab. DOLO 650mg",   change: "CONTINUED", reason: "N/A"}
      {drug: "Tab. Oflox TZ",     change: "NEW",       reason: "Documented: UTI treatment"}
    """
    rows: list[DiffTableRow] = []
    for change in changes:
        if change.status == "CONTINUED":
            reason_display = "N/A"
            flag_id = None
        elif change.reason:
            reason_display = f"Documented: {change.reason}"
            flag_id = None
        else:
            reason_display = "Not documented ⚑"
            flag_id = change.flag.flag_id if change.flag else None

        # Enrich the drug name with dose if available for better readability
        med = change.medication
        drug_display = med.name
        if med.dose and med.dose not in drug_display:
            drug_display = f"{drug_display} {med.dose}"

        rows.append(
            DiffTableRow(
                drug=drug_display,
                change=change.status,
                reason=reason_display,
                flag_id=flag_id,
            )
        )
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# Top-level convenience: run full reconciliation for a session
# ═══════════════════════════════════════════════════════════════════════════════

async def run_reconciliation(
    chunks: list[ExtractedDocument],
    model: genai.GenerativeModel,
    tracer: Optional["AgentTracer"] = None,
) -> ReconciliationResult:
    """
    Convenience function called from AgentLoop._run_medication_reconciliation.

    Extracts admission and discharge medications, then reconciles them.
    `model` is the already-configured GenerativeModel from the agent loop.
    """
    extractor = MedicationExtractor(model)
    engine = ReconciliationEngine()

    admission_meds, discharge_meds = await asyncio.gather(
        extractor.extract_admission_medications(chunks),
        extractor.extract_discharge_medications(chunks),
    )

    return await engine.reconcile(admission_meds, discharge_meds, chunks, tracer=tracer)
