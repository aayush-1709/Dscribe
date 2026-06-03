"""
Typed discharge summary model.

Every clinical field is typed as Union[str, MissingField, PendingItem] rather
than plain str.  This is the central design decision that forces every consumer
of the summary to explicitly handle the three possible states of any field:

  str          – a verified clinical value from the source documents
  MissingField – the information could not be found in the source documents
  PendingItem  – the information exists but the result is not yet available

Defaults
────────
All fields default to MissingField(field_name=<field>) so that an empty
DischargeSummary is always "safe" – it never silently contains null or "N/A".

Serialisation
─────────────
DischargeSummary.model_dump() produces a dict where MissingField and
PendingItem values are serialised as nested dicts.  The frontend can inspect
the `_type` discriminator key to decide how to render each field.

from_compiled_summary(data)
────────────────────────────
Class method that maps the flat/nested dict produced by the agent's
compile_summary step into a typed DischargeSummary.  Unknown or unmapped keys
are silently ignored; missing keys keep the MissingField default.
"""

from __future__ import annotations

from typing import Annotated, Any, Union

from pydantic import BaseModel, Field

from backend.agent.guardrails import MissingField
from backend.agent.missing_data_handler import PendingItem

# ── Union alias used for every clinical field ─────────────────────────────────
# The discriminator tag "_type" lets callers identify the variant without
# isinstance() checks.

FieldValue = Union[str, MissingField, PendingItem]
ListFieldValue = list[FieldValue]


def _missing(name: str) -> MissingField:
    """Convenience factory for MissingField defaults."""
    return MissingField(field_name=name)


# ═══════════════════════════════════════════════════════════════════════════════
# Typed discharge summary
# ═══════════════════════════════════════════════════════════════════════════════

class DischargeSummary(BaseModel):
    """
    Typed representation of a compiled discharge summary.

    Every scalar field is Union[str, MissingField, PendingItem].
    List fields are list[Union[str, MissingField, PendingItem]].

    Defaults guarantee that every field is explicitly absent rather than
    silently null.
    """

    # ── Patient identity ──────────────────────────────────────────────────────
    patient_name: FieldValue = Field(
        default_factory=lambda: _missing("patient_name")
    )
    mrn: FieldValue = Field(
        default_factory=lambda: _missing("mrn")
    )
    date_of_birth: FieldValue = Field(
        default_factory=lambda: _missing("date_of_birth")
    )
    gender: FieldValue = Field(
        default_factory=lambda: _missing("gender")
    )
    blood_group: FieldValue = Field(
        default_factory=lambda: _missing("blood_group")
    )

    # ── Admission details ─────────────────────────────────────────────────────
    admission_date: FieldValue = Field(
        default_factory=lambda: _missing("admission_date")
    )
    discharge_date: FieldValue = Field(
        default_factory=lambda: _missing("discharge_date")
    )
    length_of_stay: FieldValue = Field(
        default_factory=lambda: _missing("length_of_stay")
    )
    discharge_type: FieldValue = Field(
        default_factory=lambda: _missing("discharge_type")
    )
    ward: FieldValue = Field(
        default_factory=lambda: _missing("ward")
    )
    attending_physician: FieldValue = Field(
        default_factory=lambda: _missing("attending_physician")
    )

    # ── Diagnoses ─────────────────────────────────────────────────────────────
    principal_diagnosis: FieldValue = Field(
        default_factory=lambda: _missing("principal_diagnosis")
    )
    secondary_diagnoses: ListFieldValue = Field(
        default_factory=lambda: [_missing("secondary_diagnoses")]
    )
    comorbidities: ListFieldValue = Field(
        default_factory=lambda: [_missing("comorbidities")]
    )

    # ── Hospital course ───────────────────────────────────────────────────────
    hospital_course: FieldValue = Field(
        default_factory=lambda: _missing("hospital_course")
    )

    # ── Procedures & investigations ───────────────────────────────────────────
    procedures: ListFieldValue = Field(
        default_factory=lambda: [_missing("procedures")]
    )
    investigations: FieldValue = Field(
        default_factory=lambda: _missing("investigations")
    )

    # ── Medications ───────────────────────────────────────────────────────────
    discharge_medications: ListFieldValue = Field(
        default_factory=lambda: [_missing("discharge_medications")]
    )
    allergies: ListFieldValue = Field(
        default_factory=lambda: [_missing("allergies")]
    )

    # ── Pending results ───────────────────────────────────────────────────────
    # These are specifically typed as PendingItem objects (not str) so the
    # frontend can distinguish them from actual results.
    pending_results: list[Union[PendingItem, MissingField]] = Field(
        default_factory=list
    )

    # ── Follow-up ─────────────────────────────────────────────────────────────
    follow_up_instructions: FieldValue = Field(
        default_factory=lambda: _missing("follow_up_instructions")
    )
    follow_up_date: FieldValue = Field(
        default_factory=lambda: _missing("follow_up_date")
    )
    follow_up_specialists: ListFieldValue = Field(
        default_factory=list
    )

    # ── Discharge ─────────────────────────────────────────────────────────────
    discharge_condition: FieldValue = Field(
        default_factory=lambda: _missing("discharge_condition")
    )
    discharge_instructions: FieldValue = Field(
        default_factory=lambda: _missing("discharge_instructions")
    )

    # ── Clinical flags (from agent loop) ─────────────────────────────────────
    clinical_flags: list[str] = Field(default_factory=list)
    lama_flag: bool = False

    # ── Metadata ─────────────────────────────────────────────────────────────
    summary_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_information: list[str] = Field(default_factory=list)
    draft_notice: str = (
        "DRAFT — This summary was AI-generated and requires clinician review "
        "before use in any clinical decision."
    )

    # ─── Class method: hydrate from agent dict ────────────────────────────────

    @classmethod
    def from_compiled_summary(cls, data: dict[str, Any]) -> DischargeSummary:
        """
        Build a typed DischargeSummary from the flat/nested dict produced by
        the agent's compile_summary step.

        Mapping strategy:
          1. Prefer values from the `discharge_summary` sub-key if present.
          2. Walk known field aliases (e.g. "name" → patient_name).
          3. Unmapped keys are ignored.
          4. Unmapped required fields keep their MissingField default.
          5. Values that are already MissingField-sentinel strings (start with
             "[MISSING") are kept as-is (they will render as missing in the UI).
        """
        # Normalise: extract the `discharge_summary` sub-dict if present
        ds: dict[str, Any] = data.get("discharge_summary", data)

        def _pick(*aliases: str) -> FieldValue:
            """Return the first non-placeholder value from `aliases`, or MissingField."""
            for alias in aliases:
                val = ds.get(alias)
                if val is None:
                    continue
                if isinstance(val, (MissingField, PendingItem)):
                    return val
                s = str(val).strip()
                if s and s.lower() not in ("null", "none", "n/a", "unknown", ""):
                    return s
            return _missing(aliases[0])

        def _pick_list(*aliases: str) -> ListFieldValue:
            """Return a list of FieldValue from the first non-empty alias."""
            for alias in aliases:
                val = ds.get(alias)
                if not val:
                    continue
                if isinstance(val, list):
                    result: ListFieldValue = []
                    for item in val:
                        if isinstance(item, (MissingField, PendingItem)):
                            result.append(item)
                        elif isinstance(item, dict):
                            # Medication / procedure dicts → serialise to str
                            name = item.get("name") or item.get("medication") or str(item)
                            result.append(name)
                        elif str(item).strip():
                            result.append(str(item))
                    return result if result else [_missing(alias)]
                elif isinstance(val, str) and val.strip():
                    return [val]
            return [_missing(aliases[0])]

        # Demographics sub-dict
        demo = ds.get("demographics", {}) if isinstance(ds.get("demographics"), dict) else {}
        adm = ds.get("admission_details", {}) if isinstance(ds.get("admission_details"), dict) else {}

        def _demo(*keys: str) -> FieldValue:
            for k in keys:
                v = demo.get(k) or ds.get(k)
                if v and str(v).strip().lower() not in ("null", "none", "n/a", "unknown", ""):
                    return str(v)
            return _missing(keys[0])

        def _adm(*keys: str) -> FieldValue:
            for k in keys:
                v = adm.get(k) or ds.get(k)
                if v and str(v).strip().lower() not in ("null", "none", "n/a", "unknown", ""):
                    return str(v)
            return _missing(keys[0])

        # Build pending_results from PendingItem objects if already in the dict
        raw_pending = ds.get("pending_results", [])
        pending_results: list[Union[PendingItem, MissingField]] = []
        if isinstance(raw_pending, list):
            for p in raw_pending:
                if isinstance(p, PendingItem):
                    pending_results.append(p)
                elif isinstance(p, dict) and p.get("test_name"):
                    pending_results.append(
                        PendingItem(
                            test_name=p["test_name"],
                            date_sent=p.get("date_sent"),
                            source_document=p.get("source_document"),
                            context_quote=p.get("context_quote"),
                        )
                    )
                elif isinstance(p, str) and p.strip():
                    pending_results.append(
                        PendingItem(test_name=p, context_quote="mentioned as pending")
                    )

        # Check for LAMA flag
        lama = False
        flags_raw = data.get("clinical_flags", [])
        all_flag_strs = " ".join(str(f) for f in flags_raw).lower()
        if "lama" in all_flag_strs or "against medical advice" in all_flag_strs:
            lama = True

        return cls(
            # Identity
            patient_name=_demo("name", "patient_name", "full_name"),
            mrn=_demo("mrn", "medical_record_number"),
            date_of_birth=_demo("dob", "date_of_birth", "date_of_birth"),
            gender=_demo("gender", "sex"),
            blood_group=_demo("blood_group", "blood_type"),
            # Admission
            admission_date=_adm("admission_date"),
            discharge_date=_adm("discharge_date"),
            length_of_stay=_adm("length_of_stay_days", "length_of_stay"),
            discharge_type=_adm("discharge_type"),
            ward=_adm("ward"),
            attending_physician=_pick("attending_physician", "physician"),
            # Diagnoses
            principal_diagnosis=_pick("principal_diagnosis", "primary_diagnosis"),
            secondary_diagnoses=_pick_list("secondary_diagnoses"),
            comorbidities=_pick_list("comorbidities"),
            # Clinical
            hospital_course=_pick("hospital_course"),
            procedures=_pick_list("procedures"),
            investigations=_pick("investigations"),
            # Medications
            discharge_medications=_pick_list("medications_at_discharge", "discharge_medications"),
            allergies=_pick_list("allergies"),
            # Pending
            pending_results=pending_results,
            # Follow-up
            follow_up_instructions=_pick("follow_up_plan", "follow_up_instructions"),
            follow_up_date=_pick("follow_up_date"),
            follow_up_specialists=_pick_list("follow_up_specialists"),
            # Discharge
            discharge_condition=_pick("discharge_condition"),
            discharge_instructions=_pick("discharge_instructions"),
            # Metadata
            clinical_flags=[str(f) for f in flags_raw],
            lama_flag=lama,
            summary_confidence=float(data.get("summary_confidence", 0.0)),
            missing_information=list(data.get("missing_information", [])),
        )

    # ─── Convenience ─────────────────────────────────────────────────────────

    def count_missing(self) -> int:
        """Count the number of fields that are still MissingField objects."""
        count = 0
        for field_name in self.model_fields:
            val = getattr(self, field_name)
            if isinstance(val, MissingField):
                count += 1
            elif isinstance(val, list):
                count += sum(1 for item in val if isinstance(item, MissingField))
        return count

    def count_pending(self) -> int:
        """Count the number of fields that are PendingItem objects."""
        count = 0
        for field_name in self.model_fields:
            val = getattr(self, field_name)
            if isinstance(val, PendingItem):
                count += 1
            elif isinstance(val, list):
                count += sum(1 for item in val if isinstance(item, PendingItem))
        return count
