"""
Pydantic v2 data models for every object that crosses a layer boundary inside
the agent loop.  Kept in one file so imports never form a cycle.

Hierarchy:
  ExtractedDocument  → raw input to the agent
  PlanStep           → a single node in the execution plan
  Plan               → the full ordered plan + Gemini's reasoning
  ToolResult         → output of executing one PlanStep
  ClinicalFlag       → structured clinical flag (LAMA, med conflict, …)
  TraceEntry         → one observability record per iteration
  AgentState         → mutable runtime state of the loop
  AgentResult        → serialisable final output returned by AgentLoop.run()
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ─── Input document ──────────────────────────────────────────────────────────

class ExtractedDocument(BaseModel):
    """
    One chunk of patient documentation fed into the agent.

    doc_type is the key the agent uses to decide which documents to target in
    each plan step, so it must be a meaningful label (e.g. "admission_record",
    "consultation_sheet", "lab_report", "medication_chart", "discharge_note").
    """

    doc_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this chunk",
    )
    doc_type: str = Field(
        description="Semantic label describing the document type"
    )
    content: str = Field(
        description="Full text content of the document chunk"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata (page number, source filename, OCR confidence …)",
    )
    # Confidence that the OCR / extraction pipeline produced clean text
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


# ─── Plan ────────────────────────────────────────────────────────────────────

class PlanStep(BaseModel):
    """
    A single node in the agent's execution plan.

    `action` is a free-form snake_case string decided by Gemini during the plan
    phase – it is NOT constrained to a fixed enum, which is what makes this loop
    non-hardcoded.  Examples: "extract_demographics", "reconcile_medications",
    "flag_lama_discharge", "compile_summary".

    `status` drives the main while-loop termination check.
    """

    step: int = Field(description="Ordinal position; lower steps run first")
    action: str = Field(description="What the agent will do in this step")
    target_docs: list[str] = Field(
        default_factory=list,
        description="doc_type values whose content should be passed to Gemini for this step",
    )
    description: str = Field(
        default="",
        description="Human-readable explanation of what this step extracts or checks",
    )
    status: Literal["pending", "in_progress", "completed", "skipped", "failed"] = (
        "pending"
    )


class Plan(BaseModel):
    """Full execution plan returned by the planning phase."""

    plan: list[PlanStep]
    reasoning: str = Field(
        description="Gemini's explanation of why this plan was chosen given the available documents"
    )


# ─── Tool / step results ─────────────────────────────────────────────────────

class ClinicalFlag(BaseModel):
    """
    A structured clinical warning surfaced during extraction.

    Kept separate from the raw `flags: list[str]` in AgentState so the API can
    return rich, machine-readable flag objects rather than plain strings.
    """

    flag_type: str = Field(
        description="Category: LAMA | medication_conflict | abnormal_lab | pending_result | allergy_conflict | other"
    )
    severity: Literal["critical", "warning", "info"] = "warning"
    description: str = Field(description="Clinician-facing explanation of the flag")
    details: dict[str, Any] = Field(default_factory=dict)
    source_step: Optional[int] = None


class ToolResult(BaseModel):
    """
    Output of executing a single PlanStep.

    `data` holds everything Gemini extracted – its shape is dynamic because each
    action produces different keys.  The agent accumulates these into
    AgentState.findings keyed by action name.

    `flags` contains human-readable flag strings that will be appended to
    AgentState.flags; `structured_flags` contains the typed ClinicalFlag objects.
    """

    step: int
    action: str
    success: bool
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Extracted clinical data (schema varies per action)",
    )
    flags: list[str] = Field(
        default_factory=list,
        description="Short human-readable flag strings for AgentState.flags",
    )
    structured_flags: list[ClinicalFlag] = Field(
        default_factory=list,
        description="Typed flag objects for rich API responses",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str = Field(default="")
    error: Optional[str] = None
    raw_response: Optional[str] = None


# ─── Observability ───────────────────────────────────────────────────────────

class TraceEntry(BaseModel):
    """
    One observability record emitted on *every single iteration* of the loop.

    The trace array on AgentState is the single source of truth for debugging,
    auditing, and (later) the UI's live progress feed.
    """

    iteration: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    action: str
    step: Optional[int] = None
    # Short summaries of what went in / came out (avoids storing full payloads)
    input_summary: str = ""
    output_summary: str = ""
    flags_raised: list[str] = Field(default_factory=list)
    gemini_calls: int = 0
    duration_ms: Optional[float] = None
    error: Optional[str] = None


# ─── Mutable runtime state ───────────────────────────────────────────────────

class AgentState(BaseModel):
    """
    Full mutable state of the agent across every iteration.

    This is intentionally a *flat* structure so it can be serialised to JSON at
    any point for persistence or streaming to the frontend.

    The dict representation matches exactly what the user spec requires:
    {
        "iteration": int,
        "plan": list,
        "completed_steps": list,
        "findings": dict,
        "flags": list,
        "trace": list
    }
    """

    session_id: str = ""
    iteration: int = 0

    # The live plan – PlanStep.status is mutated as steps execute
    plan: list[PlanStep] = Field(default_factory=list)

    # Step numbers (PlanStep.step) that have been executed (success or skipped)
    completed_steps: list[int] = Field(default_factory=list)

    # Accumulated clinical findings keyed by action name
    findings: dict[str, Any] = Field(default_factory=dict)

    # All raised flag strings (appended from every ToolResult)
    flags: list[str] = Field(default_factory=list)

    # Typed flag objects for rich downstream consumption
    structured_flags: list[ClinicalFlag] = Field(default_factory=list)

    # Full observability trace – one entry per iteration
    trace: list[TraceEntry] = Field(default_factory=list)

    # Termination bookkeeping
    terminated: bool = False
    termination_reason: Optional[str] = None

    # Count of consecutive Gemini failures (reset on success)
    consecutive_errors: int = 0

    # Number of times the agent has accepted a new plan from the replanner
    replan_count: int = 0

    # Estimated total token usage across all Gemini calls in this session
    # (rough: (prompt_chars + response_chars) / 4 per call, accumulated)
    tokens_used_estimate: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the canonical dict shape for logging / API responses."""
        return {
            "iteration": self.iteration,
            "plan": [s.model_dump() for s in self.plan],
            "completed_steps": self.completed_steps,
            "findings": self.findings,
            "flags": self.flags,
            "trace": [t.model_dump() for t in self.trace],
        }


# ─── Final output ────────────────────────────────────────────────────────────

class AgentResult(BaseModel):
    """
    Serialisable final output returned by AgentLoop.run().

    This is the object that the FastAPI endpoint will return to the frontend.
    `compiled_summary` is None only if the agent was interrupted before it could
    run the compile_summary step.

    `validation_result` holds the serialised ValidationResult from the
    no-fabrication guardrail pass that runs after compile_summary.  It is stored
    as a plain dict (ValidationResult.model_dump()) to avoid a circular import
    between state.py and guardrails.py.
    """

    session_id: str
    success: bool
    findings: dict[str, Any]
    flags: list[str]
    structured_flags: list[ClinicalFlag] = Field(default_factory=list)
    trace: list[TraceEntry]
    total_iterations: int
    termination_reason: str
    compiled_summary: Optional[dict[str, Any]] = None
    # Serialised ValidationResult – populated by the guardrail post-processing step
    validation_result: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Guardrail validation output.  Contains: total_fields, verified_count, "
            "missing_count, inferred_count, conflict_count, missing_fields, "
            "inference_flags, conflict_flags, validated_summary, guardrail_flags."
        ),
    )
    # Serialised MissingDataReport – populated by Phase 4 of the agent loop
    missing_data_report: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Missing / pending data report.  Contains: pending_items, missing_sections, "
            "field_errors, total_issues, critical_issue_count, human_readable narrative, "
            "and flag_strings for UI display."
        ),
    )
    # Serialised DischargeSummary – typed model with Union[str, MissingField, PendingItem] fields
    typed_summary: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Fully-typed DischargeSummary with MissingField/PendingItem sentinels "
            "replacing absent values.  Frontend uses this for explicit rendering."
        ),
    )
    # Serialised ReconciliationResult – populated by the medication_reconciliation step
    reconciliation_result: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Medication reconciliation output.  Contains: admission_medications, "
            "discharge_medications, changes (CONTINUED/MODIFIED/STOPPED/NEW), "
            "flags (ReconciliationFlag), summary_counts, diff_table, insulin_flag."
        ),
    )
    # Serialised ConflictSummary – populated by the conflict_detection step
    conflict_summary: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Cross-document conflict detection output.  Contains: total_conflicts, "
            "high_severity, medium_severity, low_severity, conflicts_by_type dict, "
            "and all_conflicts list (each with values, flag_message, resolution=null, "
            "clinician_action_required=true)."
        ),
    )
    error: Optional[str] = None
