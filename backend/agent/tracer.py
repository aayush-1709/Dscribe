"""
Observability system for the Dscribe agent.

This module is the single source of truth for all agent activity.

Public surface
──────────────
  StepType            – enum of all event types the tracer can record
  RichTraceEntry      – rich Pydantic model for one tracer event
  TraceSummary        – aggregated view over a full trace list
  TraceHealthReport   – completeness validation report
  AgentTracer         – records events; one instance per session
  TraceFormatter      – formats trace lists as human text / JSON / summary
  TraceStore          – in-memory store keyed by session_id
  trace_store         – module-level singleton (import and use directly)
  validate_trace_completeness() – health check helper

Naming note
───────────
The existing `TraceEntry` in `agent.state` is the lightweight model already
used in AgentState.trace.  This module defines `RichTraceEntry` — a richer
model with reasoning, inputs, result, and next_decision — stored separately
in `TraceStore`, not in `AgentState`.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════════
# StepType enum
# ═══════════════════════════════════════════════════════════════════════════════

class StepType(str, Enum):
    PLAN            = "PLAN"
    EXTRACT         = "EXTRACT"
    VERIFY          = "VERIFY"
    RECONCILE       = "RECONCILE"
    CONFLICT_CHECK  = "CONFLICT_CHECK"
    TOOL_CALL       = "TOOL_CALL"
    REPLAN          = "REPLAN"
    ESCALATION      = "ESCALATION"
    COMPILE         = "COMPILE"
    HARD_STOP       = "HARD_STOP"
    VALIDATION      = "VALIDATION"
    FLAG_RAISED     = "FLAG_RAISED"
    ERROR           = "ERROR"
    WARNING         = "WARNING"


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

class RichTraceEntry(BaseModel):
    """
    One fully-detailed trace event.

    The four observability fields (reasoning, action_chosen, inputs, result)
    are required for every entry — they form the auditable record of what the
    agent was thinking and doing at each step.
    """

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    iteration: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    step_type: StepType
    step_number: int          # monotonically increasing within a session

    # ── The 4 core observability fields ──────────────────────────────────────
    reasoning: str            # WHY: "I found 3 medication docs, will extract from each"
    action_chosen: str        # WHAT: "extract_field(medication_list, DRUG_CHART)"
    inputs: dict[str, Any]   # SENT: {doc_ids: [...], prompt_preview: "…"}
    result: dict[str, Any]   # GOT:  {status: success, items_found: 8, preview: "…"}
    next_decision: str        # NEXT: "Will now run medication reconciliation"

    # ── Metadata ─────────────────────────────────────────────────────────────
    duration_ms: int = 0
    tokens_used: int = 0
    cumulative_tokens: int = 0
    flags_raised: list[str] = Field(default_factory=list)
    severity: Literal["INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class TraceSummary(BaseModel):
    """Aggregated metrics over a complete trace list."""

    session_id: str
    total_steps: int = 0
    total_duration_ms: float = 0.0
    total_tokens: int = 0
    flags_by_type: dict[str, int] = Field(default_factory=dict)
    step_type_breakdown: dict[str, int] = Field(default_factory=dict)
    critical_moments: list[RichTraceEntry] = Field(default_factory=list)
    completion_status: str = "UNKNOWN"   # "COMPLETE" | "PARTIAL" | "FAILED"
    plan_steps_count: int = 0
    replan_count: int = 0
    error_count: int = 0
    warning_count: int = 0


class TraceHealthReport(BaseModel):
    """Output of validate_trace_completeness()."""

    session_id: str
    is_complete: bool
    total_entries: int
    iteration_gaps: list[int] = Field(default_factory=list)
    uncovered_flags: list[str] = Field(default_factory=list)
    missing_tool_results: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""


# ═══════════════════════════════════════════════════════════════════════════════
# TraceStore  (module-level singleton)
# ═══════════════════════════════════════════════════════════════════════════════

class TraceStore:
    """
    In-memory store mapping session_id → list[RichTraceEntry].

    Uses a plain dict — safe within asyncio's single-threaded execution model.
    Replace with Redis or a persistent store for multi-process deployments.
    """

    def __init__(self) -> None:
        self._data: dict[str, list[RichTraceEntry]] = {}

    def append(self, session_id: str, entry: RichTraceEntry) -> None:
        if session_id not in self._data:
            self._data[session_id] = []
        self._data[session_id].append(entry)

    def get_all(self, session_id: str) -> list[RichTraceEntry]:
        return list(self._data.get(session_id, []))

    def get_since(self, session_id: str, after_index: int) -> list[RichTraceEntry]:
        """Return all entries whose position is > after_index (0-based)."""
        all_entries = self._data.get(session_id, [])
        return list(all_entries[after_index:])

    def delete(self, session_id: str) -> None:
        self._data.pop(session_id, None)

    def session_count(self) -> int:
        return len(self._data)


# Module-level singleton — import and use directly
trace_store = TraceStore()


# ═══════════════════════════════════════════════════════════════════════════════
# AgentTracer
# ═══════════════════════════════════════════════════════════════════════════════

class AgentTracer:
    """
    One-per-session tracer.  Every step in the agent MUST go through this.

    Usage
    ─────
        tracer = AgentTracer(session_id="sess-abc")
        entry = tracer.log_step(
            iteration=1,
            step_type=StepType.EXTRACT,
            reasoning="Found 3 medication documents; extracting admission meds.",
            action_chosen="extract_admission_medications",
            inputs={"doc_ids": ["doc-1", "doc-2"], "prompt_preview": "Extract all…"},
            result={"items_found": 5, "status": "success"},
            next_decision="Will now reconcile medications.",
            duration_ms=1240,
            tokens_used=850,
        )
    """

    def __init__(
        self,
        session_id: str,
        store: Optional[TraceStore] = None,
    ) -> None:
        self.session_id = session_id
        self._store = store or trace_store
        self._step_counter: int = 0
        self._cumulative_tokens: int = 0

    # ── Public ────────────────────────────────────────────────────────────────

    def log_step(
        self,
        iteration: int,
        step_type: StepType,
        reasoning: str,
        action_chosen: str,
        inputs: dict[str, Any],
        result: dict[str, Any],
        next_decision: str,
        duration_ms: int = 0,
        tokens_used: int = 0,
        flags_raised: Optional[list[str]] = None,
        severity: Literal["INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO",
    ) -> RichTraceEntry:
        """
        Create and store a RichTraceEntry.  Returns the created entry.

        Auto-manages:
          step_number   – monotonically incremented
          cumulative_tokens – running total across all steps in this session
        """
        self._step_counter += 1
        self._cumulative_tokens += tokens_used

        # Automatically elevate severity for error/flag conditions
        if severity == "INFO":
            if flags_raised:
                severity = "WARNING"
            if result.get("error") or step_type in (StepType.ERROR, StepType.HARD_STOP):
                severity = "ERROR"

        entry = RichTraceEntry(
            session_id=self.session_id,
            iteration=iteration,
            step_type=step_type,
            step_number=self._step_counter,
            reasoning=reasoning,
            action_chosen=action_chosen,
            inputs=self._truncate_inputs(inputs),
            result=self._truncate_result(result),
            next_decision=next_decision,
            duration_ms=duration_ms,
            tokens_used=tokens_used,
            cumulative_tokens=self._cumulative_tokens,
            flags_raised=flags_raised or [],
            severity=severity,
        )
        self._store.append(self.session_id, entry)
        return entry

    @property
    def cumulative_tokens(self) -> int:
        return self._cumulative_tokens

    @property
    def step_count(self) -> int:
        return self._step_counter

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _truncate_inputs(inputs: dict[str, Any], max_chars: int = 500) -> dict[str, Any]:
        """Truncate long strings in the inputs dict for compact storage."""
        result: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, str) and len(v) > max_chars:
                result[k] = v[:max_chars] + "…"
            else:
                result[k] = v
        return result

    @staticmethod
    def _truncate_result(result: dict[str, Any], max_chars: int = 500) -> dict[str, Any]:
        """Truncate long strings in the result dict."""
        out: dict[str, Any] = {}
        for k, v in result.items():
            if isinstance(v, str) and len(v) > max_chars:
                out[k] = v[:max_chars] + "…"
            else:
                out[k] = v
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# TraceFormatter
# ═══════════════════════════════════════════════════════════════════════════════

_WIDE  = "═" * 43
_THIN  = "─" * 43


class TraceFormatter:
    """
    Converts a list of RichTraceEntry objects to human-readable text, JSON, or
    a TraceSummary.
    """

    # ── Human-readable ────────────────────────────────────────────────────────

    @staticmethod
    def format_human_readable(trace: list[RichTraceEntry]) -> str:
        """
        Returns a plain-text trace in the format:

        ═══════════════════════════════════════════
        STEP 1 [PLAN] — 14:23:01 — 1,240ms
        ═══════════════════════════════════════════
        REASONING: …
        ACTION: generate_plan()
        INPUTS: …
        RESULT: …
        NEXT: …
        ───────────────────────────────────────────
        ⚑ FLAGS RAISED: None
        TOKENS: 850 | CUMULATIVE: 850
        ═══════════════════════════════════════════
        """
        lines: list[str] = []
        for entry in trace:
            # Parse time from ISO timestamp
            try:
                ts = datetime.fromisoformat(entry.timestamp.replace("Z", "+00:00"))
                time_str = ts.strftime("%H:%M:%S")
            except Exception:
                time_str = entry.timestamp[:19]

            lines.append(_WIDE)
            lines.append(
                f"STEP {entry.step_number} [{entry.step_type.value}] "
                f"— {time_str} — {entry.duration_ms:,}ms"
            )
            if entry.severity not in ("INFO",):
                lines.append(f"⚠  SEVERITY: {entry.severity}")
            lines.append(_WIDE)
            lines.append(f"REASONING: {entry.reasoning}")
            lines.append("")
            lines.append(f"ACTION: {entry.action_chosen}")
            lines.append("")
            lines.append(f"INPUTS: {_compact_json(entry.inputs)}")
            lines.append("")
            lines.append(f"RESULT: {_compact_json(entry.result)}")
            lines.append("")
            lines.append(
                f"NEXT: {entry.next_decision or '(not specified)'}"
            )
            lines.append(_THIN)
            flags_str = (
                "\n         ".join(entry.flags_raised)
                if entry.flags_raised
                else "None"
            )
            lines.append(f"⚑ FLAGS RAISED: {flags_str}")
            lines.append(
                f"TOKENS: {entry.tokens_used:,} | CUMULATIVE: {entry.cumulative_tokens:,}"
            )
            lines.append(_WIDE)
            lines.append("")

        if not lines:
            return "(no trace entries recorded)"
        return "\n".join(lines)

    # ── JSON ─────────────────────────────────────────────────────────────────

    @staticmethod
    def format_json(trace: list[RichTraceEntry]) -> dict[str, Any]:
        return {
            "total_entries": len(trace),
            "entries": [e.model_dump(mode="json") for e in trace],
        }

    # ── Summary ───────────────────────────────────────────────────────────────

    @staticmethod
    def format_summary(
        trace: list[RichTraceEntry],
        session_id: str = "",
        completion_status: str = "UNKNOWN",
    ) -> TraceSummary:
        if not trace:
            return TraceSummary(session_id=session_id, completion_status=completion_status)

        total_tokens = sum(e.tokens_used for e in trace)
        total_duration = sum(e.duration_ms for e in trace)

        flags_by_type: dict[str, int] = {}
        for entry in trace:
            for flag in entry.flags_raised:
                key = flag[:40]
                flags_by_type[key] = flags_by_type.get(key, 0) + 1

        step_type_breakdown: dict[str, int] = {}
        for entry in trace:
            k = entry.step_type.value
            step_type_breakdown[k] = step_type_breakdown.get(k, 0) + 1

        critical_moments = [
            e for e in trace if e.severity in ("WARNING", "ERROR", "CRITICAL")
        ]

        return TraceSummary(
            session_id=session_id or (trace[0].session_id if trace else ""),
            total_steps=len(trace),
            total_duration_ms=total_duration,
            total_tokens=total_tokens,
            flags_by_type=flags_by_type,
            step_type_breakdown=step_type_breakdown,
            critical_moments=critical_moments,
            completion_status=completion_status,
            plan_steps_count=step_type_breakdown.get(StepType.PLAN.value, 0),
            replan_count=step_type_breakdown.get(StepType.REPLAN.value, 0),
            error_count=step_type_breakdown.get(StepType.ERROR.value, 0),
            warning_count=len([e for e in trace if e.severity in ("WARNING", "CRITICAL")]),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TraceHealthValidator
# ═══════════════════════════════════════════════════════════════════════════════

def validate_trace_completeness(
    session_id: str,
    trace: list[RichTraceEntry],
    agent_flags: Optional[list[str]] = None,
) -> TraceHealthReport:
    """
    Check a trace for common completeness issues.

    Checks:
      - Every iteration number has at least one entry.
      - No gaps in iteration sequence.
      - All flags in agent_state.flags appear in at least one trace entry.
      - All TOOL_CALL entries have a corresponding result entry.

    Never raises — always returns a TraceHealthReport.
    """
    warnings: list[str] = []

    if not trace:
        return TraceHealthReport(
            session_id=session_id,
            is_complete=False,
            total_entries=0,
            warnings=["Trace is empty"],
            summary="Trace is completely empty.",
        )

    # ── Check for iteration gaps ──────────────────────────────────────────────
    iterations_seen = sorted({e.iteration for e in trace})
    iteration_gaps: list[int] = []
    if iterations_seen:
        for i in range(iterations_seen[0], iterations_seen[-1] + 1):
            if i not in iterations_seen:
                iteration_gaps.append(i)
    if iteration_gaps:
        warnings.append(f"Iteration gaps found at: {iteration_gaps}")

    # ── Check flag coverage ───────────────────────────────────────────────────
    trace_flags: set[str] = set()
    for entry in trace:
        trace_flags.update(entry.flags_raised)

    uncovered_flags: list[str] = []
    if agent_flags:
        for flag in agent_flags:
            if not any(flag[:30] in tf for tf in trace_flags):
                uncovered_flags.append(flag[:60])
    if uncovered_flags:
        warnings.append(
            f"{len(uncovered_flags)} flag(s) in agent state not found in trace"
        )

    # ── Check tool call completeness ──────────────────────────────────────────
    tool_call_steps = [
        e.step_number for e in trace if e.step_type == StepType.TOOL_CALL
    ]
    # A tool call is considered complete if the result dict contains a "status"
    # or "success" key (not just an empty dict)
    missing_tool_results = [
        str(step) for step in tool_call_steps
        if not any(
            e.step_number == step
            and ("status" in e.result or "success" in e.result)
            for e in trace
        )
    ]
    if missing_tool_results:
        warnings.append(
            f"Tool call steps without results: {missing_tool_results[:10]}"
        )

    is_complete = (
        not iteration_gaps
        and not uncovered_flags
        and not missing_tool_results
    )

    summary_parts = [
        f"{len(trace)} entries recorded",
        f"{len(iterations_seen)} iteration(s)",
    ]
    if warnings:
        summary_parts.append(f"{len(warnings)} health warning(s)")
    else:
        summary_parts.append("trace looks complete")

    return TraceHealthReport(
        session_id=session_id,
        is_complete=is_complete,
        total_entries=len(trace),
        iteration_gaps=iteration_gaps,
        uncovered_flags=uncovered_flags,
        missing_tool_results=missing_tool_results,
        warnings=warnings,
        summary="; ".join(summary_parts) + ".",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _compact_json(obj: Any, max_len: int = 200) -> str:
    """Compact single-line JSON, truncated to max_len."""
    try:
        s = json.dumps(obj, default=str, separators=(",", ":"))
    except Exception:
        s = str(obj)
    if len(s) > max_len:
        return s[:max_len] + "…"
    return s


# ── Convenience: map loop action strings → StepType ──────────────────────────

ACTION_TO_STEP_TYPE: dict[str, StepType] = {
    "plan":                     StepType.PLAN,
    "replan":                   StepType.REPLAN,
    "compile_summary":          StepType.COMPILE,
    "HARD_STOP":                StepType.HARD_STOP,
    "validation":               StepType.VALIDATION,
    "conflict_detection":       StepType.CONFLICT_CHECK,
    "medication_reconciliation": StepType.RECONCILE,
    "escalation":               StepType.ESCALATION,
    "drug_interaction_check":   StepType.TOOL_CALL,
    "escalate_for_review":      StepType.ESCALATION,
    "extract_field":            StepType.EXTRACT,
    "check_conflict":           StepType.CONFLICT_CHECK,
    "tool_decision":            StepType.TOOL_CALL,
    "tool_guard":               StepType.TOOL_CALL,
    "error":                    StepType.ERROR,
}
