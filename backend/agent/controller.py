"""
Hard control limits and agent orchestration controller.

Architecture
────────────
  AgentController.run_with_controls(loop)
    ├── wraps loop.run() in asyncio.wait_for(SESSION_TIMEOUT_SECONDS)
    ├── registers itself on the loop so it can be called each iteration
    ├── enforces: iteration cap, replan cap, token budget, session timeout
    └── compiles a PartialDischargeSummary on any hard stop

  AgentController.should_stop(state) → (bool, reason_str)
    Called by the loop at the start of every iteration.
    Checks all limits simultaneously and returns the first one triggered.

  IterationTracker
    Accumulates one IterationRecord per iteration.
    Computes progress metrics consumed by the SSE endpoint.

  PartialSummaryCompiler
    Builds a usable partial result from a mid-execution AgentState.

Module-level live status store (used by the SSE endpoint)
──────────────────────────────────────────────────────────
  update_live_status(session_id, status)  – AgentController calls this
  get_live_status(session_id)             – SSE endpoint polls this
  clear_live_status(session_id)           – called when session is closed
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

from backend.agent.state import AgentResult, AgentState, TraceEntry
from backend.config import (
    MAX_ITERATIONS,
    MAX_PLAN_STEPS,
    MAX_REPLAN_COUNT,
    MAX_TOTAL_TOKENS_PER_SESSION,
    SESSION_TIMEOUT_SECONDS,
    TOKEN_ECONOMY_THRESHOLD,
)

if TYPE_CHECKING:
    from backend.agent.loop import AgentLoop

logger = logging.getLogger(__name__)

# ── Rough token estimate per iteration (base + scaling with findings size) ────
_BASE_TOKENS_PER_ITER: int = 2500
_TOKENS_PER_FINDINGS_CHAR: float = 1 / 40  # 40 chars ≈ 1 token of context


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic models
# ═══════════════════════════════════════════════════════════════════════════════

class IterationRecord(BaseModel):
    """One entry in the iteration history — logged after every loop iteration."""

    iteration: int
    action: str
    success: bool = True
    duration_ms: float = 0.0
    flags_raised: int = 0
    tokens_estimate: int = 0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    note: str = ""


class IterationStatus(BaseModel):
    """
    Snapshot of iteration progress.

    Returned by GET /api/session/{session_id}/iterations and embedded in
    every SSE status event.
    """

    session_id: str
    current_iteration: int
    max_iterations: int = MAX_ITERATIONS
    remaining_iterations: int
    replan_count: int = 0
    max_replan_count: int = MAX_REPLAN_COUNT
    is_at_risk: bool = False          # True when > 80 % of cap used
    estimated_completion: float = 0.0  # 0.0 – 1.0 based on plan progress
    tokens_used: int = 0
    tokens_budget: int = MAX_TOTAL_TOKENS_PER_SESSION
    economy_mode: bool = False
    iteration_history: list[IterationRecord] = Field(default_factory=list)
    stop_reason: Optional[str] = None


class SessionLiveStatus(BaseModel):
    """
    Real-time status object pushed over the SSE stream every 500 ms.

    The `event` field drives how the frontend handles the message.
    """

    event: str = "iteration_update"   # "iteration_update" | "economy_mode" | "complete" | "error"
    session_id: str
    iteration: int = 0
    max_iterations: int = MAX_ITERATIONS
    current_step: str = ""
    progress_percent: float = 0.0
    flags_raised: int = 0
    tokens_used: int = 0
    economy_mode: bool = False
    is_complete: bool = False
    result_available: bool = False
    partial_result: bool = False
    stop_reason: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class PartialDischargeSummary(BaseModel):
    """
    Compiled from a mid-execution AgentState when the agent is hard-stopped.

    Every clinical section not yet visited contains a MissingField sentinel so
    the frontend can render gaps explicitly rather than displaying nothing.
    """

    header: str
    session_id: str
    is_partial: bool = True
    stop_reason: str = ""
    warning: str
    sections_completed: list[str] = Field(default_factory=list)
    sections_not_processed: list[str] = Field(default_factory=list)
    findings: dict[str, Any] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    partial_iteration: int = 0
    max_iterations: int = MAX_ITERATIONS


class ControlledResult(BaseModel):
    """
    Output of AgentController.run_with_controls().

    Wraps the underlying AgentResult with control-layer metadata.
    """

    session_id: str
    is_partial: bool = False
    stop_reason: str = "complete"
    partial_warning: Optional[str] = None
    total_iterations: int = 0
    total_tokens_estimated: int = 0
    replan_count: int = 0
    economy_mode_triggered: bool = False
    # The serialised AgentResult (or partial summary on hard stop)
    agent_result: Optional[dict[str, Any]] = None
    partial_summary: Optional[dict[str, Any]] = None
    iteration_history: list[IterationRecord] = Field(default_factory=list)
    # Observability
    trace_summary: Optional[dict[str, Any]] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level live status store (SSE feed)
# ═══════════════════════════════════════════════════════════════════════════════

_LIVE_STATUSES: dict[str, SessionLiveStatus] = {}
_ACTIVE_SESSIONS: set[str] = set()


def update_live_status(session_id: str, status: SessionLiveStatus) -> None:
    """Update the live status for a session.  Thread-safe via asyncio single-thread model."""
    _LIVE_STATUSES[session_id] = status


def get_live_status(session_id: str) -> Optional[SessionLiveStatus]:
    """Return the current live status for a session, or None if not found."""
    return _LIVE_STATUSES.get(session_id)


def clear_live_status(session_id: str) -> None:
    """Remove the live status entry for a closed session."""
    _LIVE_STATUSES.pop(session_id, None)


def get_active_session_count() -> int:
    """Return the number of currently-running agent sessions."""
    return len(_ACTIVE_SESSIONS)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. IterationTracker
# ═══════════════════════════════════════════════════════════════════════════════

class IterationTracker:
    """
    Accumulates per-iteration history and computes progress metrics.

    One instance per AgentController (and therefore per session).
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._history: list[IterationRecord] = []
        self._max_plan_steps: int = 1  # updated as the plan grows

    # ── Recording ────────────────────────────────────────────────────────────

    def record(
        self,
        iteration: int,
        action: str,
        success: bool = True,
        duration_ms: float = 0.0,
        flags_raised: int = 0,
        tokens_estimate: int = 0,
        note: str = "",
    ) -> None:
        self._history.append(
            IterationRecord(
                iteration=iteration,
                action=action,
                success=success,
                duration_ms=duration_ms,
                flags_raised=flags_raised,
                tokens_estimate=tokens_estimate,
                note=note,
            )
        )

    def update_max_plan_steps(self, n: int) -> None:
        """Called when the plan grows so estimated_completion stays meaningful."""
        if n > self._max_plan_steps:
            self._max_plan_steps = n

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def current_iteration(self) -> int:
        return self._history[-1].iteration if self._history else 0

    @property
    def remaining_iterations(self) -> int:
        return max(0, MAX_ITERATIONS - self.current_iteration)

    @property
    def is_at_risk(self) -> bool:
        """True when more than 80 % of the iteration cap has been consumed."""
        return self.current_iteration >= int(MAX_ITERATIONS * 0.8)

    @property
    def iteration_history(self) -> list[IterationRecord]:
        return list(self._history)

    def estimated_completion(self, state: AgentState) -> float:
        """
        0.0 – 1.0 estimate of overall progress.
        Based on fraction of plan steps that have been completed.
        """
        total = len(state.plan) or self._max_plan_steps
        done = len(state.completed_steps)
        return min(1.0, done / total) if total > 0 else 0.0

    # ── Status snapshot ───────────────────────────────────────────────────────

    def get_status(self, state: AgentState, stop_reason: Optional[str] = None) -> IterationStatus:
        return IterationStatus(
            session_id=self.session_id,
            current_iteration=state.iteration,
            max_iterations=MAX_ITERATIONS,
            remaining_iterations=max(0, MAX_ITERATIONS - state.iteration),
            replan_count=state.replan_count,
            max_replan_count=MAX_REPLAN_COUNT,
            is_at_risk=self.is_at_risk,
            estimated_completion=round(self.estimated_completion(state), 3),
            tokens_used=state.tokens_used_estimate,
            tokens_budget=MAX_TOTAL_TOKENS_PER_SESSION,
            economy_mode=state.tokens_used_estimate
            >= int(MAX_TOTAL_TOKENS_PER_SESSION * TOKEN_ECONOMY_THRESHOLD),
            iteration_history=list(self._history),
            stop_reason=stop_reason,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PartialSummaryCompiler
# ═══════════════════════════════════════════════════════════════════════════════

# Standard discharge summary sections — used to detect what was never reached
_REQUIRED_SECTIONS = [
    "patient_name", "mrn", "admission_date", "discharge_date",
    "principal_diagnosis", "discharge_medications", "allergies",
    "follow_up_instructions", "discharge_condition", "attending_physician",
    "secondary_diagnoses", "procedures_performed", "lab_summary",
    "vitals_at_discharge", "discharge_instructions",
]

_MISSING_SENTINEL = "[MISSING — Agent did not reach this section before stopping]"


class PartialSummaryCompiler:
    """
    Compiles whatever the agent has gathered so far into a labelled partial summary.

    Every section not yet processed receives a MissingField sentinel so the
    frontend can render gaps explicitly rather than silently omitting them.
    """

    def compile(self, state: AgentState, stop_reason: str = "unknown") -> PartialDischargeSummary:
        """
        Build a PartialDischargeSummary from a mid-execution AgentState.

        Parameters
        ──────────
        state       : The agent's current state (may be mid-execution).
        stop_reason : Why the agent was stopped (for the human-readable header).
        """
        completed = list(state.completed_steps)
        completed_actions = [
            s.action for s in state.plan if s.status in ("completed", "skipped")
        ]
        pending_actions = [
            s.action for s in state.plan if s.status in ("pending", "in_progress", "failed")
        ]

        # Identify which of the required clinical sections have data in findings
        found_sections = set(state.findings.keys())
        not_processed = [
            section for section in _REQUIRED_SECTIONS
            if not any(section in key for key in found_sections)
        ]

        header = (
            f"INCOMPLETE DRAFT — Agent stopped at iteration {state.iteration}/{MAX_ITERATIONS}. "
            f"Stop reason: {stop_reason}. "
            f"Sections not processed: {not_processed or 'none'}. "
            "Manual completion required."
        )
        warning = (
            "This is a PARTIAL discharge summary. "
            "The agent was stopped before completing all extraction steps. "
            "Sections marked [MISSING] require manual clinical entry. "
            "Do NOT use this draft without full clinician review and completion."
        )

        # Build a findings dict that fills in sentinel values for missing sections
        filled_findings = dict(state.findings)
        for section in not_processed:
            if section not in filled_findings:
                filled_findings[section] = _MISSING_SENTINEL

        logger.info(
            "[%s] PartialSummaryCompiler: %d section(s) found, %d missing, stop=%s",
            state.session_id,
            len(found_sections),
            len(not_processed),
            stop_reason,
        )

        return PartialDischargeSummary(
            header=header,
            session_id=state.session_id,
            stop_reason=stop_reason,
            warning=warning,
            sections_completed=list(found_sections),
            sections_not_processed=not_processed,
            findings=filled_findings,
            flags=list(state.flags),
            partial_iteration=state.iteration,
            max_iterations=MAX_ITERATIONS,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AgentController
# ═══════════════════════════════════════════════════════════════════════════════

class AgentController:
    """
    Wraps AgentLoop.run() and enforces all hard control limits.

    Limits enforced
    ───────────────
    a) Hard iteration cap  – stops when iteration >= MAX_ITERATIONS
    b) Replan limit        – blocks new replanning after MAX_REPLAN_COUNT replans
    c) Token budget        – economy mode at 90 %, hard stop at 100 %
    d) Session timeout     – asyncio.wait_for(SESSION_TIMEOUT_SECONDS)

    Usage
    ─────
        controller = AgentController(session_id="sess-123")
        loop = AgentLoop(documents=docs, session_id="sess-123")
        result: ControlledResult = await controller.run_with_controls(loop)
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.tracker = IterationTracker(session_id)
        self._compiler = PartialSummaryCompiler()
        self._timed_out: bool = False
        self._stop_reason: Optional[str] = None
        self._economy_mode: bool = False
        self._loop_ref: Optional["AgentLoop"] = None

        # Publish initial "connecting" status
        update_live_status(
            session_id,
            SessionLiveStatus(
                event="iteration_update",
                session_id=session_id,
                current_step="Initialising agent…",
            ),
        )

    # ── Public interface (called by the loop each iteration) ──────────────────

    def should_stop(self, state: AgentState) -> tuple[bool, str]:
        """
        Check all hard limits simultaneously.

        Returns (True, reason) as soon as any limit is triggered.
        Must be called at the START of every loop iteration (before executing
        the step) so the loop can break cleanly.

        Checks (in priority order):
          1. Session-timeout flag (set externally on asyncio.TimeoutError)
          2. Token budget exhausted
          3. Iteration cap
        """
        # 1. Timeout flag (set by run_with_controls on asyncio.TimeoutError)
        if self._timed_out:
            return True, "session_timeout"

        # 2. Token budget — hard stop at 100 %
        if state.tokens_used_estimate >= MAX_TOTAL_TOKENS_PER_SESSION:
            logger.warning(
                "[%s] HARD STOP: token budget exhausted (%d/%d estimated tokens)",
                self.session_id,
                state.tokens_used_estimate,
                MAX_TOTAL_TOKENS_PER_SESSION,
            )
            return True, "token_budget"

        # 3. Iteration cap
        if state.iteration >= MAX_ITERATIONS:
            logger.warning(
                "[%s] HARD STOP: maximum iterations (%d) reached",
                self.session_id,
                MAX_ITERATIONS,
            )
            return True, "iteration_cap"

        return False, ""

    @property
    def economy_mode(self) -> bool:
        """True when the token budget is above the economy threshold."""
        return self._economy_mode

    def check_replan_allowed(self, state: AgentState) -> bool:
        """
        Returns True if the agent is permitted to accept a new plan.

        When the replan limit is exhausted, the controller blocks new replanning
        and the loop executes only the remaining original-plan steps.
        """
        if state.replan_count >= MAX_REPLAN_COUNT:
            if state.replan_count == MAX_REPLAN_COUNT:
                # Log only once when the limit is first hit
                logger.warning(
                    "[%s] Replan limit reached (%d/%d) — "
                    "executing remaining original plan steps only",
                    self.session_id,
                    state.replan_count,
                    MAX_REPLAN_COUNT,
                )
            return False
        return True

    def record_iteration(
        self,
        state: AgentState,
        action: str,
        success: bool = True,
        duration_ms: float = 0.0,
    ) -> None:
        """
        Called by the loop after every executed iteration.

        Updates:
          • IterationTracker history
          • Estimated token usage in AgentState
          • Economy-mode flag
          • Module-level live status (for SSE)
        """
        # ── Estimate tokens for this iteration ───────────────────────────────
        findings_chars = len(json.dumps(state.findings, default=str))
        tokens_this_iter = _BASE_TOKENS_PER_ITER + int(
            findings_chars * _TOKENS_PER_FINDINGS_CHAR
        )
        state.tokens_used_estimate += tokens_this_iter

        # ── Record in tracker ─────────────────────────────────────────────────
        self.tracker.update_max_plan_steps(len(state.plan))
        self.tracker.record(
            iteration=state.iteration,
            action=action,
            success=success,
            duration_ms=duration_ms,
            flags_raised=len(state.flags),
            tokens_estimate=tokens_this_iter,
        )

        # ── Update economy mode flag ─────────────────────────────────────────
        economy_threshold = int(MAX_TOTAL_TOKENS_PER_SESSION * TOKEN_ECONOMY_THRESHOLD)
        was_economy = self._economy_mode
        self._economy_mode = state.tokens_used_estimate >= economy_threshold

        if self._economy_mode and not was_economy:
            logger.warning(
                "[%s] ECONOMY MODE ACTIVATED – token usage at %.0f%% of budget",
                self.session_id,
                100 * state.tokens_used_estimate / MAX_TOTAL_TOKENS_PER_SESSION,
            )
            state.flags.append(
                "[WARNING] Token budget >90% — non-critical verifications skipped"
            )

        # ── Push live status to SSE store ─────────────────────────────────────
        total_steps = len(state.plan) or 1
        completed = len(state.completed_steps)
        progress = min(100.0, 100 * completed / total_steps)

        update_live_status(
            self.session_id,
            SessionLiveStatus(
                event="economy_mode" if (self._economy_mode and not was_economy) else "iteration_update",
                session_id=self.session_id,
                iteration=state.iteration,
                current_step=action,
                progress_percent=round(progress, 1),
                flags_raised=len(state.flags),
                tokens_used=state.tokens_used_estimate,
                economy_mode=self._economy_mode,
                is_complete=False,
            ),
        )

    # ── Main entry point ─────────────────────────────────────────────────────

    async def run_with_controls(self, loop: "AgentLoop") -> ControlledResult:
        """
        Run the agent loop with all hard limits enforced.

        Flow
        ────
        1. Register this controller on the loop so it can call should_stop()
           and record_iteration() each iteration.
        2. Wrap loop.run() in asyncio.wait_for(SESSION_TIMEOUT_SECONDS).
        3. On normal completion → build ControlledResult from AgentResult.
        4. On timeout → compile PartialDischargeSummary from loop._state.
        5. On any other exception → compile partial + return error result.
        """
        _ACTIVE_SESSIONS.add(self.session_id)
        self._loop_ref = loop
        loop.controller = self   # type: ignore[attr-defined]

        # ── Create and wire the AgentTracer ───────────────────────────────────
        from backend.agent.tracer import AgentTracer, TraceFormatter, trace_store
        tracer = AgentTracer(session_id=self.session_id)
        loop._tracer = tracer   # type: ignore[attr-defined]

        try:
            agent_result: AgentResult = await asyncio.wait_for(
                loop.run(), timeout=SESSION_TIMEOUT_SECONDS
            )

            # ── Normal completion ─────────────────────────────────────────────
            stop_reason = agent_result.termination_reason or "complete"
            is_partial = stop_reason in ("max_iterations_reached", "consecutive_errors_exceeded")

            partial_warning: Optional[str] = None
            partial_summary_dict: Optional[dict[str, Any]] = None
            if is_partial:
                partial = self._compiler.compile(loop._state, stop_reason)
                partial_summary_dict = partial.model_dump()
                partial_warning = partial.warning
                logger.warning(
                    "[%s] Agent returned a partial result (reason=%s). "
                    "Summary may be incomplete.",
                    self.session_id, stop_reason,
                )

            self._push_complete_status(
                loop._state,
                stop_reason=stop_reason,
                is_partial=is_partial,
                result_available=True,
            )

            completion_status = "PARTIAL" if is_partial else "COMPLETE"
            trace_summary = TraceFormatter.format_summary(
                trace_store.get_all(self.session_id),
                session_id=self.session_id,
                completion_status=completion_status,
            ).model_dump(mode="json")

            return ControlledResult(
                session_id=self.session_id,
                is_partial=is_partial,
                stop_reason=stop_reason,
                partial_warning=partial_warning,
                total_iterations=agent_result.total_iterations,
                total_tokens_estimated=loop._state.tokens_used_estimate,
                replan_count=loop._state.replan_count,
                economy_mode_triggered=self._economy_mode,
                agent_result=agent_result.model_dump(mode="json"),
                partial_summary=partial_summary_dict,
                iteration_history=self.tracker.iteration_history,
                trace_summary=trace_summary,
            )

        except asyncio.TimeoutError:
            self._timed_out = True
            state = loop._state
            logger.error(
                "[%s] HARD STOP: session timed out after %.0fs at iteration %d",
                self.session_id,
                SESSION_TIMEOUT_SECONDS,
                state.iteration,
            )
            state.flags.append(
                f"[TIMEOUT] Agent stopped after {SESSION_TIMEOUT_SECONDS:.0f}s. "
                "Summary is incomplete."
            )
            partial = self._compiler.compile(state, "session_timeout")
            self._push_complete_status(
                state, stop_reason="session_timeout", is_partial=True, result_available=False
            )

            return ControlledResult(
                session_id=self.session_id,
                is_partial=True,
                stop_reason="session_timeout",
                partial_warning=partial.warning,
                total_iterations=state.iteration,
                total_tokens_estimated=state.tokens_used_estimate,
                replan_count=state.replan_count,
                economy_mode_triggered=self._economy_mode,
                partial_summary=partial.model_dump(),
                iteration_history=self.tracker.iteration_history,
                trace_summary=TraceFormatter.format_summary(
                    trace_store.get_all(self.session_id),
                    session_id=self.session_id,
                    completion_status="FAILED",
                ).model_dump(mode="json"),
            )

        except Exception as exc:
            logger.exception("[%s] AgentController: unhandled exception", self.session_id)
            state = loop._state
            partial = self._compiler.compile(state, "error")
            self._push_complete_status(
                state, stop_reason="error", is_partial=True, result_available=False
            )
            return ControlledResult(
                session_id=self.session_id,
                is_partial=True,
                stop_reason="error",
                partial_warning=f"Agent error: {exc}",
                total_iterations=state.iteration,
                total_tokens_estimated=state.tokens_used_estimate,
                replan_count=state.replan_count,
                economy_mode_triggered=self._economy_mode,
                partial_summary=partial.model_dump(),
                iteration_history=self.tracker.iteration_history,
                trace_summary=TraceFormatter.format_summary(
                    trace_store.get_all(self.session_id),
                    session_id=self.session_id,
                    completion_status="FAILED",
                ).model_dump(mode="json"),
            )

        finally:
            _ACTIVE_SESSIONS.discard(self.session_id)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _push_complete_status(
        self,
        state: AgentState,
        stop_reason: str,
        is_partial: bool,
        result_available: bool,
    ) -> None:
        """Push a final SSE event marking the session as complete."""
        update_live_status(
            self.session_id,
            SessionLiveStatus(
                event="complete",
                session_id=self.session_id,
                iteration=state.iteration,
                progress_percent=100.0 if not is_partial else min(
                    99.0,
                    100 * len(state.completed_steps) / max(len(state.plan), 1),
                ),
                flags_raised=len(state.flags),
                tokens_used=state.tokens_used_estimate,
                economy_mode=self._economy_mode,
                is_complete=True,
                result_available=result_available,
                partial_result=is_partial,
                stop_reason=stop_reason,
            ),
        )
