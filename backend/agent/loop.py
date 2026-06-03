"""
AgentLoop – the core agentic execution engine.

Architecture overview
─────────────────────
                       ┌──────────────┐
  documents ──────────▶│  AgentLoop   │
  session_id          │  .run()       │──── AgentResult
                       └──────┬───────┘
                               │
             ┌─────────────────▼──────────────────────┐
             │           PHASE 1: _plan()              │
             │   Planner.generate_plan(documents)      │
             │   → list[PlanStep] stored in state      │
             └─────────────────┬──────────────────────┘
                               │
             ┌─────────────────▼──────────────────────┐
             │      PHASE 2: while not _should_terminate│
             │                                         │
             │  ┌──────────────────────────────────┐   │
             │  │ pick next pending PlanStep       │   │
             │  │ _execute_step(step)              │   │
             │  │   ↓ Gemini extracts clinical data│   │
             │  │ update state.findings + flags    │   │
             │  │ _emit_trace()  ← EVERY iteration │   │
             │  │ _replan(last_result)              │   │
             │  │   ↓ Gemini decides next move     │   │
             │  │ merge any new steps into plan    │   │
             │  └──────────────────────────────────┘   │
             │                                         │
             └─────────────────┬──────────────────────┘
                               │
             ┌─────────────────▼──────────────────────┐
             │     Termination (first condition met)   │
             │  • All plan steps completed             │
             │  • MAX_ITERATIONS reached               │
             │  • Gemini returned compile_summary      │
             └─────────────────┬──────────────────────┘
                               │
                          AgentResult

Key design decisions
────────────────────
1.  Not a hardcoded pipeline  – the plan and every replanning decision come from
    Gemini.  The caller only supplies raw documents.

2.  Async throughout  – every Gemini call uses generate_content_async so the
    FastAPI event loop is never blocked.

3.  Trace on every iteration  – _emit_trace() is called unconditionally, even on
    errors, to guarantee full observability.

4.  Consecutive error guard  – if Gemini fails MAX_CONSECUTIVE_ERRORS times in a
    row, the loop aborts gracefully rather than spinning forever.

5.  Document matching is fuzzy  – a step that targets "lab_report" will also match
    "lab_report_day3" because the search is substring-based.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import google.generativeai as genai

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_TEMPERATURE,
    MAX_CONSECUTIVE_ERRORS,
    MAX_ITERATIONS,
    MODEL_NAME,
)
from backend.agent.state import (
    AgentResult,
    AgentState,
    ClinicalFlag,
    ExtractedDocument,
    Plan,
    PlanStep,
    ToolResult,
    TraceEntry,
)
from backend.agent.planner import Planner
from backend.agent.prompts import (
    SYSTEM_PROMPT,
    build_compile_prompt,
    build_execute_prompt,
)
from backend.agent.guardrails import SummaryValidator
from backend.agent.missing_data_handler import (
    FieldValidator,
    MissingDataHandler,
    REQUIRED_SECTIONS,
)
from backend.models.discharge_summary import DischargeSummary
from backend.agent.medication_reconciliation import (
    TRIGGER_DOC_TYPES,
    run_reconciliation,
)
from backend.agent.conflict_detector import ConflictDetector, ConflictSummary
from backend.agent.tools import ToolRegistry, TOOL_DESCRIPTIONS
from backend.agent.tools.base import ToolCallResult as ToolCallResultType
from backend.agent.resilience import GeminiCallHandler, CLINICAL_EXTRACTION_FALLBACK, ToolExecutionGuard
from backend.config import MAX_PLAN_STEPS

logger = logging.getLogger(__name__)


class AgentLoop:
    """
    Orchestrates the full agentic cycle for one discharge summary session.

    Usage
    ─────
        loop = AgentLoop(documents=chunks, session_id="session-xyz")
        result: AgentResult = await loop.run()

    Thread-safety: each AgentLoop instance owns its own state and model client,
    so multiple loops can run concurrently without sharing mutable objects.
    """

    def __init__(self, documents: list[ExtractedDocument], session_id: str) -> None:
        """
        Parameters
        ──────────
        documents   : All extracted document chunks for this patient session.
                      The agent derives its plan entirely from these objects.
        session_id  : Opaque identifier used for logging and the AgentResult.
        """
        self.documents = documents
        self.session_id = session_id

        # Validate that the API key is present before making any calls
        if not GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )

        # Configure the Gemini client.  The system_instruction is injected once
        # here so it persists across every generate_content_async call without
        # being included in the user-facing prompt text.
        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=SYSTEM_PROMPT,
            generation_config=genai.GenerationConfig(
                # Structured JSON output – Gemini will always return parseable JSON
                response_mime_type="application/json",
                # Low temperature → deterministic, clinically conservative output
                temperature=GEMINI_TEMPERATURE,
            ),
        )

        # Planner owns all Gemini calls that produce planning decisions
        self._planner = Planner(self._model)

        # Guardrail validator – runs after compile_summary to verify every field
        self._validator = SummaryValidator()

        # Missing / pending data handler – Phase 4 of the loop
        self._missing_handler = MissingDataHandler()
        self._field_validator = FieldValidator()

        # Initialise fresh agent state for this session
        self._state = AgentState(session_id=session_id)

        # Holds the ReconciliationResult dict once the reconciliation step runs
        self._reconciliation_result: Optional[dict[str, Any]] = None

        # Holds the ConflictSummary dict once the conflict_detection step runs
        self._conflict_summary: Optional[dict[str, Any]] = None

        # Conflict detector – used in the conflict_detection plan step
        self._conflict_detector = ConflictDetector()

        # Tool registry – holds all agent-callable tools
        self._tool_registry = ToolRegistry()

        # Guards the hard-rule drug-interaction check so it runs at most once
        self._drug_interaction_checked: bool = False

        # Resilience wrapper for every Gemini call in the loop
        self._gemini = GeminiCallHandler(model=self._model)

        # Safety wrapper for all tool invocations
        self._tool_guard = ToolExecutionGuard()

        # AgentController — injected by the caller after construction.
        # When set, it enforces hard limits (iteration cap, token budget, etc.)
        # and provides real-time SSE status updates.
        # Type annotation deferred to avoid circular import at module load time.
        self.controller: "Any" = None  # Optional[AgentController]

        # AgentTracer — injected by the caller (typically AgentController) after
        # construction.  When set, every _emit_trace() call also logs to the
        # rich RichTraceEntry store for the full observability trace.
        self._tracer: "Any" = None  # Optional[AgentTracer]

    # ─── Public entry point ─────────────────────────────────────────────────

    async def run(self) -> AgentResult:
        """
        Execute the full agent loop and return the final result.

        Flow:
          1. Plan  – Gemini analyses available documents and creates a step plan.
          2. Loop  – while not terminated:
               a. Pick next pending step.
               b. Execute it (Gemini extracts clinical data).
               c. Accumulate findings and flags.
               d. Emit trace entry (mandatory on every iteration).
               e. Replan – Gemini decides if the remaining plan needs adjustment.
          3. Return AgentResult with all accumulated data and the trace.

        All exceptions are caught; on failure an AgentResult with success=False
        and the error message is returned so the caller always gets a usable object.
        """
        logger.info("[%s] AgentLoop.run() starting – %d documents", self.session_id, len(self.documents))

        try:
            # ── PHASE 1: PLAN ────────────────────────────────────────────────
            plan_start = time.monotonic()
            plan = await self._plan()
            plan_duration = (time.monotonic() - plan_start) * 1000

            self._state.plan = plan.plan

            # ── Mandatory medication_reconciliation step injection ─────────────
            # If the session contains medication or discharge documents and the
            # planner did not include a reconciliation step, inject one before
            # compile_summary.  This guarantees the step always runs for relevant
            # sessions without hardcoding it into the planner prompt.
            has_trigger_docs = any(
                d.doc_type.lower() in TRIGGER_DOC_TYPES for d in self.documents
            )
            already_planned = any(
                s.action == "medication_reconciliation" for s in self._state.plan
            )
            if has_trigger_docs and not already_planned:
                compile_step = next(
                    (s for s in self._state.plan if s.action == "compile_summary"),
                    None,
                )
                insert_before = (
                    compile_step.step if compile_step
                    else max((s.step for s in self._state.plan), default=0) + 1
                )
                recon_step = PlanStep(
                    step=insert_before,
                    action="medication_reconciliation",
                    target_docs=list(TRIGGER_DOC_TYPES),
                    description=(
                        "Reconcile admission vs discharge medications; "
                        "identify CONTINUED/MODIFIED/STOPPED/NEW changes and document reasons"
                    ),
                )
                # Shift compile_summary (and anything at the same step number) down
                for s in self._state.plan:
                    if s.step >= insert_before:
                        s.step += 1
                self._state.plan.append(recon_step)
                self._state.plan.sort(key=lambda s: s.step)
                logger.info(
                    "[%s] Injected mandatory medication_reconciliation step at position %d",
                    self.session_id,
                    insert_before,
                )

            # ── Mandatory conflict_detection step injection ────────────────────
            # Always inserted immediately before compile_summary, AFTER any
            # reconciliation step, so conflicts can reference reconciliation
            # findings too.
            already_has_conflict = any(
                s.action == "conflict_detection" for s in self._state.plan
            )
            if not already_has_conflict:
                compile_step = next(
                    (s for s in self._state.plan if s.action == "compile_summary"),
                    None,
                )
                insert_conflict_at = (
                    compile_step.step if compile_step
                    else max((s.step for s in self._state.plan), default=0) + 1
                )
                conflict_step = PlanStep(
                    step=insert_conflict_at,
                    action="conflict_detection",
                    target_docs=[],
                    description=(
                        "Detect cross-document conflicts in diagnoses, medications, "
                        "dates, lab values, and clinical status. Flag all for "
                        "clinician resolution."
                    ),
                )
                for s in self._state.plan:
                    if s.step >= insert_conflict_at:
                        s.step += 1
                self._state.plan.append(conflict_step)
                self._state.plan.sort(key=lambda s: s.step)
                logger.info(
                    "[%s] Injected mandatory conflict_detection step at position %d",
                    self.session_id,
                    insert_conflict_at,
                )

            # ── Enforce MAX_PLAN_STEPS on the initial plan ────────────────────
            if len(self._state.plan) > MAX_PLAN_STEPS:
                original_count = len(self._state.plan)
                # Always preserve compile_summary; trim from the end of non-terminal steps
                compile_step = next(
                    (s for s in self._state.plan if s.action == "compile_summary"), None
                )
                non_compile = [s for s in self._state.plan if s.action != "compile_summary"]
                trimmed = non_compile[:MAX_PLAN_STEPS - (1 if compile_step else 0)]
                self._state.plan = trimmed + ([compile_step] if compile_step else [])
                logger.warning(
                    "[%s] Initial plan trimmed from %d to %d steps (MAX_PLAN_STEPS=%d)",
                    self.session_id,
                    original_count,
                    len(self._state.plan),
                    MAX_PLAN_STEPS,
                )

            # Trace entry for the planning phase (iteration 0 = pre-execution)
            self._emit_trace(
                action="plan",
                input_summary=(
                    f"Available document types: "
                    f"{[d.doc_type for d in self.documents]}"
                ),
                output_summary=(
                    f"Generated {len(plan.plan)}-step plan. "
                    f"Reasoning: {plan.reasoning[:120]}…"
                ),
                gemini_calls=1,
                duration_ms=plan_duration,
            )
            logger.info("[%s] Plan ready: %d steps", self.session_id, len(plan.plan))

            # ── PHASE 2: EXECUTION LOOP ──────────────────────────────────────
            last_result: Optional[ToolResult] = None

            while not self._should_terminate():
                # ── CONTROLLER: hard-limit check BEFORE incrementing iteration ─
                # This fires before any work is done so the loop can stop cleanly
                # and the partial summary compiler has accurate iteration counts.
                if self.controller is not None:
                    stop, stop_reason = self.controller.should_stop(self._state)
                    if stop:
                        self._state.termination_reason = stop_reason
                        self._emit_trace(
                            action="HARD_STOP",
                            input_summary=f"stop_reason={stop_reason}",
                            output_summary=(
                                f"HARD STOP: {stop_reason}. "
                                f"Iteration {self._state.iteration}/{MAX_ITERATIONS}. "
                                "Partial summary will be compiled."
                            ),
                        )
                        logger.warning(
                            "[%s] HARD STOP: %s at iteration %d",
                            self.session_id,
                            stop_reason,
                            self._state.iteration,
                        )
                        break

                self._state.iteration += 1
                iter_label = f"[{self.session_id}] Iter {self._state.iteration}"

                # Pick the next step that hasn't been executed yet
                next_step = self._get_next_pending_step()
                if next_step is None:
                    # No pending steps remain – _should_terminate will catch this
                    # on the next loop check; break defensively.
                    logger.debug("%s No pending steps found; exiting loop", iter_label)
                    break

                next_step.status = "in_progress"
                logger.info(
                    "%s Executing step %d: %s → docs=%s",
                    iter_label,
                    next_step.step,
                    next_step.action,
                    next_step.target_docs,
                )

                # ── Execute the step ─────────────────────────────────────────
                exec_start = time.monotonic()
                last_result = await self._execute_step(next_step)
                exec_duration = (time.monotonic() - exec_start) * 1000

                # Update step status based on whether execution succeeded
                next_step.status = "completed" if last_result.success else "failed"

                if last_result.success:
                    self._state.completed_steps.append(next_step.step)

                    # Accumulate extracted data into findings (keyed by action)
                    if last_result.data:
                        self._state.findings[last_result.action] = last_result.data

                    # Accumulate both plain strings and typed flag objects
                    if last_result.flags:
                        self._state.flags.extend(last_result.flags)
                    if last_result.structured_flags:
                        self._state.structured_flags.extend(last_result.structured_flags)

                    self._state.consecutive_errors = 0  # reset error counter on success
                else:
                    # Execution failed – count towards the consecutive error limit
                    self._state.consecutive_errors += 1
                    logger.warning(
                        "%s Step %d failed: %s (consecutive errors: %d/%d)",
                        iter_label,
                        next_step.step,
                        last_result.error,
                        self._state.consecutive_errors,
                        MAX_CONSECUTIVE_ERRORS,
                    )

                    if self._state.consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        self._state.termination_reason = "consecutive_errors_exceeded"
                        self._emit_trace(
                            action=next_step.action,
                            step=next_step.step,
                            input_summary=f"docs={next_step.target_docs}",
                            output_summary=f"ABORTED after {MAX_CONSECUTIVE_ERRORS} consecutive failures",
                            error=last_result.error,
                            duration_ms=exec_duration,
                        )
                        break

                # ── Emit trace (mandatory every iteration) ───────────────────
                self._emit_trace(
                    action=next_step.action,
                    step=next_step.step,
                    input_summary=f"docs={next_step.target_docs}",
                    output_summary=(
                        f"Extracted {len(last_result.data)} field(s). "
                        f"Flags: {last_result.flags or 'none'}. "
                        f"Confidence: {last_result.confidence:.2f}"
                    ),
                    flags_raised=last_result.flags,
                    gemini_calls=1,
                    duration_ms=exec_duration,
                    error=last_result.error,
                )

                # ── CONTROLLER: record completed iteration ────────────────────
                if self.controller is not None:
                    self.controller.record_iteration(
                        state=self._state,
                        action=next_step.action,
                        success=last_result.success,
                        duration_ms=exec_duration,
                    )

                # ── TOOL DECISION ──────────────────────────────────────────
                # Ask Gemini whether any tool should be called given the current
                # accumulated findings and flags.  Skip for meta-steps that are
                # already tool-like themselves (compile, conflict detection).
                _TOOL_SKIP_ACTIONS = frozenset({
                    "compile_summary", "conflict_detection",
                    "medication_reconciliation",
                })
                if last_result.success and next_step.action not in _TOOL_SKIP_ACTIONS:
                    await self._maybe_call_tool()

                # Hard rule: always run drug_interaction_check once we have a
                # complete medication list, regardless of what Gemini decides.
                if not self._drug_interaction_checked:
                    await self._maybe_force_drug_interaction_check()

                # If this step was compile_summary, the loop should terminate now
                if next_step.action == "compile_summary":
                    self._state.termination_reason = "compile_summary_completed"
                    break

                # ── RE-EVALUATE: let Gemini adjust the plan ──────────────────
                # Skip replanning if:
                #   a) We're about to hit the iteration cap
                #   b) The last step failed (nothing useful to feed back)
                #   c) The controller is in economy mode (saves tokens)
                #   d) The controller says the replan limit has been reached
                _economy = self.controller is not None and self.controller.economy_mode
                _replan_allowed = (
                    self.controller is None
                    or self.controller.check_replan_allowed(self._state)
                )
                should_replan = (
                    last_result.success
                    and self._state.iteration < MAX_ITERATIONS - 1
                    and not _economy
                    and _replan_allowed
                )

                if should_replan:
                    replan_start = time.monotonic()
                    new_plan = await self._replan(last_result)
                    replan_duration = (time.monotonic() - replan_start) * 1000

                    if new_plan is not None:
                        # Enforce MAX_PLAN_STEPS: only accept as many new steps as the
                        # budget allows; silently drop the rest.
                        pending_count = sum(
                            1 for s in self._state.plan if s.status == "pending"
                        )
                        available_slots = MAX_PLAN_STEPS - len(self._state.plan)
                        if available_slots > 0 and new_plan.plan:
                            new_plan.plan = new_plan.plan[:available_slots]

                        if new_plan.plan:
                            # Merge new steps returned by the planner into the live plan
                            self._merge_plan_steps(new_plan)
                            self._state.replan_count += 1
                            self._emit_trace(
                                action="replan",
                                input_summary=(
                                    f"After step {next_step.step}: {next_step.action}"
                                ),
                                output_summary=(
                                    f"Plan updated – {len(new_plan.plan)} new step(s) added. "
                                    f"Replan #{self._state.replan_count}/{MAX_REPLAN_COUNT}. "
                                    f"Reasoning: {new_plan.reasoning[:100]}…"
                                ),
                                gemini_calls=1,
                                duration_ms=replan_duration,
                            )
                        else:
                            logger.debug(
                                "[%s] Replan returned steps but MAX_PLAN_STEPS=%d already reached; "
                                "new steps discarded.",
                                self.session_id,
                                MAX_PLAN_STEPS,
                            )

            # ── Set termination reason if not already set ────────────────────
            if not self._state.termination_reason:
                if self._state.iteration >= MAX_ITERATIONS:
                    self._state.termination_reason = "max_iterations_reached"
                elif all(
                    s.status in ("completed", "skipped", "failed")
                    for s in self._state.plan
                ):
                    self._state.termination_reason = "all_steps_completed"
                else:
                    self._state.termination_reason = "unknown"

            logger.info(
                "[%s] Loop finished – %d iteration(s), reason: %s",
                self.session_id,
                self._state.iteration,
                self._state.termination_reason,
            )

            # ── PHASE 3: GUARDRAIL VALIDATION ────────────────────────────────
            # Run the no-fabrication check on every field of the compiled summary
            # BEFORE returning the result to the caller.  Any field that cannot
            # be verified against the source documents is replaced with an
            # appropriate marker so clinicians know exactly what to review.
            compiled_summary = self._state.findings.get("compile_summary")
            validation_result_dict: Optional[dict[str, Any]] = None

            if compiled_summary:
                val_start = time.monotonic()
                logger.info("[%s] Starting guardrail validation", self.session_id)
                try:
                    val_result = await self._validator.validate_summary(
                        compiled_summary, self.documents
                    )
                    validation_result_dict = val_result.model_dump()
                    val_duration = (time.monotonic() - val_start) * 1000

                    # Use the validated (replacement-applied) summary as the output
                    compiled_summary = val_result.validated_summary

                    # Guardrail flags are surfaced in the main flags list too
                    self._state.flags.extend(val_result.guardrail_flags)

                    self._emit_trace(
                        action="guardrail_validation",
                        input_summary=(
                            f"Validating {val_result.total_fields} field(s) "
                            f"in compiled summary"
                        ),
                        output_summary=(
                            f"verified={val_result.verified_count} "
                            f"missing={val_result.missing_count} "
                            f"inferred={val_result.inferred_count} "
                            f"conflicted={val_result.conflict_count}"
                        ),
                        flags_raised=val_result.guardrail_flags,
                        gemini_calls=val_result.total_fields,
                        duration_ms=val_duration,
                    )
                    logger.info(
                        "[%s] Guardrail validation done – verified=%d missing=%d "
                        "inferred=%d conflicted=%d",
                        self.session_id,
                        val_result.verified_count,
                        val_result.missing_count,
                        val_result.inferred_count,
                        val_result.conflict_count,
                    )
                except Exception as val_exc:
                    # Validation failure must never block the result from returning
                    logger.error(
                        "[%s] Guardrail validation failed: %s", self.session_id, val_exc
                    )
                    self._emit_trace(
                        action="guardrail_validation",
                        input_summary="Validation attempted",
                        output_summary="FAILED – see error",
                        error=str(val_exc),
                    )

            # ── PHASE 4: MISSING / PENDING DATA SCAN ────────────────────────
            # a) Scan source documents for tests ordered but not yet resulted.
            # b) Compare agent findings against mandatory section list.
            # c) Validate required fields in the compiled summary for
            #    None / empty / placeholder values.
            # d) Generate the human-readable MissingDataReport.
            #
            # None of these steps must ever block the result from returning.
            missing_report_dict: Optional[dict[str, Any]] = None
            typed_summary_dict: Optional[dict[str, Any]] = None

            try:
                md_start = time.monotonic()

                # a) Pending items – async Gemini scan of source documents
                pending_items = await self._missing_handler.scan_for_pending(
                    self.documents
                )

                # b) Missing sections – local comparison against required list
                missing_sections = self._missing_handler.scan_for_missing_sections(
                    self._state.findings, REQUIRED_SECTIONS
                )

                # c) Field validation – local heuristic check on compiled summary
                field_errors = self._field_validator.validate_required_fields(
                    compiled_summary or {}
                )

                # d) Build the report
                report = self._missing_handler.generate_missing_data_report(
                    pending_items, missing_sections, field_errors
                )
                missing_report_dict = report.model_dump()
                md_duration = (time.monotonic() - md_start) * 1000

                # Append all missing/pending flags to the agent flags list
                self._state.flags.extend(report.flag_strings)

                # Build the typed DischargeSummary (Union fields make absence explicit)
                if compiled_summary:
                    typed_ds = DischargeSummary.from_compiled_summary(compiled_summary)
                    # Inject discovered pending items into the typed model
                    if pending_items:
                        typed_ds.pending_results = pending_items  # type: ignore[assignment]
                    typed_summary_dict = typed_ds.model_dump()

                self._emit_trace(
                    action="missing_data_scan",
                    input_summary=(
                        f"Scanning {len(self.documents)} chunk(s) + "
                        f"{len(REQUIRED_SECTIONS)} required sections"
                    ),
                    output_summary=(
                        f"pending={len(pending_items)} "
                        f"missing_sections={len(missing_sections)} "
                        f"field_errors={len(field_errors)} "
                        f"critical={report.critical_issue_count}"
                    ),
                    flags_raised=report.flag_strings,
                    gemini_calls=1,   # one scan_for_pending call
                    duration_ms=md_duration,
                )
                logger.info(
                    "[%s] Missing data scan done – pending=%d missing=%d errors=%d critical=%d",
                    self.session_id,
                    len(pending_items),
                    len(missing_sections),
                    len(field_errors),
                    report.critical_issue_count,
                )

            except Exception as md_exc:
                # A failure in Phase 4 must never prevent the result from returning
                logger.error(
                    "[%s] Missing data scan failed: %s", self.session_id, md_exc
                )
                self._emit_trace(
                    action="missing_data_scan",
                    input_summary="Phase 4 attempted",
                    output_summary="FAILED – see error",
                    error=str(md_exc),
                )

            return AgentResult(
                session_id=self.session_id,
                success=True,
                findings=self._state.findings,
                flags=self._state.flags,
                structured_flags=self._state.structured_flags,
                trace=self._state.trace,
                total_iterations=self._state.iteration,
                termination_reason=self._state.termination_reason or "completed",
                # Use the guardrail-validated version of the compiled summary
                compiled_summary=compiled_summary,
                validation_result=validation_result_dict,
                missing_data_report=missing_report_dict,
                typed_summary=typed_summary_dict,
                # Reconciliation result from the medication_reconciliation step
                reconciliation_result=self._reconciliation_result,
                # Conflict detection result from the conflict_detection step
                conflict_summary=self._conflict_summary,
            )

        except Exception as exc:
            logger.exception("[%s] AgentLoop.run() raised an unhandled exception", self.session_id)
            # Always return a usable AgentResult; never let exceptions bubble to FastAPI unhandled
            return AgentResult(
                session_id=self.session_id,
                success=False,
                findings=self._state.findings,
                flags=self._state.flags,
                structured_flags=self._state.structured_flags,
                trace=self._state.trace,
                total_iterations=self._state.iteration,
                termination_reason="error",
                error=str(exc),
            )

    # ─── Phase methods ──────────────────────────────────────────────────────

    async def _plan(self) -> Plan:
        """
        PLAN PHASE – ask Gemini to analyse available documents and produce a
        dynamic, ordered extraction plan.

        Delegated entirely to Planner.generate_plan() which owns the prompt
        construction and response parsing.
        """
        return await self._planner.generate_plan(self.documents)

    async def _replan(self, last_result: ToolResult) -> Optional[Plan]:
        """
        RE-EVALUATION PHASE – feed the last step's result back to Gemini and
        ask whether the remaining plan needs adjustment.

        Returns a Plan containing only *new* steps to merge in, or None if no
        changes are needed.  Skip-step side-effects are applied directly to
        self._state by the Planner.
        """
        return await self._planner.replan(self._state, last_result)

    async def _execute_step(self, step: PlanStep) -> ToolResult:
        """
        EXECUTION PHASE – call Gemini with the full content of the targeted
        documents and extract the clinical data requested by this step.

        Special case: "compile_summary" uses all accumulated findings rather
        than targeting raw documents.
        """
        # compile_summary synthesises everything gathered so far
        if step.action == "compile_summary":
            return await self._run_compile_summary(step)

        # medication_reconciliation is handled by the dedicated engine
        if step.action == "medication_reconciliation":
            return await self._run_medication_reconciliation(step)

        # conflict_detection runs the ConflictDetector across all chunks + findings
        if step.action == "conflict_detection":
            return await self._run_conflict_detection(step)

        # Retrieve the document chunks that this step should analyse
        relevant_docs = self._get_relevant_docs(step.target_docs)

        if not relevant_docs:
            # No matching documents – mark as skipped with explanation
            logger.warning(
                "[%s] Step %d (%s): no documents matched types %s – skipping",
                self.session_id,
                step.step,
                step.action,
                step.target_docs,
            )
            return ToolResult(
                step=step.step,
                action=step.action,
                success=False,
                error=f"No documents found matching types: {step.target_docs}",
                notes="Step skipped because target document types are not present in this session.",
            )

        # Build the execution prompt using the step metadata and document content
        prompt = build_execute_prompt(
            step.model_dump(),
            [d.model_dump() for d in relevant_docs],
        )

        gem_result = await self._gemini.call(
            prompt=prompt,
            operation_name=f"execute_step:{step.action}",
            fallback_response=CLINICAL_EXTRACTION_FALLBACK,
        )

        if not gem_result.success:
            logger.error(
                "[%s] Step %d Gemini call failed: %s",
                self.session_id, step.step, gem_result.error,
            )
            return ToolResult(
                step=step.step,
                action=step.action,
                success=False,
                error=gem_result.error or "Gemini call failed",
            )

        raw_text = gem_result.text
        data = gem_result.data

        # ── Parse flags from the extraction result ────────────────────────
        plain_flags: list[str] = []
        typed_flags: list[ClinicalFlag] = []

        for raw_flag in data.get("flags", []):
            flag_type = raw_flag.get("flag_type", raw_flag.get("type", "other"))
            severity = raw_flag.get("severity", "warning")
            description = raw_flag.get("description", "")
            details = raw_flag.get("details", {})

            plain_flags.append(
                f"[{severity.upper()}] {flag_type}: {description}"
            )
            typed_flags.append(
                ClinicalFlag(
                    flag_type=flag_type,
                    severity=severity,
                    description=description,
                    details=details,
                    source_step=step.step,
                )
            )

        return ToolResult(
            step=step.step,
            action=step.action,
            success=True,
            data=data.get("extracted_data", {}),
            flags=plain_flags,
            structured_flags=typed_flags,
            confidence=float(data.get("confidence", 1.0)),
            notes=str(data.get("notes", "")),
            raw_response=raw_text,
        )

    async def _run_compile_summary(self, step: PlanStep) -> ToolResult:
        """
        Execute the special compile_summary step.

        Sends all accumulated findings and flags to Gemini and asks it to
        assemble the final structured discharge summary object.
        """
        prompt = build_compile_prompt(self._state.findings, self._state.flags)

        gem_result = await self._gemini.call(
            prompt=prompt,
            operation_name="compile_summary",
            fallback_response={"summary_confidence": 0.0, "missing_information": []},
        )

        if not gem_result.success:
            return ToolResult(
                step=step.step,
                action="compile_summary",
                success=False,
                error=gem_result.error or "compile_summary Gemini call failed",
            )

        data = gem_result.data
        return ToolResult(
            step=step.step,
            action="compile_summary",
            success=True,
            data=data,
            confidence=float(data.get("summary_confidence", 1.0)),
            notes=f"Missing info: {data.get('missing_information', [])}",
            raw_response=gem_result.text,
        )

    async def _run_medication_reconciliation(self, step: PlanStep) -> ToolResult:
        """
        Execute the medication_reconciliation step.

        Delegates to run_reconciliation() which runs both extraction passes
        (admission + discharge) and the full ReconciliationEngine pipeline.

        The ReconciliationResult is stored in:
          self._state.findings["medication_reconciliation"] – for compile_summary
          self._state._reconciliation_result               – for the API endpoint
        """
        try:
            recon_result = await run_reconciliation(
                self.documents, self._model, tracer=self._tracer
            )

            # Convert flag objects to plain strings for AgentState.flags
            plain_flags = [f.message for f in recon_result.flags]

            # Store the typed result on the state for easy later retrieval
            # (using a simple attribute assignment outside the Pydantic model)
            self._reconciliation_result = recon_result.model_dump()

            return ToolResult(
                step=step.step,
                action="medication_reconciliation",
                success=True,
                data=recon_result.model_dump(),
                flags=plain_flags,
                confidence=1.0,
                notes=(
                    f"Reconciled {len(recon_result.admission_medications)} admission "
                    f"vs {len(recon_result.discharge_medications)} discharge medications. "
                    f"Changes: {recon_result.summary_counts}. "
                    f"Flags: {len(recon_result.flags)}"
                ),
            )

        except Exception as exc:
            logger.error(
                "[%s] medication_reconciliation step failed: %s", self.session_id, exc
            )
            return ToolResult(
                step=step.step,
                action="medication_reconciliation",
                success=False,
                error=str(exc),
            )

    # ─── Tool decision helpers ───────────────────────────────────────────────

    async def _maybe_call_tool(self) -> None:
        """
        Ask Gemini whether any available tool should be called given the current
        state.  If yes, execute the tool and handle all side-effects.

        Failures are caught and logged; they must never abort the loop.
        """
        # Build concise, token-efficient summaries
        recent_findings = dict(list(self._state.findings.items())[-5:])
        findings_summary = {k: str(v)[:120] for k, v in recent_findings.items()}
        flags_summary = self._state.flags[-5:]

        tool_desc_str = json.dumps(self._tool_registry.get_descriptions(), indent=2)
        findings_str = json.dumps(findings_summary, indent=2)
        flags_str = json.dumps(flags_summary, indent=2)

        prompt = (
            f"Available tools:\n{tool_desc_str}\n\n"
            f"Current findings (last 5 entries):\n{findings_str}\n\n"
            f"Current flags (last 5):\n{flags_str}\n\n"
            "Should any tool be called right now?\n"
            'Return JSON: {"call_tool": bool, "tool_name": <str or null>, '
            '"tool_params": <dict or null>, "reasoning": str}'
        )

        try:
            gem_result = await self._gemini.call(
                prompt=prompt,
                operation_name="tool_decision",
                fallback_response={"call_tool": False, "reasoning": "call failed"},
            )
            if not gem_result.success:
                return
            decision = gem_result.data

            if decision.get("call_tool") and decision.get("tool_name"):
                tool_name = str(decision["tool_name"])
                tool_params = decision.get("tool_params") or {}
                reasoning = str(decision.get("reasoning", ""))[:100]
                logger.info(
                    "[%s] Agent tool decision: call '%s' – %s",
                    self.session_id, tool_name, reasoning
                )
                await self._execute_tool_call(
                    tool_name,
                    tool_params,
                    reason=f"Agent decision: {reasoning}",
                )
        except json.JSONDecodeError as exc:
            logger.debug("[%s] Tool-decision JSON error: %s", self.session_id, exc)
        except Exception as exc:
            logger.warning("[%s] Tool decision failed: %s", self.session_id, exc)

    async def _maybe_force_drug_interaction_check(self) -> None:
        """
        Hard rule: run drug_interaction_check exactly once when a complete
        medication list is available in findings, regardless of the LLM decision.

        Looks for medication lists in both direct extraction and reconciliation
        findings so the check fires whenever the data first becomes available.
        """
        if self._drug_interaction_checked:
            return

        # Check reconciliation result (most reliable source)
        recon = self._state.findings.get("medication_reconciliation", {})
        discharge_meds: list[Any] = recon.get("discharge_medications", [])

        if not discharge_meds:
            # Fall back to direct extraction findings
            raw = self._state.findings.get("discharge_medications") or \
                  self._state.findings.get("extract_medications")
            if isinstance(raw, list):
                discharge_meds = raw
            elif isinstance(raw, dict):
                discharge_meds = raw.get("medications", [])

        if not discharge_meds:
            return  # no list yet – will be checked again next iteration

        # Normalise to plain name strings
        med_names: list[str] = []
        for m in discharge_meds:
            if isinstance(m, dict):
                med_names.append(str(m.get("name", m)))
            elif isinstance(m, str):
                med_names.append(m)

        if len(med_names) < 2:
            return  # need at least 2 to check interactions

        self._drug_interaction_checked = True   # set before await to prevent double-fire
        logger.info(
            "[%s] Hard rule: forcing drug_interaction_check for %d medication(s)",
            self.session_id, len(med_names)
        )
        await self._execute_tool_call(
            "drug_interaction_check",
            {"medications": med_names},
            reason="Hard rule: complete medication list detected",
        )

    async def _execute_tool_call(
        self,
        tool_name: str,
        params: dict[str, Any],
        reason: str = "",
    ) -> ToolCallResultType:
        """
        Execute a tool via the registry, handle all side-effects, emit trace.

        Side-effects handled here:
          • clinical_flag in result.data  → append to state flags / structured_flags
          • check_conflict result with requires_escalation  → auto-call escalate_for_review
          • drug_interaction_check with MAJOR interactions  → auto-call escalate_for_review
          • Store raw result in findings under "tool_{name}"

        Returns the ToolCallResult for optional inspection by the caller.
        """
        tool_start = time.monotonic()
        result = await self._tool_registry.execute(
            tool_name, params, tracer=self._tracer
        )
        tool_duration = (time.monotonic() - tool_start) * 1000

        if result.success:
            # Store result in findings
            key = f"tool_{tool_name}"
            existing = self._state.findings.get(key, [])
            if isinstance(existing, list):
                existing.append(result.data)
                self._state.findings[key] = existing
            else:
                self._state.findings[key] = result.data

            # ── Side-effect: EscalationTool flag ─────────────────────────────
            clinical_flag = result.data.get("clinical_flag")
            if clinical_flag and isinstance(clinical_flag, dict):
                flag_msg = clinical_flag.get("description", "")
                if flag_msg:
                    self._state.flags.append(flag_msg)
                try:
                    self._state.structured_flags.append(ClinicalFlag(**clinical_flag))
                except Exception:
                    pass  # structured_flags is best-effort

            # ── Side-effect: ConflictCheckerTool → auto-escalate HIGH ─────────
            if (
                tool_name == "check_conflict"
                and result.data.get("requires_escalation")
                and result.data.get("conflict_detected")
            ):
                conflict = result.data.get("conflict", {})
                await self._execute_tool_call(
                    "escalate_for_review",
                    {
                        "reason": f"HIGH conflict: {result.data.get('field_name', 'unknown')}",
                        "severity": "HIGH",
                        "field": str(result.data.get("field_name", "")),
                        "details": str(conflict.get("explanation", "")),
                    },
                    reason="Auto-escalation for HIGH severity conflict",
                )

            # ── Side-effect: DrugInteractionTool → escalate MAJOR interactions ─
            if tool_name == "drug_interaction_check":
                for interaction in result.data.get("major_interactions", []):
                    drug_a = interaction.get("drug_a", "?")
                    drug_b = interaction.get("drug_b", "?")
                    await self._execute_tool_call(
                        "escalate_for_review",
                        {
                            "reason": (
                                f"MAJOR drug interaction: {drug_a} + {drug_b}. "
                                f"{interaction.get('mechanism', '')}"
                            ),
                            "severity": "HIGH",
                            "field": "discharge_medications",
                            "details": (
                                f"Clinical effect: {interaction.get('clinical_effect', '')}. "
                                f"Management: {interaction.get('management_recommendation', '')}"
                            ),
                        },
                        reason=f"Auto-escalation for MAJOR interaction {drug_a}+{drug_b}",
                    )

        # ── Trace ─────────────────────────────────────────────────────────────
        flag_msgs = []
        if result.success and result.data.get("clinical_flag"):
            flag_msgs = [result.data["clinical_flag"].get("description", "")]

        self._emit_trace(
            action=f"tool_call:{tool_name}",
            input_summary=(
                f"{reason[:80]}. "
                f"Params: {list(params.keys())}"
            ),
            output_summary=(
                f"success={result.success} "
                + (
                    f"data_keys={list(result.data.keys())}"
                    if result.success
                    else f"error={result.error}"
                )
            ),
            flags_raised=flag_msgs,
            duration_ms=tool_duration,
        )

        return result

    async def _run_conflict_detection(self, step: PlanStep) -> ToolResult:
        """
        Execute the conflict_detection step.

        Calls ConflictDetector.detect_all_conflicts() over the full document set
        and the current findings dict.  HIGH severity conflicts additionally emit
        an escalation trace entry to guarantee visibility.

        Results are stored on self._conflict_summary for inclusion in AgentResult
        and for retrieval via GET /api/session/{session_id}/conflicts.
        """
        try:
            conflicts = await self._conflict_detector.detect_all_conflicts(
                self.documents, self._state.findings, tracer=self._tracer
            )

            summary = ConflictSummary.from_conflicts(conflicts)
            self._conflict_summary = summary.model_dump()

            # Surface all flag messages in the agent's main flags list
            plain_flags = [c.flag_message for c in conflicts]

            # ── HIGH severity escalation ──────────────────────────────────────
            # For each HIGH conflict: emit a dedicated escalation trace entry so
            # they are unconditionally visible in the observability trail and
            # cannot be suppressed downstream.
            high_conflicts = [c for c in conflicts if c.severity == "HIGH"]
            for hc in high_conflicts:
                self._emit_trace(
                    action="conflict_escalation",
                    input_summary=f"HIGH conflict detected in field: {hc.field_name}",
                    output_summary=(
                        f"[ESCALATION] {hc.flag_message} "
                        f"(conflict_id={hc.conflict_id})"
                    ),
                    flags_raised=[hc.flag_message],
                )
                logger.warning(
                    "[%s] HIGH severity conflict – field='%s' type='%s' id=%s",
                    self.session_id,
                    hc.field_name,
                    hc.conflict_type.value,
                    hc.conflict_id,
                )

            return ToolResult(
                step=step.step,
                action="conflict_detection",
                success=True,
                data=summary.model_dump(),
                flags=plain_flags,
                confidence=1.0,
                notes=(
                    f"Detected {summary.total_conflicts} conflict(s) — "
                    f"HIGH={summary.high_severity} "
                    f"MEDIUM={summary.medium_severity} "
                    f"LOW={summary.low_severity}. "
                    f"By type: {summary.conflicts_by_type}"
                ),
            )

        except Exception as exc:
            logger.error(
                "[%s] conflict_detection step failed: %s", self.session_id, exc
            )
            return ToolResult(
                step=step.step,
                action="conflict_detection",
                success=False,
                error=str(exc),
            )

    # ─── Termination check ──────────────────────────────────────────────────

    def _should_terminate(self) -> bool:
        """
        Return True when any termination condition is met.

        Checked at the TOP of each while-loop iteration, so the conditions are
        evaluated before a new step is picked (not after).

        Priority order (most severe / safety-critical first):
          1. Hard iteration cap  – absolute guard against infinite loops.
          2. compile_summary already completed  – natural end of pipeline.
          3. All plan steps in a terminal status  – no more work to do.
        """
        # 1. Hard cap – safety guard, should never be the normal exit
        if self._state.iteration >= MAX_ITERATIONS:
            if not self._state.termination_reason:
                self._state.termination_reason = "max_iterations_reached"
            logger.warning(
                "[%s] Reached MAX_ITERATIONS (%d) – terminating",
                self.session_id,
                MAX_ITERATIONS,
            )
            return True

        # 2. compile_summary step has been completed
        compile_done = any(
            s.action == "compile_summary" and s.status == "completed"
            for s in self._state.plan
        )
        if compile_done:
            return True

        # 3. Every step is in a terminal status (completed / skipped / failed)
        terminal_statuses = {"completed", "skipped", "failed"}
        if self._state.plan and all(
            s.status in terminal_statuses for s in self._state.plan
        ):
            return True

        return False

    # ─── Helpers ────────────────────────────────────────────────────────────

    def _get_next_pending_step(self) -> Optional[PlanStep]:
        """
        Return the pending step with the lowest step number.

        Steps are sorted by their integer `step` field so the plan always
        executes in the order Gemini originally assigned (or as adjusted by
        replanning).
        """
        pending = [s for s in self._state.plan if s.status == "pending"]
        if not pending:
            return None
        return min(pending, key=lambda s: s.step)

    def _get_relevant_docs(self, target_doc_types: list[str]) -> list[ExtractedDocument]:
        """
        Return document chunks whose doc_type matches any of the target types.

        Matching is done in two passes:
          1. Exact match  – most precise; used first.
          2. Substring match  – catches "lab_report_day3" when target is "lab_report".

        The fuzzy second pass is important because Gemini may generate a plan
        step targeting "lab_report" before knowing the exact suffix the OCR
        pipeline attached to the file name.
        """
        if not target_doc_types:
            # compile_summary targets no specific docs – pass through all
            return self.documents

        exact: list[ExtractedDocument] = []
        fuzzy: list[ExtractedDocument] = []
        seen_ids: set[str] = set()

        for doc in self.documents:
            if doc.doc_id in seen_ids:
                continue

            if doc.doc_type in target_doc_types:
                exact.append(doc)
                seen_ids.add(doc.doc_id)
            elif any(
                t.lower() in doc.doc_type.lower() or doc.doc_type.lower() in t.lower()
                for t in target_doc_types
            ):
                fuzzy.append(doc)
                seen_ids.add(doc.doc_id)

        # Prefer exact matches; fall back to fuzzy if exact yields nothing
        return exact if exact else fuzzy

    def _merge_plan_steps(self, new_plan: Plan) -> None:
        """
        Merge new steps from a replan response into the live plan.

        New step numbers returned by Gemini are relative (e.g. "1", "2") so we
        offset them past the current maximum to prevent collisions with existing
        steps.  The plan is re-sorted after merging.
        """
        if not new_plan.plan:
            return

        # Compute the current maximum step number as the offset base
        current_max = max((s.step for s in self._state.plan), default=0)

        for new_step in new_plan.plan:
            # Shift step number to avoid collisions with completed steps
            new_step.step = current_max + new_step.step
            self._state.plan.append(new_step)
            logger.debug(
                "[%s] Merged new step %d: %s",
                self.session_id,
                new_step.step,
                new_step.action,
            )

        # Re-sort so _get_next_pending_step always picks them in the right order
        self._state.plan.sort(key=lambda s: s.step)

    def _emit_trace(
        self,
        action: str,
        input_summary: str = "",
        output_summary: str = "",
        step: Optional[int] = None,
        flags_raised: Optional[list[str]] = None,
        gemini_calls: int = 0,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        """
        Append a TraceEntry to state.trace.

        Called unconditionally on every iteration (including planning, replanning,
        and error conditions) so the trace is a complete audit log.

        The trace is the backbone of requirement 10 (observability) – every event
        in the loop's lifetime is recorded here.
        """
        entry = TraceEntry(
            iteration=self._state.iteration,
            action=action,
            step=step,
            input_summary=input_summary,
            output_summary=output_summary,
            flags_raised=flags_raised or [],
            gemini_calls=gemini_calls,
            duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            error=error,
        )
        self._state.trace.append(entry)
        logger.debug(
            "[TRACE] session=%s iter=%d action=%s step=%s flags=%s",
            self.session_id,
            entry.iteration,
            action,
            step,
            flags_raised or [],
        )

        # ── Delegate to AgentTracer (rich observability store) ────────────────
        if self._tracer is not None:
            from backend.agent.tracer import StepType, ACTION_TO_STEP_TYPE
            step_type = ACTION_TO_STEP_TYPE.get(action, StepType.EXTRACT)
            # Infer severity from context
            severity = "INFO"
            if error:
                severity = "ERROR"
            elif flags_raised:
                severity = "WARNING"
            self._tracer.log_step(
                iteration=self._state.iteration,
                step_type=step_type,
                reasoning=input_summary or f"Executing {action}",
                action_chosen=action,
                inputs={"summary": input_summary[:300] if input_summary else "", "step": step},
                result={
                    "summary": output_summary[:300] if output_summary else "",
                    "error": error,
                    "gemini_calls": gemini_calls,
                },
                next_decision="",
                duration_ms=int(duration_ms or 0),
                tokens_used=0,
                flags_raised=flags_raised or [],
                severity=severity,  # type: ignore[arg-type]
            )
