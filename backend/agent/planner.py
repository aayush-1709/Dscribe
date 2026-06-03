"""
Planner – responsible for all Gemini calls that *decide what to do next*.

Separated from loop.py so the execution logic and the decision logic have
distinct homes.  The Planner is stateless between calls; the caller (AgentLoop)
owns the AgentState and passes it in on every replan call.

Two public methods:
  generate_plan(documents)      →  Plan          (called once at start)
  replan(state, last_result)    →  Optional[Plan] (called after every step)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

import google.generativeai as genai

from backend.agent.state import (
    AgentState,
    Plan,
    PlanStep,
    ToolResult,
    ExtractedDocument,
)
from backend.agent.prompts import build_plan_prompt, build_replan_prompt
from backend.agent.resilience import GeminiCallHandler

logger = logging.getLogger(__name__)


def _parse_json_response(raw: str, context: str) -> dict[str, Any]:
    """
    Robustly parse a JSON string that Gemini may occasionally wrap in markdown
    fences even when response_mime_type is set to application/json.

    `context` is used only in log messages to make debugging easier.
    """
    text = raw.strip()

    # Strip markdown fences if present (defensive; should not happen with structured output)
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop first and last lines if they are fence markers
        lines = [l for l in lines if not l.startswith("```")]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("[%s] JSON decode failed: %s\nRaw response:\n%s", context, exc, raw[:500])
        raise


def _ensure_compile_step(steps: list[PlanStep]) -> list[PlanStep]:
    """
    Guarantee that "compile_summary" is always present and is the last step.

    This is a safety measure: if Gemini omits it from the plan, or places it in
    the wrong position, we fix it here before the loop starts.
    """
    has_compile = any(s.action == "compile_summary" for s in steps)

    if not has_compile:
        last_step_num = max((s.step for s in steps), default=0) + 1
        steps.append(
            PlanStep(
                step=last_step_num,
                action="compile_summary",
                target_docs=[],
                description="Assemble all extracted findings into the final discharge summary",
            )
        )
        logger.debug("compile_summary step was missing from plan – injected at step %d", last_step_num)
    else:
        # Move compile_summary to the very end if it isn't already
        compile_step = next(s for s in steps if s.action == "compile_summary")
        other_steps = [s for s in steps if s.action != "compile_summary"]

        if other_steps:
            max_other = max(s.step for s in other_steps)
            if compile_step.step <= max_other:
                compile_step.step = max_other + 1
                logger.debug("compile_summary reordered to step %d", compile_step.step)

    # Re-sort by step number so the loop always processes them in order
    steps.sort(key=lambda s: s.step)
    return steps


class Planner:
    """
    Wraps all Gemini calls that produce planning decisions.

    Receives the already-configured GenerativeModel so it shares the same
    model instance (and its system_instruction) as the execution calls.
    """

    def __init__(self, model: genai.GenerativeModel) -> None:
        self._model = model
        self._gemini = GeminiCallHandler(model=model)

    # ─── Initial plan ────────────────────────────────────────────────────────

    async def generate_plan(self, documents: list[ExtractedDocument]) -> Plan:
        """
        Ask Gemini to inspect the available documents and produce an ordered
        extraction plan.

        This is the only place where the agent "sees" the full list of document
        types before deciding what to do.  The plan is therefore fully dynamic –
        different document sets produce different plans.
        """
        doc_dicts = [d.model_dump() for d in documents]
        prompt = build_plan_prompt(doc_dicts)

        logger.info("Calling Gemini for initial plan (%d documents)", len(documents))
        result = await self._gemini.call(
            prompt=prompt,
            operation_name="generate_plan",
            fallback_response={"plan": [], "reasoning": ""},
        )
        if not result.success:
            raise ValueError(
                f"Gemini plan call failed: {result.error}. "
                "Cannot proceed without a plan."
            )
        data = result.data

        raw_steps: list[dict[str, Any]] = data.get("plan", [])
        if not raw_steps:
            raise ValueError("Gemini returned an empty plan – cannot proceed.")

        steps: list[PlanStep] = []
        for raw in raw_steps:
            steps.append(
                PlanStep(
                    step=int(raw["step"]),
                    action=str(raw["action"]),
                    target_docs=list(raw.get("target_docs", [])),
                    description=str(raw.get("description", "")),
                )
            )

        steps = _ensure_compile_step(steps)
        logger.info("Plan generated: %d steps", len(steps))
        for s in steps:
            logger.debug("  step %d: %s → docs=%s", s.step, s.action, s.target_docs)

        return Plan(plan=steps, reasoning=data.get("reasoning", ""))

    # ─── Re-planning ─────────────────────────────────────────────────────────

    async def replan(
        self, state: AgentState, last_result: ToolResult
    ) -> Optional[Plan]:
        """
        After each step, ask Gemini whether the plan should change.

        Returns:
          - A Plan containing only the *new* steps to be merged in, if changes
            are needed.
          - None if Gemini says "continue as planned" (the common case).

        Side-effects (applied immediately to `state`):
          - Steps listed in skip_steps are marked as skipped.
          - If next_action is "compile_summary", the compile step is moved to
            be the very next pending step so the loop terminates cleanly.
        """
        state_dict = state.to_dict()
        prompt = build_replan_prompt(state_dict, last_result.model_dump())

        logger.debug("Calling Gemini for replan after step %d (%s)", last_result.step, last_result.action)
        result = await self._gemini.call(
            prompt=prompt,
            operation_name="replan",
            fallback_response={"replan": False, "reasoning": "replan call failed"},
        )
        if not result.success:
            # Non-fatal: keep the existing plan if the replan call fails
            logger.warning("Could not get replan response (%s); continuing as-is", result.error)
            return None
        data = result.data

        # ── Side-effect 1: skip steps Gemini flagged ─────────────────────────
        skip_steps: list[int] = [int(n) for n in data.get("skip_steps", [])]
        for step_num in skip_steps:
            for plan_step in state.plan:
                if plan_step.step == step_num and plan_step.status == "pending":
                    plan_step.status = "skipped"
                    if step_num not in state.completed_steps:
                        state.completed_steps.append(step_num)
                    logger.info("Step %d skipped by replanner: %s", step_num, plan_step.action)

        # ── Side-effect 2: compile_summary short-circuit ──────────────────────
        next_action: str = data.get("next_action", "continue_as_planned")
        if next_action == "compile_summary":
            self._elevate_compile_step(state)
            # No new steps to insert; just the priority change
            logger.info("Replanner decided: enough data – moving compile_summary next")
            return None

        # ── Build new steps if requested ──────────────────────────────────────
        if not data.get("replan", False):
            return None  # Agent is satisfied with the current plan

        raw_new_steps: list[dict[str, Any]] = data.get("new_steps", [])
        if not raw_new_steps:
            return None

        new_steps: list[PlanStep] = []
        for raw in raw_new_steps:
            new_steps.append(
                PlanStep(
                    step=int(raw["step"]),
                    action=str(raw["action"]),
                    target_docs=list(raw.get("target_docs", [])),
                    description=str(raw.get("description", "")),
                )
            )

        reasoning = data.get("reasoning", "Replanning based on step result")
        logger.info(
            "Replanner inserted %d new step(s). Reasoning: %s",
            len(new_steps),
            reasoning[:120],
        )
        return Plan(plan=new_steps, reasoning=reasoning)

    # ─── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _elevate_compile_step(state: AgentState) -> None:
        """
        When the agent decides it has enough data, move the compile_summary step
        to immediately follow the current iteration so the loop terminates at the
        next execution.

        Finds the lowest pending step number and sets compile_summary to one
        below it, then re-sorts.
        """
        compile_step = next(
            (s for s in state.plan if s.action == "compile_summary" and s.status == "pending"),
            None,
        )
        if compile_step is None:
            # Already completed or doesn't exist – nothing to do
            return

        pending_steps = [s for s in state.plan if s.status == "pending" and s.action != "compile_summary"]
        if not pending_steps:
            return

        # Place compile_summary just before the next pending step
        min_pending = min(s.step for s in pending_steps)
        # Use a fractional offset trick: assign the compile step a number
        # that sorts before all pending steps but after all completed steps.
        # Since step is int, set it to min_pending - 1 (collision-safe because
        # completed steps are already done and won't re-run).
        compile_step.step = max(min_pending - 1, 1)

        # Skip all other pending steps since compile_summary will terminate the loop
        for s in pending_steps:
            s.status = "skipped"
            if s.step not in state.completed_steps:
                state.completed_steps.append(s.step)

        state.plan.sort(key=lambda s: s.step)
        logger.debug("compile_summary elevated to step %d", compile_step.step)
