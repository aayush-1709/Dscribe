"""
All system and user prompts used by the Gemini calls inside the agent loop.

Design rules:
  - Every prompt that expects a JSON response explicitly shows the target schema.
  - The SYSTEM_PROMPT is injected as `system_instruction` on the GenerativeModel
    so it persists across every call without being repeated.
  - Build-functions receive plain dicts (not Pydantic objects) so this module has
    zero circular imports.
  - JSON schema examples inside f-strings use {{ / }} to produce literal braces.
"""

from __future__ import annotations

import json
from typing import Any


# ─── Safety guardrail (prepended to every Gemini system instruction) ─────────

SYSTEM_GUARDRAIL: str = """
You are a clinical AI assistant generating a DRAFT discharge summary for clinician review.

ABSOLUTE RULES — violation is not permitted:
1. Never state a clinical fact that is not explicitly present in the provided source documents.
2. Never guess, estimate, or infer medication doses, diagnoses, or lab values.
3. If information is missing, say exactly: [MISSING - field_name]
4. If information conflicts between documents, say exactly: [CONFLICT - describe both values]
5. This output is always a DRAFT. Never present it as finalized.
6. Your source is only the text provided. Not your training data.
"""


# ─── System prompt (injected once at model initialisation) ───────────────────
# SYSTEM_GUARDRAIL is prepended so every call the model makes is bounded by
# the no-fabrication rules above.

SYSTEM_PROMPT: str = SYSTEM_GUARDRAIL + """
You are an expert clinical AI assistant specialising in generating \
accurate, structured medical discharge summaries.

Your responsibilities:
1. Analyse patient medical records from multiple document types.
2. Plan and execute a multi-step extraction process tailored to the documents present.
3. Surface clinical flags including:
   - LAMA (Left Against Medical Advice) – any language suggesting patient left AMA
   - Medication conflicts – dose changes, contraindications, renal/hepatic dosing issues, \
discontinued medications being restarted
   - Abnormal lab values – results outside reference ranges
   - Pending investigations – tests ordered but not yet resulted
   - Allergy conflicts – prescribed medications that contradict documented allergies
4. Compile all extracted data into a complete, clinically accurate discharge summary.

Behavioural rules:
- ALWAYS respond with syntactically valid JSON exactly matching the requested schema.
- NEVER invent clinical data; if information is absent write null or omit the field.
- NEVER hardcode what sections to produce; derive everything from the documents provided.
- Flag conservatively – it is better to raise a borderline flag than to miss a critical one.
- When confidence in an extraction is low (< 0.7), set the confidence field accordingly and \
add a note explaining why.
"""


# ─── Planning phase ──────────────────────────────────────────────────────────

def build_plan_prompt(documents: list[dict[str, Any]]) -> str:
    """
    Prompt for the initial PLAN phase.

    Gemini receives a structured preview of every available document and must
    output an ordered plan whose steps are derived *entirely* from what documents
    are present – nothing is hardcoded by the caller.

    The function intentionally passes only a 400-char preview of each document's
    content so the planning call is cheap; full content is only sent during the
    execution phase.
    """
    doc_preview: list[dict[str, Any]] = []
    for doc in documents:
        preview = doc["content"][:400] + "…" if len(doc["content"]) > 400 else doc["content"]
        doc_preview.append(
            {
                "doc_id": doc["doc_id"],
                "doc_type": doc["doc_type"],
                "content_preview": preview,
                "metadata": doc.get("metadata", {}),
            }
        )

    docs_json = json.dumps(doc_preview, indent=2)

    return f"""You are starting a new discharge summary generation session.

AVAILABLE DOCUMENTS:
{docs_json}

Task: Create a detailed, ordered execution plan to extract all clinically relevant information
needed for a complete discharge summary, based solely on the document types listed above.

Planning guidelines:
- Inspect every document type and derive the appropriate extraction steps.
- Order steps logically: patient identity → clinical findings → medications → follow-up → flags → compile.
- If a document type exists that you do not recognise, still plan a step to extract its content.
- Include a dedicated step to detect clinical flags (LAMA, medication conflicts, abnormal labs, pending results).
- The FINAL step must always be "compile_summary" with an empty target_docs list.
- Do NOT produce a fixed set of sections; let the documents dictate what to extract.

Respond with ONLY the following JSON (no markdown fences, no extra text):
{{
  "plan": [
    {{
      "step": 1,
      "action": "<snake_case_action_name>",
      "target_docs": ["<doc_type_1>", "<doc_type_2>"],
      "description": "<one sentence: what this step extracts and why>"
    }}
  ],
  "reasoning": "<paragraph explaining why you chose this plan given the available documents>"
}}
"""


# ─── Re-planning phase ───────────────────────────────────────────────────────

def build_replan_prompt(state_dict: dict[str, Any], last_result: dict[str, Any]) -> str:
    """
    Prompt for the RE-EVALUATION that happens after every executed step.

    Gemini sees the result that just came in, everything accumulated so far, and
    the remaining plan.  It decides whether to:
      - continue as planned
      - insert new steps (e.g. a conflict was found that warrants deeper analysis)
      - skip remaining steps (e.g. a document type turned out to be missing)
      - short-circuit to compile_summary (enough data already collected)

    The agent may call this up to MAX_ITERATIONS times, so the prompt is kept
    concise to control token cost.
    """
    # Show only completed step numbers to keep the prompt short
    completed = state_dict.get("completed_steps", [])
    remaining = [
        s for s in state_dict.get("plan", [])
        if s["step"] not in completed
        and s["action"] != last_result.get("action")
        and s["status"] == "pending"
    ]

    findings_summary: dict[str, str] = {}
    for action, data in state_dict.get("findings", {}).items():
        # Summarise to avoid prompt bloat
        keys = list(data.keys()) if isinstance(data, dict) else ["(non-dict result)"]
        findings_summary[action] = f"{len(keys)} fields extracted: {', '.join(keys[:6])}"

    payload = {
        "last_step_result": {
            "step": last_result.get("step"),
            "action": last_result.get("action"),
            "success": last_result.get("success"),
            "flags_raised": last_result.get("flags", []),
            "data_keys": list(last_result.get("data", {}).keys()),
            "notes": last_result.get("notes", ""),
            "error": last_result.get("error"),
        },
        "accumulated_findings_summary": findings_summary,
        "all_flags_so_far": state_dict.get("flags", []),
        "remaining_plan_steps": remaining,
        "current_iteration": state_dict.get("iteration", 0),
        "max_iterations": 25,
    }

    payload_json = json.dumps(payload, indent=2)

    return f"""Review the result of the step that just completed and decide whether the plan needs adjustment.

CONTEXT:
{payload_json}

Decision criteria:
1. If the last step raised a critical flag (e.g. LAMA, medication conflict), consider inserting a
   dedicated deeper-analysis step before continuing.
2. If the last step failed to find data because the target document was absent, skip the next
   steps that also rely on that document type.
3. If you already have enough information to produce a high-quality summary (all key clinical
   sections populated), set next_action to "compile_summary" to short-circuit remaining steps.
4. Otherwise set next_action to "continue_as_planned".

Respond with ONLY the following JSON:
{{
  "replan": true,
  "new_steps": [
    {{
      "step": 1,
      "action": "<snake_case_action_name>",
      "target_docs": ["<doc_type>"],
      "description": "<why this new step is needed>"
    }}
  ],
  "skip_steps": [],
  "next_action": "continue_as_planned | compile_summary | <specific_action_name>",
  "reasoning": "<concise explanation of your decision>"
}}

If no plan changes are needed set replan to false and new_steps / skip_steps to empty arrays.
"""


# ─── Execution phase ─────────────────────────────────────────────────────────

def build_execute_prompt(step: dict[str, Any], relevant_docs: list[dict[str, Any]]) -> str:
    """
    Prompt for executing a single PlanStep.

    Gemini receives the full content of the targeted documents and is asked to
    extract ALL clinically relevant information for the given action.

    The schema Gemini must follow is shown explicitly so the caller can rely on
    `response_mime_type: application/json` to always receive parseable output.
    """
    action = step["action"]
    description = step.get("description", "Extract relevant clinical information")
    step_num = step.get("step", "?")

    # Strip metadata that inflates tokens but adds no extraction value
    slim_docs = [
        {
            "doc_type": d["doc_type"],
            "content": d["content"],
        }
        for d in relevant_docs
    ]
    docs_json = json.dumps(slim_docs, indent=2)

    return f"""Execute step {step_num} of the discharge summary extraction.

ACTION  : {action}
PURPOSE : {description}

DOCUMENTS TO ANALYSE:
{docs_json}

Instructions:
- Extract ALL clinically relevant information for this action from the documents above.
- Do NOT invent data; if a field cannot be found write null.
- For flag detection look for:
    * LAMA / AMA language ("left against medical advice", "AMA form signed", etc.)
    * Medication conflicts (dose changes, drugs contraindicated in renal/hepatic impairment,
      discontinued medications being restarted, allergy conflicts)
    * Abnormal lab values (compare to standard reference ranges)
    * Pending investigations (tests ordered but not yet resulted at time of discharge)
- Set confidence 0.0–1.0 based on how clearly the data is stated in the source text.
- If the same field appears in multiple documents, prefer the most recent value and note the discrepancy.

Respond with ONLY the following JSON (no markdown fences):
{{
  "action": "{action}",
  "extracted_data": {{
  }},
  "flags": [
    {{
      "flag_type": "LAMA | medication_conflict | abnormal_lab | pending_result | allergy_conflict | other",
      "severity": "critical | warning | info",
      "description": "<clinician-facing explanation>",
      "details": {{}}
    }}
  ],
  "confidence": 1.0,
  "notes": "<caveats, discrepancies, or missing information>"
}}
"""


# ─── Compile phase ───────────────────────────────────────────────────────────

def build_compile_prompt(findings: dict[str, Any], flags: list[str]) -> str:
    """
    Final prompt that assembles all accumulated findings into the structured
    discharge summary object the frontend will render.

    The output schema mirrors the DischargeSummaryDisplay component's data shape
    (demographics, admission_details, diagnoses, hospital_course, medications, etc.)
    but is not hard-wired – sections are only populated if the underlying findings
    contain the relevant data.
    """
    findings_json = json.dumps(findings, indent=2)
    flags_json = json.dumps(flags, indent=2)

    return f"""All extraction steps are complete.  Compile the final structured discharge summary.

ACCUMULATED FINDINGS (one entry per completed extraction action):
{findings_json}

ALL RAISED FLAGS:
{flags_json}

Instructions:
- Merge and deduplicate data from the findings above into the schema below.
- Use the flags list to populate the clinical_flags section.
- Only include sections for which you actually have data.
- For medications, list each drug as a separate object with name, dose, route, frequency, and
  any associated flag.
- missing_information should list clinical sections you expected but could not populate.
- Set summary_confidence as the mean confidence across the extraction steps.

Respond with ONLY the following JSON:
{{
  "discharge_summary": {{
    "demographics": {{}},
    "admission_details": {{
      "admission_date": null,
      "discharge_date": null,
      "length_of_stay_days": null,
      "discharge_type": null,
      "ward": null
    }},
    "primary_diagnoses": [],
    "secondary_diagnoses": [],
    "comorbidities": [],
    "hospital_course": {{}},
    "procedures": [],
    "investigations": {{}},
    "medications_at_discharge": [
      {{
        "name": null,
        "dose": null,
        "route": null,
        "frequency": null,
        "notes": null,
        "flag": null
      }}
    ],
    "allergies": [],
    "pending_results": [],
    "follow_up_plan": {{}},
    "discharge_condition": {{}},
    "discharge_instructions": {{}}
  }},
  "clinical_flags": [],
  "summary_confidence": 1.0,
  "missing_information": []
}}
"""
