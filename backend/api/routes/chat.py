"""
POST /api/session/{session_id}/chat

Gemini-powered Q&A about a generated discharge summary.

The endpoint:
1. Retrieves the compiled discharge summary stored for the session.
2. Builds a clinical context prompt (summary + flags + conflicts).
3. Sends the user message + conversation history to Gemini.
4. Returns the model's reply.

Requires a prior call to POST /api/session/{session_id}/generate.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import google.generativeai as genai
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.api import session_store
from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


# ── Request / response models ─────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    session_id: str


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_summary_context(result: dict[str, Any]) -> str:
    """Pull the compiled summary and key findings from wherever they live."""
    # result may be a raw ControlledResult dump or an agent_result dict
    agent = result.get("agent_result") or result

    compiled = (
        agent.get("compiled_summary")
        or agent.get("discharge_summary")
        or {}
    )

    flags: list[str] = agent.get("flags", [])
    conflicts_raw = (
        agent.get("conflict_summary", {}).get("all_conflicts", [])
        or agent.get("conflicts", [])
    )

    # Reconciliation diff table
    recon = agent.get("reconciliation_result") or {}
    diff = recon.get("diff_table", []) if isinstance(recon, dict) else []

    parts: list[str] = []

    if compiled:
        parts.append("=== DISCHARGE SUMMARY ===")
        parts.append(json.dumps(compiled, indent=2, default=str))

    if flags:
        parts.append("\n=== CLINICAL FLAGS ===")
        parts.extend(f"• {f}" for f in flags)

    if conflicts_raw:
        parts.append("\n=== CROSS-DOCUMENT CONFLICTS ===")
        for c in conflicts_raw[:10]:  # cap to keep context short
            if isinstance(c, dict):
                parts.append(
                    f"• [{c.get('severity','?')}] {c.get('field_name','?')}: "
                    f"{c.get('explanation','')}"
                )

    if diff:
        parts.append("\n=== MEDICATION CHANGES ===")
        for row in diff[:20]:
            if isinstance(row, dict):
                flag_note = f" ⚑ {row['flag']}" if row.get("flag") else ""
                parts.append(f"• {row.get('drug','?')} — {row.get('change','?')}: {row.get('reason','')}{flag_note}")

    return "\n".join(parts) if parts else "(No summary data available.)"


SYSTEM_PROMPT = """\
You are a clinical assistant helping a clinician review an AI-generated
discharge summary. The summary was produced by an AI agent and has NOT been
verified by a clinician — always remind the user to verify.

Answer questions concisely and accurately based ONLY on the provided summary.
If information is not in the summary, say so clearly — do NOT invent facts.
Always end answers about clinical decisions with:
"⚠ Please verify all information against the original source documents."
"""


# ── Endpoint ───────────────────────────────────────────────────────────────────

@router.post(
    "/session/{session_id}/chat",
    response_model=ChatResponse,
    summary="Ask a question about the generated discharge summary",
)
async def chat_with_summary(session_id: str, req: ChatRequest) -> ChatResponse:
    """
    Answer a clinical question about the discharge summary stored for a session.

    Prerequisites
    ─────────────
    A summary must already have been generated via POST /api/session/{id}/generate.
    """
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured on the server.",
        )

    # ── Load stored result ─────────────────────────────────────────────────────
    result = await session_store.get_result(session_id)
    if not result:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No summary found for session '{session_id}'. "
                "Generate a discharge summary first via POST /api/session/{id}/generate."
            ),
        )

    # ── Build context ──────────────────────────────────────────────────────────
    summary_context = _extract_summary_context(result)

    # ── Compose Gemini prompt ──────────────────────────────────────────────────
    history_text = ""
    for msg in req.history[-8:]:  # keep last 8 turns to stay within context
        prefix = "Clinician" if msg.role == "user" else "Assistant"
        history_text += f"\n{prefix}: {msg.content}"

    full_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"{summary_context}\n\n"
        f"--- Conversation so far ---{history_text}\n\n"
        f"Clinician: {req.message}\n"
        f"Assistant:"
    )

    # ── Call Gemini ────────────────────────────────────────────────────────────
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            generation_config=genai.GenerationConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=1024,
            ),
        )
        response = model.generate_content(full_prompt)
        reply = response.text.strip()
    except Exception as exc:
        logger.error("[%s] chat: Gemini call failed: %s", session_id, exc)
        raise HTTPException(
            status_code=502,
            detail=f"AI model call failed: {exc}",
        )

    return ChatResponse(reply=reply, session_id=session_id)
