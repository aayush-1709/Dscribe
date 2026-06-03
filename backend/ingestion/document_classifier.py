"""
DocumentClassifier – classifies an extracted document into a medical DocumentType.

Two-phase strategy (minimises Gemini quota usage on free tier):

  Phase 1 – Keyword matching (zero Gemini calls):
    Scans the first 3 000 chars for distinctive medical keywords.
    If ≥ 2 keywords for a single type are found, returns that type with
    confidence proportional to the keyword count (capped at 0.95).

  Phase 2 – Gemini fallback (only when keywords are ambiguous/absent):
    Sends the first CLASSIFICATION_PREVIEW_CHARS chars to gemini with a
    JSON-structured prompt.  If confidence < CONFIDENCE_RETRY_THRESHOLD
    a second attempt is made with a larger preview.
    Rate-limited: respects the module-level `_last_call_time` guard shared
    with the OCR pipeline.

Design decisions:
  - Only the first CLASSIFICATION_PREVIEW_CHARS characters of the document
    are sent to Gemini to keep the classification call cheap and fast.
  - The model is configured with response_mime_type: application/json.
  - If Gemini returns an unrecognised doc_type string the classifier falls
    back to UNKNOWN.
  - A confidence threshold below CONFIDENCE_THRESHOLD causes a re-run with
    a more verbose prompt (one retry).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Optional

import google.generativeai as genai

from backend.config import GEMINI_API_KEY, GEMINI_TEMPERATURE, MODEL_NAME, OCR_INTER_PAGE_DELAY
from backend.agent.resilience import GeminiCallHandler
from backend.ingestion.models import ClassificationResult, DocumentType

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

CLASSIFICATION_PREVIEW_CHARS: int = 2_000
CONFIDENCE_RETRY_THRESHOLD: float = 0.60

# ── Module-level rate-limiter (shared with pdf_extractor) ────────────────────
_last_classify_call_time: float = 0.0

# ── Keyword rules for Phase-1 (no Gemini needed) ─────────────────────────────
# Each entry: doc_type value → list of distinctive lower-case keywords
_KEYWORD_RULES: dict[str, list[str]] = {
    "admission_note": [
        "admission note", "admitted", "presenting complaint", "chief complaint",
        "history of presenting", "reason for admission", "history of present illness",
        "hopi:", "presenting history",
    ],
    "lab_report": [
        "laboratory", "lab report", "test result", "blood test", "haemoglobin",
        "hemoglobin", "glucose", "creatinine", "urea", "wbc", "rbc", "hba1c",
        "potassium", "sodium", "chloride", "bilirubin", "platelet", "reference range",
        "serum", "plasma", "specimen", "collected:",
    ],
    "medication_chart": [
        "medication", "prescribed", "drug chart", "oral", "intravenous",
        "tablet", "capsule", "injection", "infusion", "once daily", "twice daily",
        "bd ", "tds ", "qds ", " prn", "dose:", "route:", "mg ", "mcg ", "units",
    ],
    "discharge_summary": [
        "discharge summary", "discharged on", "discharge date", "discharge plan",
        "follow-up", "follow up appointment", "instructions on discharge",
        "condition on discharge", "medications on discharge",
    ],
    "progress_note": [
        "progress note", "ward round", "assessment:", "plan:", "patient reports",
        "clinically", "day 1:", "day 2:", "day 3:", "day 4:", "day 5:",
        "examination today", "review:",
    ],
    "nursing_notes": [
        "nursing note", "vital signs", "blood pressure:", "bp:", "pulse rate",
        "temperature:", "spo2", "oxygen saturation", "fluid balance", "intake:",
        "output:", "nursing assessment",
    ],
    "consultation_sheet": [
        "consultation", "referred to", "opinion from", "specialist review",
        "cardiology", "nephrology", "endocrinology", "neurology", "consultant:",
        "referral",
    ],
    "radiology_report": [
        "radiology", "x-ray", "xray", "ct scan", "mri ", "ultrasound", "ecg",
        "echo", "impression:", "findings:", "imaging", "scan report",
    ],
    "icu_chart": [
        "icu", "intensive care", "ventilator", "sedation score", "vasopressor",
        "critical care", "cvp", "map:", "peep", "fio2",
    ],
    "procedure_chart": [
        "procedure", "operation note", "surgical", "anaesthesia", "anesthesia",
        "consent", "theatre", "incision", "post-operative",
    ],
}


def _keyword_classify(text: str) -> Optional[ClassificationResult]:
    """
    Fast keyword-based classification — zero Gemini calls.

    Returns a ClassificationResult when ≥ 2 keywords for a single type
    are found.  Returns None when the text is too ambiguous for keyword
    matching (caller should fall back to Gemini).
    """
    text_lower = text[:3_000].lower()

    scores: dict[str, int] = {}
    for doc_type, keywords in _KEYWORD_RULES.items():
        hit = sum(1 for kw in keywords if kw in text_lower)
        if hit > 0:
            scores[doc_type] = hit

    if not scores:
        return None

    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]

    if best_score < 2:
        return None  # too ambiguous — use Gemini

    # confidence: 0.70 base + 0.04 per extra keyword, max 0.95
    confidence = min(0.95, 0.70 + (best_score - 2) * 0.04)

    logger.debug(
        "Keyword classifier: type=%s score=%d confidence=%.2f",
        best_type, best_score, confidence,
    )
    return ClassificationResult(
        doc_type=DocumentType(best_type),
        confidence=confidence,
        reasoning=f"Keyword match ({best_score} signals): {best_type}",
    )


# ── Prompts ──────────────────────────────────────────────────────────────────

_CLASSIFICATION_SYSTEM: str = (
    "You are a medical document classification assistant. "
    "You will be given text extracted from a hospital document. "
    "Classify it into exactly one of the allowed document types. "
    "Always respond with valid JSON matching the requested schema."
)

_VALID_TYPES: str = (
    "admission_note, progress_note, lab_report, medication_chart, "
    "nursing_notes, consultation_sheet, radiology_report, discharge_summary, "
    "icu_chart, procedure_chart, unknown"
)


def _build_classification_prompt(text_preview: str) -> str:
    return f"""Classify the following medical document text into one of these types:
{_VALID_TYPES}

DOCUMENT TEXT (first {CLASSIFICATION_PREVIEW_CHARS} characters):
{text_preview}

Respond with ONLY this JSON (no markdown fences, no extra text):
{{
  "doc_type": "<one of the valid types listed above>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one sentence explaining the classification decision>"
}}
"""


class DocumentClassifier:
    """
    Classifies an extracted document text into a DocumentType.

    Tries keyword matching first (free).  Falls back to Gemini only when
    the keyword-based confidence is insufficient.
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=_CLASSIFICATION_SYSTEM,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=GEMINI_TEMPERATURE,
            ),
        )
        self._gemini = GeminiCallHandler(model=self._model)
        logger.info("DocumentClassifier initialised with model: %s", MODEL_NAME)

    # ─── Public API ──────────────────────────────────────────────────────────

    async def classify(self, text: str) -> ClassificationResult:
        """
        Classify `text` into a DocumentType.

        Phase 1: keyword matching (always attempted first, no Gemini call).
        Phase 2: Gemini (only if keyword confidence < CONFIDENCE_RETRY_THRESHOLD).
        """
        # ── Phase 1: keyword-based (free) ────────────────────────────────────
        kw_result = _keyword_classify(text)
        if kw_result is not None and kw_result.confidence >= CONFIDENCE_RETRY_THRESHOLD:
            logger.debug(
                "Skipping Gemini classification — keyword result sufficient "
                "(type=%s conf=%.2f)", kw_result.doc_type, kw_result.confidence,
            )
            return kw_result

        # ── Phase 2: Gemini fallback (rate-limited) ───────────────────────────
        logger.debug("Keyword classification insufficient — using Gemini")
        result = await self._classify_once_rate_limited(text, CLASSIFICATION_PREVIEW_CHARS)

        # One retry with a larger preview if confidence is still too low
        if result.confidence < CONFIDENCE_RETRY_THRESHOLD:
            logger.debug(
                "Low confidence (%.2f) on first Gemini classification – retrying",
                result.confidence,
            )
            retry = await self._classify_once_rate_limited(text, CLASSIFICATION_PREVIEW_CHARS * 2)
            if retry.confidence >= result.confidence:
                return retry

        return result

    # ─── Internal ────────────────────────────────────────────────────────────

    async def _classify_once_rate_limited(self, text: str, preview_len: int) -> ClassificationResult:
        """Rate-limited wrapper around _classify_once."""
        global _last_classify_call_time

        elapsed = time.monotonic() - _last_classify_call_time
        if elapsed < OCR_INTER_PAGE_DELAY:
            wait = OCR_INTER_PAGE_DELAY - elapsed
            logger.debug("Classifier rate-limit: sleeping %.1fs", wait)
            await asyncio.sleep(wait)

        _last_classify_call_time = time.monotonic()
        return await self._classify_once(text, preview_len)

    async def _classify_once(self, text: str, preview_len: int) -> ClassificationResult:
        """Single Gemini classification call."""
        preview = text[:preview_len].strip()
        if not preview:
            return ClassificationResult(
                doc_type=DocumentType.UNKNOWN,
                confidence=0.0,
                reasoning="Empty document text – cannot classify",
            )

        prompt = _build_classification_prompt(preview)

        gem_result = await self._gemini.call(
            prompt=prompt,
            operation_name="classify_document",
            fallback_response={"doc_type": "unknown", "confidence": 0.0, "reasoning": ""},
        )
        if not gem_result.success:
            logger.warning("Classification Gemini call failed: %s", gem_result.error)
            return self._fallback(gem_result.error or "Gemini call failed")
        data = gem_result.data

        raw_type = str(data.get("doc_type", "unknown")).lower().replace("-", "_").strip()
        try:
            doc_type = DocumentType(raw_type)
        except ValueError:
            logger.warning("Unknown doc_type '%s' – defaulting to UNKNOWN", raw_type)
            doc_type = DocumentType.UNKNOWN

        confidence = float(data.get("confidence", 0.5))
        reasoning = str(data.get("reasoning", ""))

        return ClassificationResult(
            doc_type=doc_type,
            confidence=max(0.0, min(1.0, confidence)),
            reasoning=reasoning,
        )

    @staticmethod
    def _fallback(reason: str) -> ClassificationResult:
        return ClassificationResult(
            doc_type=DocumentType.UNKNOWN,
            confidence=0.0,
            reasoning=f"Classification failed: {reason}",
        )
