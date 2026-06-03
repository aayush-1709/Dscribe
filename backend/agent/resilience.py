"""
Comprehensive failure-handling infrastructure for the Dscribe backend.

Classes
───────
  RetryHandler        – generic async retry with exponential backoff
  TimeoutHandler      – asyncio.wait_for wrapper that never raises
  GeminiCallHandler   – wraps every Gemini API call with retry, timeout,
                        rate-limit handling, and JSON fallback
  PDFExtractionFallback – pdfplumber → PyMuPDF text → Gemini Vision cascade
  ToolExecutionGuard  – validates params, wraps tool.execute() in timeout

All classes follow the "never raise" contract: failures are encoded in the
result object so callers always receive a typed result rather than an exception.

Module-level observability
──────────────────────────
  GEMINI_CALL_STATS   – dict updated on every GeminiCallHandler.call() invocation
  get_gemini_stats()  – returns current stats (used by the health endpoint)
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TYPE_CHECKING

import google.generativeai as genai
from pydantic import BaseModel, Field

from backend.config import (
    GEMINI_API_KEY,
    GEMINI_TEMPERATURE,
    GEMINI_TIMEOUT_SECONDS,
    MAX_RETRIES,
    BACKOFF_BASE,
    MODEL_NAME,
    TOOL_EXECUTION_TIMEOUT_SECONDS,
    PDF_EXTRACTION_TIMEOUT_SECONDS,
)

if TYPE_CHECKING:
    from backend.agent.tools.base import BaseTool

logger = logging.getLogger(__name__)

# ── Safe exception imports (google-api-core may not always be present) ────────

try:
    from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable
except ImportError:
    ResourceExhausted = None   # type: ignore[assignment,misc]
    ServiceUnavailable = None  # type: ignore[assignment,misc]

try:
    from google.generativeai.types import BlockedPromptException
except ImportError:
    try:
        from google.generativeai.types.generation_types import BlockedPromptException  # type: ignore[no-redef]
    except ImportError:
        BlockedPromptException = None  # type: ignore[assignment,misc]

# ── Rate-limit hold-off ───────────────────────────────────────────────────────
RATE_LIMIT_WAIT_SECONDS: float = 60.0

# ── Clinical extraction fallback (used when Gemini cannot be reached) ─────────
CLINICAL_EXTRACTION_FALLBACK: dict[str, Any] = {
    "value": None,
    "extraction_failed": True,
    "reason": "Gemini call failed — manual review required",
}

# ── Module-level Gemini observability state ───────────────────────────────────
_stats_lock = threading.Lock()
GEMINI_CALL_STATS: dict[str, Any] = {
    "total_calls": 0,
    "successful_calls": 0,
    "failed_calls": 0,
    "timed_out_calls": 0,
    "blocked_calls": 0,
    "last_call_ts": None,
    "last_success_ts": None,
}


def _update_stats(success: bool, timed_out: bool = False, blocked: bool = False) -> None:
    with _stats_lock:
        GEMINI_CALL_STATS["total_calls"] += 1
        GEMINI_CALL_STATS["last_call_ts"] = datetime.now(timezone.utc).isoformat()
        if success:
            GEMINI_CALL_STATS["successful_calls"] += 1
            GEMINI_CALL_STATS["last_success_ts"] = GEMINI_CALL_STATS["last_call_ts"]
        else:
            GEMINI_CALL_STATS["failed_calls"] += 1
        if timed_out:
            GEMINI_CALL_STATS["timed_out_calls"] += 1
        if blocked:
            GEMINI_CALL_STATS["blocked_calls"] += 1


def get_gemini_stats() -> dict[str, Any]:
    """Return a snapshot of Gemini call statistics (thread-safe)."""
    with _stats_lock:
        return dict(GEMINI_CALL_STATS)


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic result models
# ═══════════════════════════════════════════════════════════════════════════════

class RetryResult(BaseModel):
    success: bool
    result: Any = None
    final_error: Optional[str] = None
    attempts: int = 1
    not_retryable: bool = False


class TimeoutResult(BaseModel):
    success: bool
    result: Any = None
    timed_out: bool = False
    operation_name: str = ""


class GeminiResult(BaseModel):
    """
    Output of GeminiCallHandler.call().

    `data` is the parsed JSON dict (or fallback_response on any failure).
    `text` is the raw response string for callers that need to re-parse.
    """
    success: bool
    text: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    parse_failed: bool = False
    timed_out: bool = False
    blocked: bool = False
    rate_limited: bool = False
    attempts: int = 1
    error: Optional[str] = None
    operation_name: str = ""


class ExtractionFallbackResult(BaseModel):
    """Output of PDFExtractionFallback.handle_extraction_failure()."""
    file_name: str
    success: bool
    extracted_text: str = ""
    method_used: str = "failed"
    error_chain: list[str] = Field(default_factory=list)
    note: str = (
        "Partial extraction — manual review of source document recommended"
    )


class SafeToolResult(BaseModel):
    """Output of ToolExecutionGuard.safe_execute()."""
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    timed_out: bool = False
    tool_name: str = ""
    validation_error: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════════
# 1. RetryHandler
# ═══════════════════════════════════════════════════════════════════════════════

class RetryHandler:
    """
    Generic async retry with exponential backoff.

    Usage:
        handler = RetryHandler()
        result = await handler.execute_with_retry(
            func=my_async_fn,
            args=(arg1,),
            kwargs={"key": "val"},
            operation_name="my_operation",
        )
        if result.success:
            use(result.result)
    """

    async def execute_with_retry(
        self,
        func: Callable,
        args: tuple = (),
        kwargs: Optional[dict[str, Any]] = None,
        max_retries: int = MAX_RETRIES,
        backoff_base: float = BACKOFF_BASE,
        retryable_exceptions: tuple = (Exception,),
        non_retryable_exceptions: tuple = (),
        operation_name: str = "operation",
    ) -> RetryResult:
        """
        Execute `func(*args, **kwargs)` up to `max_retries` times.

        - Attempt 1: immediate
        - Attempt 2: after backoff_base^1 seconds
        - Attempt 3: after backoff_base^2 seconds
        - Returns RetryResult(success=False) if all attempts fail; never raises.
        """
        if kwargs is None:
            kwargs = {}

        last_error: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                result = await func(*args, **kwargs)
                logger.debug(
                    "RetryHandler [%s]: succeeded on attempt %d", operation_name, attempt
                )
                return RetryResult(success=True, result=result, attempts=attempt)

            except non_retryable_exceptions as exc:
                logger.warning(
                    "RetryHandler [%s]: non-retryable exception on attempt %d: %s",
                    operation_name, attempt, exc,
                )
                return RetryResult(
                    success=False,
                    final_error=str(exc),
                    attempts=attempt,
                    not_retryable=True,
                )

            except retryable_exceptions as exc:  # type: ignore[misc]
                last_error = exc
                if attempt < max_retries:
                    wait = backoff_base ** attempt
                    logger.warning(
                        "RetryHandler [%s]: attempt %d/%d failed (%s). "
                        "Retrying in %.1fs…",
                        operation_name, attempt, max_retries, exc, wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error(
                        "RetryHandler [%s]: all %d attempt(s) exhausted. "
                        "Final error: %s",
                        operation_name, max_retries, exc,
                    )

        return RetryResult(
            success=False,
            final_error=str(last_error) if last_error else "Unknown error",
            attempts=max_retries,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TimeoutHandler
# ═══════════════════════════════════════════════════════════════════════════════

class TimeoutHandler:
    """
    Wraps a coroutine in asyncio.wait_for.  Always returns a TimeoutResult —
    never raises asyncio.TimeoutError.
    """

    async def execute_with_timeout(
        self,
        func: Callable,
        timeout_seconds: float,
        fallback_value: Any = None,
        operation_name: str = "operation",
        args: tuple = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> TimeoutResult:
        """
        Run `func(*args, **kwargs)` with a wall-clock timeout.

        Returns TimeoutResult(timed_out=True, result=fallback_value) on timeout.
        """
        if kwargs is None:
            kwargs = {}
        try:
            result = await asyncio.wait_for(
                func(*args, **kwargs), timeout=timeout_seconds
            )
            return TimeoutResult(
                success=True,
                result=result,
                timed_out=False,
                operation_name=operation_name,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "TimeoutHandler [%s]: timed out after %.1fs. "
                "Returning fallback value.",
                operation_name,
                timeout_seconds,
            )
            return TimeoutResult(
                success=False,
                result=fallback_value,
                timed_out=True,
                operation_name=operation_name,
            )
        except Exception as exc:
            logger.error("TimeoutHandler [%s]: unexpected error: %s", operation_name, exc)
            return TimeoutResult(
                success=False,
                result=fallback_value,
                timed_out=False,
                operation_name=operation_name,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. GeminiCallHandler
# ═══════════════════════════════════════════════════════════════════════════════

class GeminiCallHandler:
    """
    Drop-in wrapper for every Gemini API call.

    Handles:
      ResourceExhausted (429)           → wait 60s, then retry
      ServiceUnavailable (503)           → exponential backoff retry
      BlockedPromptException             → log + return fallback (not retried)
      JSONDecodeError on response.text   → regex JSON extraction attempt;
                                           if still fails → return fallback_response
      asyncio.TimeoutError               → return fallback_response
      Any other exception                → log full traceback, return fallback

    Usage (wrapping an existing model):
        handler = GeminiCallHandler(model=self._model)
        result = await handler.call(prompt, operation_name="extract_step",
                                    fallback_response=CLINICAL_EXTRACTION_FALLBACK)
        if result.success:
            data = result.data
        else:
            # data is already the fallback_response

    Usage (standalone, creates its own model):
        handler = GeminiCallHandler(system_instruction="You are …")
        result = await handler.call(prompt, ...)
    """

    def __init__(
        self,
        model: Optional[genai.GenerativeModel] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        if model is not None:
            self._model = model
        elif system_instruction is not None:
            if not GEMINI_API_KEY:
                raise EnvironmentError("GEMINI_API_KEY is not set.")
            genai.configure(api_key=GEMINI_API_KEY)
            self._model = genai.GenerativeModel(
                model_name=MODEL_NAME,
                system_instruction=system_instruction,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=temperature,
                ),
            )
        else:
            raise ValueError("Provide either `model` or `system_instruction`.")

        self._retry = RetryHandler()
        self._timeout = TimeoutHandler()

    # ── Public ────────────────────────────────────────────────────────────────

    async def call(
        self,
        prompt: str,
        operation_name: str = "gemini_call",
        fallback_response: Optional[dict[str, Any]] = None,
        system_instruction: Optional[str] = None,
        response_schema: Optional[dict[str, Any]] = None,
    ) -> GeminiResult:
        """
        Execute a Gemini call with full resilience wrapping.

        Parameters
        ──────────
        prompt             : The user-turn prompt.
        operation_name     : Human-readable label for logs and traces.
        fallback_response  : Dict returned verbatim when the call fails.
                             For clinical extraction always use:
                             CLINICAL_EXTRACTION_FALLBACK
        system_instruction : If provided, a per-call model override is created.
                             Use only when the instruction genuinely changes.
        response_schema    : Unused (kept for interface symmetry); JSON mode is
                             set at model construction time.
        """
        fb = fallback_response or CLINICAL_EXTRACTION_FALLBACK

        # Use a per-call model when system_instruction is explicitly overridden
        model = (
            self._make_temp_model(system_instruction)
            if system_instruction
            else self._model
        )

        try:
            result = await self._call_with_resilience(model, prompt, operation_name, fb)
            return result
        except Exception as exc:
            # Absolute last-resort guard — should never reach here
            logger.critical(
                "GeminiCallHandler [%s]: unhandled exception escaped resilience layer: %s\n%s",
                operation_name, exc, traceback.format_exc(),
            )
            _update_stats(success=False)
            return GeminiResult(
                success=False,
                data=fb,
                error=f"Unhandled: {exc}",
                operation_name=operation_name,
            )

    # ── Internal ─────────────────────────────────────────────────────────────

    async def _call_with_resilience(
        self,
        model: genai.GenerativeModel,
        prompt: str,
        operation_name: str,
        fallback: dict[str, Any],
    ) -> GeminiResult:
        """Core call loop with retry, rate-limit handling, and JSON parsing."""

        last_error: Optional[str] = None
        max_attempts = MAX_RETRIES + 1   # attempt 0 = first try

        for attempt in range(1, max_attempts + 1):
            try:
                # ── Timeout guard ─────────────────────────────────────────────
                timeout_result = await self._timeout.execute_with_timeout(
                    func=model.generate_content_async,
                    timeout_seconds=GEMINI_TIMEOUT_SECONDS,
                    fallback_value=None,
                    operation_name=operation_name,
                    args=(prompt,),
                )

                if timeout_result.timed_out or timeout_result.result is None:
                    _update_stats(success=False, timed_out=True)
                    logger.warning(
                        "GeminiCallHandler [%s]: attempt %d timed out",
                        operation_name, attempt,
                    )
                    if attempt < max_attempts:
                        await asyncio.sleep(BACKOFF_BASE ** attempt)
                        continue
                    return GeminiResult(
                        success=False,
                        data=fallback,
                        timed_out=True,
                        attempts=attempt,
                        error="Gemini call timed out",
                        operation_name=operation_name,
                    )

                response = timeout_result.result
                raw_text: str = response.text.strip()

                # ── JSON parsing ──────────────────────────────────────────────
                parsed, parse_failed = self._parse_json(raw_text, operation_name)
                if parse_failed:
                    parsed = fallback

                _update_stats(success=not parse_failed)
                return GeminiResult(
                    success=not parse_failed,
                    text=raw_text,
                    data=parsed,
                    parse_failed=parse_failed,
                    attempts=attempt,
                    error="JSON parse failed; fallback used" if parse_failed else None,
                    operation_name=operation_name,
                )

            except Exception as exc:
                # ── Classify exception ────────────────────────────────────────
                exc_type = type(exc)
                exc_name = exc_type.__name__
                exc_str = str(exc)

                # Blocked prompt — not retryable
                if BlockedPromptException and isinstance(exc, BlockedPromptException):
                    logger.warning(
                        "GeminiCallHandler [%s]: prompt blocked by safety filter",
                        operation_name,
                    )
                    _update_stats(success=False, blocked=True)
                    return GeminiResult(
                        success=False,
                        data=fallback,
                        blocked=True,
                        attempts=attempt,
                        error=f"Prompt blocked: {exc_str}",
                        operation_name=operation_name,
                    )

                # Rate limit — wait 60s then retry
                if ResourceExhausted and isinstance(exc, ResourceExhausted):
                    logger.warning(
                        "GeminiCallHandler [%s]: rate limited (attempt %d). "
                        "Waiting %.0fs…",
                        operation_name, attempt, RATE_LIMIT_WAIT_SECONDS,
                    )
                    _update_stats(success=False)
                    if attempt < max_attempts:
                        await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
                        continue
                    return GeminiResult(
                        success=False,
                        data=fallback,
                        rate_limited=True,
                        attempts=attempt,
                        error=f"Rate limit exhausted after {attempt} attempt(s)",
                        operation_name=operation_name,
                    )

                # Service unavailable — exponential backoff
                if ServiceUnavailable and isinstance(exc, ServiceUnavailable):
                    wait = BACKOFF_BASE ** attempt
                    logger.warning(
                        "GeminiCallHandler [%s]: service unavailable (attempt %d). "
                        "Retrying in %.1fs…",
                        operation_name, attempt, wait,
                    )
                    _update_stats(success=False)
                    if attempt < max_attempts:
                        await asyncio.sleep(wait)
                        continue

                # All other exceptions — log + backoff
                last_error = f"{exc_name}: {exc_str}"
                logger.error(
                    "GeminiCallHandler [%s]: attempt %d/%d failed – %s",
                    operation_name, attempt, max_attempts, last_error,
                )
                _update_stats(success=False)
                if attempt < max_attempts:
                    await asyncio.sleep(BACKOFF_BASE ** attempt)
                    continue

        return GeminiResult(
            success=False,
            data=fallback,
            attempts=max_attempts,
            error=last_error or "All retries exhausted",
            operation_name=operation_name,
        )

    @staticmethod
    def _parse_json(text: str, context: str) -> tuple[dict[str, Any], bool]:
        """
        Parse JSON from a Gemini response string.

        First tries json.loads directly.  If that fails, attempts to extract
        a JSON object or array using regex before giving up.

        Returns (parsed_dict, parse_failed).
        """
        # Strip markdown fences (Gemini occasionally wraps even with JSON mode)
        cleaned = text
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-z]*\n?", "", cleaned, flags=re.MULTILINE)
            cleaned = re.sub(r"\n?```$", "", cleaned, flags=re.MULTILINE)
            cleaned = cleaned.strip()

        # Attempt 1: direct parse
        try:
            return json.loads(cleaned), False
        except json.JSONDecodeError:
            pass

        # Attempt 2: regex extraction of outermost {...}
        obj_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if obj_match:
            try:
                return json.loads(obj_match.group()), False
            except json.JSONDecodeError:
                pass

        # Attempt 3: regex extraction of outermost [...]
        arr_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if arr_match:
            try:
                parsed = json.loads(arr_match.group())
                return {"items": parsed}, False
            except json.JSONDecodeError:
                pass

        logger.warning(
            "GeminiCallHandler [%s]: JSON extraction failed after 3 strategies. "
            "Raw prefix: %s",
            context, text[:120],
        )
        return {}, True

    @staticmethod
    def _make_temp_model(system_instruction: str) -> genai.GenerativeModel:
        """Create a one-off model with an overridden system instruction."""
        return genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=system_instruction,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 4. PDFExtractionFallback
# ═══════════════════════════════════════════════════════════════════════════════

class PDFExtractionFallback:
    """
    Multi-stage fallback cascade for PDF text extraction.

    Tries each method in order, stopping at the first success:
      1. pdfplumber  (text layer)
      2. PyMuPDF     (direct text extraction from fitz)
      3. Gemini Vision (OCR on page images)
      4. Mark as "extraction_failed" – never silently skips a file

    Always reports the full error_chain regardless of outcome.
    """

    _OCR_PROMPT = (
        "You are a medical document OCR assistant. "
        "Extract ALL text from this medical document image exactly as written. "
        "Preserve structure, tables, numbers, medication names, dates, and dosages precisely. "
        "Never add information not visible in the image. "
        "Return plain text only."
    )

    async def handle_extraction_failure(
        self, file_path: str, error: Exception
    ) -> ExtractionFallbackResult:
        """
        Attempt to recover text extraction from `file_path` after an initial failure.

        Parameters
        ──────────
        file_path : absolute path to the PDF file
        error     : the exception from the primary extraction attempt
        """
        import os
        file_name = os.path.basename(file_path)
        error_chain: list[str] = [f"Primary extraction: {type(error).__name__}: {error}"]

        # ── Stage 2: PyMuPDF text extraction ─────────────────────────────────
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(self._extract_with_pymupdf, file_path),
                timeout=PDF_EXTRACTION_TIMEOUT_SECONDS,
            )
            if text and len(text.strip()) > 20:
                logger.info(
                    "PDFExtractionFallback [%s]: recovered via PyMuPDF", file_name
                )
                return ExtractionFallbackResult(
                    file_name=file_name,
                    success=True,
                    extracted_text=text,
                    method_used="pymupdf_text",
                    error_chain=error_chain,
                )
            error_chain.append("PyMuPDF text: returned empty text")
        except Exception as fitz_exc:
            error_chain.append(f"PyMuPDF text: {type(fitz_exc).__name__}: {fitz_exc}")

        # ── Stage 3: Gemini Vision OCR ────────────────────────────────────────
        try:
            text = await asyncio.wait_for(
                self._extract_with_gemini_vision(file_path),
                timeout=PDF_EXTRACTION_TIMEOUT_SECONDS * 2,
            )
            if text and len(text.strip()) > 20:
                logger.info(
                    "PDFExtractionFallback [%s]: recovered via Gemini Vision", file_name
                )
                return ExtractionFallbackResult(
                    file_name=file_name,
                    success=True,
                    extracted_text=text,
                    method_used="gemini_vision",
                    error_chain=error_chain,
                )
            error_chain.append("Gemini Vision: returned empty text")
        except Exception as vision_exc:
            error_chain.append(f"Gemini Vision: {type(vision_exc).__name__}: {vision_exc}")

        # ── Stage 4: total failure – report it ────────────────────────────────
        logger.error(
            "PDFExtractionFallback [%s]: all extraction methods failed. "
            "Error chain: %s",
            file_name,
            " | ".join(error_chain),
        )
        return ExtractionFallbackResult(
            file_name=file_name,
            success=False,
            extracted_text="",
            method_used="failed",
            error_chain=error_chain,
            note=(
                "All extraction methods failed. "
                "Manual review of source document required."
            ),
        )

    @staticmethod
    def _extract_with_pymupdf(file_path: str) -> str:
        """Extract text using PyMuPDF's direct text reader (no OCR)."""
        import fitz   # PyMuPDF

        doc = fitz.open(file_path)
        pages: list[str] = []
        try:
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                if page_text.strip():
                    pages.append(f"--- PAGE {page_num} ---\n{page_text}")
        finally:
            doc.close()
        return "\n".join(pages)

    async def _extract_with_gemini_vision(self, file_path: str) -> str:
        """Render pages as images and run Gemini Vision OCR on each."""
        import fitz
        from PIL import Image

        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY not set")

        genai.configure(api_key=GEMINI_API_KEY)
        vision_model = genai.GenerativeModel(model_name=MODEL_NAME)

        def _render_pages() -> list[tuple[int, Image.Image]]:
            doc = fitz.open(file_path)
            results: list[tuple[int, Image.Image]] = []
            try:
                for page_num, page in enumerate(doc, start=1):
                    mat = fitz.Matrix(2.0, 2.0)
                    pix = page.get_pixmap(matrix=mat)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    results.append((page_num, img))
            finally:
                doc.close()
            return results

        pages_imgs = await asyncio.to_thread(_render_pages)
        ocr_pages: list[str] = []

        for page_num, img in pages_imgs:
            try:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                image_part = {"mime_type": "image/png", "data": buf.getvalue()}
                response = await vision_model.generate_content_async(
                    [image_part, self._OCR_PROMPT]
                )
                ocr_pages.append(f"--- PAGE {page_num} ---\n{response.text}")
            except Exception as exc:
                ocr_pages.append(f"--- PAGE {page_num} ---\n[OCR FAILED: {exc}]")

        return "\n".join(ocr_pages)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ToolExecutionGuard
# ═══════════════════════════════════════════════════════════════════════════════

class ToolExecutionGuard:
    """
    Safety wrapper for all agent tool invocations.

    Responsibilities:
      • Validate required params against the tool's parameters_schema.
      • Wrap execution in a configurable timeout.
      • Catch all exceptions and encode them in SafeToolResult.
      • Add a failure entry to the trace list on error.
      • NEVER behave as if a failed call succeeded.
    """

    def __init__(
        self,
        timeout_seconds: float = TOOL_EXECUTION_TIMEOUT_SECONDS,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._timeout = TimeoutHandler()

    async def safe_execute(
        self,
        tool: "BaseTool",
        params: dict[str, Any],
        trace: Optional[list[dict[str, Any]]] = None,
        tracer: Optional[Any] = None,  # Optional[AgentTracer] — avoids circular import
    ) -> SafeToolResult:
        """
        Execute `tool.execute(params)` safely.

        If validation fails, returns SafeToolResult(success=False, validation_error=...).
        If execution times out, returns SafeToolResult(success=False, timed_out=True).
        If execution raises, returns SafeToolResult(success=False, error=...).
        """
        # ── Param validation ──────────────────────────────────────────────────
        validation_error = self._validate_params(params, tool.parameters_schema, tool.name)
        if validation_error:
            logger.warning(
                "ToolExecutionGuard [%s]: param validation failed – %s",
                tool.name, validation_error,
            )
            failure = SafeToolResult(
                success=False,
                tool_name=tool.name,
                validation_error=validation_error,
            )
            self._append_trace(
                trace,
                action=f"tool_guard:{tool.name}",
                error=f"Param validation failed: {validation_error}",
            )
            return failure

        # ── Execution with timeout ────────────────────────────────────────────
        try:
            timeout_result = await self._timeout.execute_with_timeout(
                func=tool.execute,
                timeout_seconds=self._timeout_seconds,
                fallback_value=None,
                operation_name=tool.name,
                args=(params,),
                kwargs={"tracer": tracer} if tracer is not None else {},
            )

            if timeout_result.timed_out or timeout_result.result is None:
                msg = f"Tool '{tool.name}' timed out after {self._timeout_seconds}s"
                logger.warning("ToolExecutionGuard: %s", msg)
                self._append_trace(trace, action=f"tool_guard:{tool.name}", error=msg)
                return SafeToolResult(
                    success=False,
                    tool_name=tool.name,
                    timed_out=True,
                    error=msg,
                )

            tool_result = timeout_result.result
            # tool_result is a ToolCallResult
            return SafeToolResult(
                success=tool_result.success,
                data=tool_result.data,
                error=tool_result.error,
                tool_name=tool.name,
            )

        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.error(
                "ToolExecutionGuard [%s]: unhandled exception: %s\n%s",
                tool.name, err, traceback.format_exc(),
            )
            self._append_trace(trace, action=f"tool_guard:{tool.name}", error=err)
            return SafeToolResult(
                success=False,
                tool_name=tool.name,
                error=err,
            )

    @staticmethod
    def _validate_params(
        params: dict[str, Any],
        schema: dict[str, Any],
        tool_name: str,
    ) -> Optional[str]:
        """
        Check that all `required` fields in the JSON schema are present and non-null.
        Returns an error string on failure, None on success.
        """
        required: list[str] = schema.get("required", [])
        for field in required:
            if field not in params or params[field] is None:
                return f"Missing required parameter '{field}' for tool '{tool_name}'"
        return None

    @staticmethod
    def _append_trace(
        trace: Optional[list[dict[str, Any]]],
        action: str,
        error: Optional[str] = None,
    ) -> None:
        """Append a failure entry to the trace list if one is provided."""
        if trace is None:
            return
        trace.append({
            "action": action,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": error,
            "success": False,
        })
