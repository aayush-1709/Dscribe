"""
PDFExtractor – converts a PDF file into an IngestedDocument.

Extraction strategy (per page):
  1. Try pdfplumber to read the native text layer.
  2. If the page yields fewer than MIN_TEXT_CHARS characters, treat it as a
     scanned / image-only page.
  3. For image pages: render with PyMuPDF (fitz) at 2× zoom → PIL Image →
     send to Gemini Vision for OCR.
  4. If Gemini Vision also fails, mark the page as "extraction_failed" and
     record the error.

All CPU-bound operations (pdfplumber, fitz rendering, PIL) are executed in a
thread-pool via asyncio.to_thread() so the FastAPI event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import tempfile
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from backend.agent.tracer import AgentTracer

import re
import time

import fitz                  # PyMuPDF
import google.generativeai as genai
import pdfplumber
from PIL import Image

from backend.config import GEMINI_API_KEY, OCR_INTER_PAGE_DELAY, OCR_MODEL_NAME
from backend.agent.resilience import GeminiCallHandler, PDFExtractionFallback
from backend.ingestion.models import IngestedDocument, PageExtractionResult

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

# Pages with fewer than this many characters are treated as image/scanned pages
MIN_TEXT_CHARS: int = 50

# Render scale factor: 2× gives ~144 dpi which is sufficient for Gemini OCR
RENDER_SCALE: float = 2.0

# OCR prompt sent to Gemini Vision for every scanned page
OCR_SYSTEM_PROMPT: str = (
    "You are a medical document OCR assistant. "
    "Extract ALL text from this medical document image exactly as written. "
    "Preserve structure, tables, numbers, medication names, dates, and dosages precisely. "
    "Never add information not visible in the image. "
    "Return plain text only."
)

# ── Module-level rate-limiter for Gemini Vision OCR calls ────────────────────
# Tracks when the last OCR call was made so we can enforce a minimum gap.
_last_ocr_call_time: float = 0.0


class PDFExtractor:
    """
    Extracts text from a PDF file and returns an IngestedDocument.

    Usage
    ─────
        extractor = PDFExtractor()
        doc = await extractor.extract("/tmp/admission_note.pdf", original_filename="admission_note.pdf")
    """

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise EnvironmentError("GEMINI_API_KEY is not set in .env")

        genai.configure(api_key=GEMINI_API_KEY)

        # Use a dedicated (lighter) OCR model to avoid burning the main model quota.
        # Defaults to OCR_MODEL_NAME (usually gemini-1.5-flash).
        self._vision_model = genai.GenerativeModel(
            model_name=OCR_MODEL_NAME,
            generation_config=genai.GenerationConfig(temperature=0.0),
        )
        logger.info("PDFExtractor initialised with OCR model: %s", OCR_MODEL_NAME)
        # GeminiCallHandler wraps the vision model for resilient OCR calls
        self._gemini = GeminiCallHandler(model=self._vision_model)
        # PDFExtractionFallback for whole-file recovery when primary extract() fails
        self._fallback = PDFExtractionFallback()

    # ─── Public API ──────────────────────────────────────────────────────────

    async def extract(
        self,
        file_path: str,
        original_filename: str = "",
        tracer: Optional["AgentTracer"] = None,
    ) -> IngestedDocument:
        """
        Extract text from every page of the PDF at `file_path`.

        Parameters
        ──────────
        file_path         : Absolute path to the PDF on disk.
        original_filename : The user-facing filename (for metadata / logging).

        Returns
        ───────
        IngestedDocument with all pages populated and full_text assembled.
        """
        filename = original_filename or os.path.basename(file_path)
        logger.info("Starting extraction: %s", filename)

        # Count pages synchronously (cheap) in thread to avoid blocking.
        # If even page counting fails, activate the full PDFExtractionFallback chain.
        try:
            total_pages = await asyncio.to_thread(self._count_pages, file_path)
        except Exception as page_count_exc:
            logger.error(
                "PDFExtractor: page count failed for '%s' – activating fallback chain: %s",
                filename, page_count_exc,
            )
            fb_result = await self._fallback.handle_extraction_failure(
                file_path, page_count_exc
            )
            return IngestedDocument(
                source_filename=filename,
                full_text=fb_result.extracted_text,
                pages=[],
                total_pages=0,
                overall_confidence=0.3 if fb_result.success else 0.0,
                extraction_metadata={
                    "fallback_used": True,
                    "fallback_method": fb_result.method_used,
                    "error_chain": fb_result.error_chain,
                    "note": fb_result.note,
                },
            )
        logger.debug("%s has %d page(s)", filename, total_pages)

        # Extract all pages (may mix pdfplumber + Gemini Vision)
        page_results: list[PageExtractionResult] = []
        for page_num in range(total_pages):
            result = await self._extract_page(file_path, page_num)
            page_results.append(result)
            logger.debug(
                "  page %d/%d via=%s chars=%d confidence=%.2f",
                page_num + 1,
                total_pages,
                result.method,
                result.char_count,
                result.confidence,
            )
            if tracer is not None:
                from backend.agent.tracer import StepType
                failed = result.method == "extraction_failed"
                tracer.log_step(
                    iteration=0,
                    step_type=StepType.EXTRACT,
                    reasoning=f"PDF page extraction: {filename} page {page_num + 1}/{total_pages}",
                    action_chosen=f"pdf_extractor.extract_page({filename}, page={page_num + 1})",
                    inputs={"file": filename, "page": page_num + 1, "total_pages": total_pages},
                    result={"method": result.method, "chars": result.char_count, "confidence": result.confidence, "failed": failed},
                    next_decision="" if page_num + 1 < total_pages else "All pages extracted",
                    duration_ms=0,
                    severity="ERROR" if failed else "INFO",
                )

        # Assemble full text with page markers
        full_text = self._assemble_full_text(page_results)

        # Compute overall confidence as mean of per-page confidences
        successful = [p for p in page_results if p.method != "extraction_failed"]
        overall_confidence = (
            sum(p.confidence for p in successful) / len(successful)
            if successful
            else 0.0
        )

        # Tally extraction methods for metadata
        methods: dict[str, int] = {"pdfplumber": 0, "gemini_vision": 0, "extraction_failed": 0}
        for p in page_results:
            methods[p.method] = methods.get(p.method, 0) + 1

        return IngestedDocument(
            source_filename=filename,
            full_text=full_text,
            pages=page_results,
            total_pages=total_pages,
            overall_confidence=round(overall_confidence, 4),
            extraction_metadata={
                "file_path": file_path,
                "pages_via_pdfplumber": methods["pdfplumber"],
                "pages_via_gemini_vision": methods["gemini_vision"],
                "pages_failed": methods["extraction_failed"],
                "total_chars": len(full_text),
            },
        )

    # ─── Page-level extraction ────────────────────────────────────────────────

    async def _extract_page(self, file_path: str, page_index: int) -> PageExtractionResult:
        """
        Extract one page.  Tries pdfplumber first; falls back to Gemini Vision.
        `page_index` is 0-based; the result uses 1-based page_number.
        """
        page_num = page_index + 1

        # ── Attempt 1: pdfplumber (text layer) ───────────────────────────────
        try:
            text = await asyncio.to_thread(self._pdfplumber_page, file_path, page_index)
        except Exception as exc:
            logger.warning("pdfplumber failed on page %d: %s", page_num, exc)
            text = ""

        if len(text.strip()) >= MIN_TEXT_CHARS:
            return PageExtractionResult(
                page_number=page_num,
                text=text,
                method="pdfplumber",
                confidence=0.95,
                char_count=len(text),
            )

        # ── Attempt 2: Gemini Vision (scanned page) ───────────────────────────
        logger.debug("Page %d: only %d chars from pdfplumber – using Gemini Vision", page_num, len(text.strip()))
        try:
            pil_image = await asyncio.to_thread(self._render_page_to_image, file_path, page_index)
            ocr_text = await self._gemini_ocr(pil_image, page_num)

            if ocr_text.strip():
                return PageExtractionResult(
                    page_number=page_num,
                    text=ocr_text,
                    method="gemini_vision",
                    confidence=0.85,
                    char_count=len(ocr_text),
                )
            else:
                # Gemini returned empty – possibly a blank page
                return PageExtractionResult(
                    page_number=page_num,
                    text="",
                    method="gemini_vision",
                    confidence=0.5,
                    char_count=0,
                    error="Gemini Vision returned empty text – possible blank or corrupt page",
                )

        except Exception as exc:
            logger.error("Gemini Vision failed on page %d: %s", page_num, exc)
            return PageExtractionResult(
                page_number=page_num,
                text=text or "",          # keep any partial pdfplumber text
                method="extraction_failed",
                confidence=0.1 if text else 0.0,
                char_count=len(text),
                error=f"extraction_failed: {exc}",
            )

    # ─── Synchronous helpers (run in thread pool) ─────────────────────────────

    @staticmethod
    def _count_pages(file_path: str) -> int:
        with pdfplumber.open(file_path) as pdf:
            return len(pdf.pages)

    @staticmethod
    def _pdfplumber_page(file_path: str, page_index: int) -> str:
        """Extract text from a single page using pdfplumber."""
        with pdfplumber.open(file_path) as pdf:
            page = pdf.pages[page_index]
            text = page.extract_text() or ""
            return text

    @staticmethod
    def _render_page_to_image(file_path: str, page_index: int) -> Image.Image:
        """
        Render a PDF page to a PIL Image using PyMuPDF at RENDER_SCALE zoom.

        fitz.open() is not thread-safe if the same document object is shared,
        but since we open a fresh instance per call this is safe.
        """
        with fitz.open(file_path) as fitz_doc:
            page = fitz_doc[page_index]
            mat = fitz.Matrix(RENDER_SCALE, RENDER_SCALE)
            pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
            img_bytes = pix.tobytes("png")

        return Image.open(io.BytesIO(img_bytes))

    # ─── Async Gemini Vision call ─────────────────────────────────────────────

    async def _gemini_ocr(self, pil_image: Image.Image, page_num: int) -> str:
        """
        Send a PIL Image to Gemini Vision and return the OCR'd text.

        Rate-limiting: enforces a minimum gap of OCR_INTER_PAGE_DELAY seconds
        between successive calls to stay within free-tier RPM limits.

        429 retry: if Gemini returns a rate-limit error, parses the suggested
        retry_delay from the error message and waits that duration before
        making one final retry.
        """
        global _last_ocr_call_time

        # ── Rate-limit: enforce minimum inter-call gap ────────────────────────
        elapsed = time.monotonic() - _last_ocr_call_time
        if elapsed < OCR_INTER_PAGE_DELAY:
            wait = OCR_INTER_PAGE_DELAY - elapsed
            logger.debug("OCR rate-limit: sleeping %.1fs before page %d", wait, page_num)
            await asyncio.sleep(wait)

        _last_ocr_call_time = time.monotonic()

        # ── Inner OCR call ─────────────────────────────────────────────────────
        async def _do_ocr() -> str:
            response = await self._vision_model.generate_content_async(
                [OCR_SYSTEM_PROMPT, pil_image]
            )
            return response.text or ""

        from backend.agent.resilience import TimeoutHandler
        from backend.config import GEMINI_TIMEOUT_SECONDS

        timeout_handler = TimeoutHandler()

        for attempt in range(2):   # 1 normal attempt + 1 retry after 429
            result = await timeout_handler.execute_with_timeout(
                func=_do_ocr,
                timeout_seconds=GEMINI_TIMEOUT_SECONDS,
                fallback_value="",
                operation_name=f"gemini_ocr_page_{page_num}",
            )

            if result.timed_out:
                logger.warning("Gemini Vision timed out on page %d", page_num)
                return ""

            # Check for 429 rate-limit error stored as result
            err = getattr(result, "error", None)
            if err and ("429" in str(err) or "quota" in str(err).lower()):
                retry_seconds = _parse_retry_delay(str(err))
                wait = retry_seconds + 2  # small buffer
                logger.warning(
                    "OCR 429 on page %d – waiting %ds before retry (attempt %d/2)",
                    page_num, wait, attempt + 1,
                )
                await asyncio.sleep(wait)
                _last_ocr_call_time = time.monotonic()
                continue

            ocr_text: str = result.result or ""
            logger.debug("Gemini Vision page %d: %d chars", page_num, len(ocr_text))
            return ocr_text

        logger.error("OCR page %d: all retry attempts exhausted", page_num)
        return ""

    # ─── Text assembly ────────────────────────────────────────────────────────

    # ─── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _assemble_full_text(pages: list[PageExtractionResult]) -> str:
        """
        Combine per-page text into a single string using page markers.

        Format:
          --- PAGE 1 ---
          <text>
          --- PAGE 2 ---
          <text>
          ...

        Pages that failed extraction get a "extraction_failed" note so the agent
        can see that a gap exists in the document.
        """
        parts: list[str] = []
        for page in sorted(pages, key=lambda p: p.page_number):
            header = f"--- PAGE {page.page_number} ---"
            if page.method == "extraction_failed":
                body = f"[extraction_failed: {page.error or 'unknown error'}]"
            else:
                body = page.text or "[blank page]"
            parts.append(f"{header}\n{body}")

        return "\n\n".join(parts)


def _parse_retry_delay(error_text: str) -> int:
    """
    Extract the suggested retry delay (seconds) from a Gemini 429 error message.
    Falls back to 60 seconds if the message cannot be parsed.
    """
    match = re.search(r"seconds:\s*(\d+)", error_text)
    return int(match.group(1)) if match else 60
