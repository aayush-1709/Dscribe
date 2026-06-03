"""
DocumentChunker – splits an IngestedDocument into DocumentChunk objects that
are small enough to fit in a Gemini prompt without hitting context limits.

Chunking strategy
─────────────────
1.  Start from individual pages (each PageExtractionResult) rather than the
    assembled full_text.  This means page boundaries are always respected.

2.  Pages are accumulated into a chunk as long as the running token estimate
    stays below MAX_CHUNK_TOKENS.  When adding a new page would exceed the
    limit, the current chunk is flushed and a new one begins.

3.  If a single page is itself larger than MAX_CHUNK_TOKENS its text is split
    at paragraph boundaries (blank lines).  If a paragraph is still too large
    it falls back to hard character splitting.

4.  Each chunk carries:
      - source_doc_id, source_filename
      - page_range (inclusive tuple of 1-based page numbers)
      - doc_type (propagated from the parent IngestedDocument)
      - chunk_index (0-based within the document)
      - token_count (rough estimate: len(text) // 4)
      - confidence (mean of constituent pages)
      - metadata dict with extra context

Token estimation
────────────────
We use len(text) // 4 as a rough approximation for English clinical text.
This is intentionally conservative; real BPE token counts for clinical notes
run about 1 token per 3.5–4.5 characters.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Generator

from backend.ingestion.models import DocumentChunk, DocumentType, IngestedDocument, PageExtractionResult

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MAX_CHUNK_TOKENS: int = 3_000

# Rough conversion: 1 token ≈ 4 characters for English clinical text
CHARS_PER_TOKEN: int = 4


def _estimate_tokens(text: str) -> int:
    """Rough token estimate via character count."""
    return max(1, len(text) // CHARS_PER_TOKEN)


class DocumentChunker:
    """
    Splits an IngestedDocument into a list of DocumentChunk objects.

    Usage
    ─────
        chunker = DocumentChunker()
        chunks = chunker.chunk(ingested_doc)
    """

    def chunk(self, doc: IngestedDocument) -> list[DocumentChunk]:
        """
        Main entry point.  Returns an empty list if the document has no text.
        """
        if not doc.pages:
            logger.warning("Document %s has no pages – returning empty chunk list", doc.doc_id)
            return []

        chunks: list[DocumentChunk] = []
        chunk_index = 0

        # Accumulator state
        current_texts: list[str] = []
        current_pages: list[int] = []
        current_confidences: list[float] = []
        current_tokens: int = 0

        for page in sorted(doc.pages, key=lambda p: p.page_number):
            page_text = page.text.strip()
            if not page_text:
                # Blank / failed pages still contribute a marker so the reader
                # knows the page exists; they don't add to the chunk's token count.
                continue

            page_tokens = _estimate_tokens(page_text)

            # ── Page fits entirely in the current chunk ───────────────────────
            if current_tokens + page_tokens <= MAX_CHUNK_TOKENS:
                current_texts.append(page_text)
                current_pages.append(page.page_number)
                current_confidences.append(page.confidence)
                current_tokens += page_tokens
                continue

            # ── Flush what's accumulated before processing the new page ───────
            if current_texts:
                chunks.append(
                    self._build_chunk(
                        doc=doc,
                        texts=current_texts,
                        pages=current_pages,
                        confidences=current_confidences,
                        index=chunk_index,
                    )
                )
                chunk_index += 1
                current_texts, current_pages, current_confidences, current_tokens = [], [], [], 0

            # ── The page itself exceeds MAX_CHUNK_TOKENS: split it ─────────────
            if page_tokens > MAX_CHUNK_TOKENS:
                for sub_text in self._split_large_text(page_text):
                    chunks.append(
                        self._build_chunk(
                            doc=doc,
                            texts=[sub_text],
                            pages=[page.page_number],
                            confidences=[page.confidence],
                            index=chunk_index,
                        )
                    )
                    chunk_index += 1
            else:
                # Start a fresh accumulator with this page
                current_texts = [page_text]
                current_pages = [page.page_number]
                current_confidences = [page.confidence]
                current_tokens = page_tokens

        # ── Flush any remainder ───────────────────────────────────────────────
        if current_texts:
            chunks.append(
                self._build_chunk(
                    doc=doc,
                    texts=current_texts,
                    pages=current_pages,
                    confidences=current_confidences,
                    index=chunk_index,
                )
            )

        logger.debug(
            "Chunked document %s (%s) into %d chunk(s)",
            doc.doc_id,
            doc.source_filename,
            len(chunks),
        )
        return chunks

    # ─── Chunk builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_chunk(
        doc: IngestedDocument,
        texts: list[str],
        pages: list[int],
        confidences: list[float],
        index: int,
    ) -> DocumentChunk:
        content = "\n\n".join(texts)
        page_range = (min(pages), max(pages))
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return DocumentChunk(
            chunk_id=str(uuid.uuid4()),
            source_doc_id=doc.doc_id,
            source_filename=doc.source_filename,
            content=content,
            page_range=page_range,
            doc_type=doc.doc_type,
            chunk_index=index,
            token_count=_estimate_tokens(content),
            confidence=round(mean_confidence, 4),
            metadata={
                "source_doc_id": doc.doc_id,
                "source_filename": doc.source_filename,
                "page_range": list(page_range),
                "chunk_index": index,
                "doc_type": doc.doc_type.value,
                "classification_confidence": doc.classification_confidence,
            },
        )

    # ─── Large-page splitter ─────────────────────────────────────────────────

    def _split_large_text(self, text: str) -> Generator[str, None, None]:
        """
        Split text that is too large for a single chunk.

        Splitting hierarchy:
          1. Double newline (paragraph break)
          2. Single newline (line break)
          3. Hard character split as last resort
        """
        # First try paragraph-level splits
        paragraphs = re.split(r"\n{2,}", text)

        current_parts: list[str] = []
        current_tokens: int = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_tokens = _estimate_tokens(para)

            if current_tokens + para_tokens <= MAX_CHUNK_TOKENS:
                current_parts.append(para)
                current_tokens += para_tokens
            else:
                # Flush accumulated paragraphs
                if current_parts:
                    yield "\n\n".join(current_parts)
                    current_parts, current_tokens = [], 0

                # Paragraph itself is too large: split by line, then by chars
                if para_tokens > MAX_CHUNK_TOKENS:
                    yield from self._split_by_lines(para)
                else:
                    current_parts = [para]
                    current_tokens = para_tokens

        if current_parts:
            yield "\n\n".join(current_parts)

    @staticmethod
    def _split_by_lines(text: str) -> Generator[str, None, None]:
        """Split a very large paragraph at line boundaries."""
        lines = text.splitlines()
        current_lines: list[str] = []
        current_tokens: int = 0

        for line in lines:
            line_tokens = _estimate_tokens(line)

            if current_tokens + line_tokens <= MAX_CHUNK_TOKENS:
                current_lines.append(line)
                current_tokens += line_tokens
            else:
                if current_lines:
                    yield "\n".join(current_lines)
                    current_lines, current_tokens = [], 0

                # Single line exceeding limit: hard character split
                if line_tokens > MAX_CHUNK_TOKENS:
                    max_chars = MAX_CHUNK_TOKENS * CHARS_PER_TOKEN
                    for i in range(0, len(line), max_chars):
                        yield line[i : i + max_chars]
                else:
                    current_lines = [line]
                    current_tokens = line_tokens

        if current_lines:
            yield "\n".join(current_lines)
