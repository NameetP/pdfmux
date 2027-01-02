"""Section-aware chunking + token estimation for LLM pipelines.

Splits extracted Markdown text into chunks at heading boundaries,
with per-chunk page tracking and token estimates.

Used by:
    - load_llm_context() and chunk() public API
    - pdfmux convert --format llm / --chunk, pdfmux watch --chunk

Page numbers
------------
``Chunk.page_start`` / ``Chunk.page_end`` are 1-indexed and inclusive.

The pipeline joins pages with a blank line, not with ``PAGE_SEPARATOR``, so a
joined string carries no page boundaries. Callers that have the real per-page
text pass it as ``pages=[(page_number, text), ...]`` and the page range of every
chunk is computed from those. A bare string is still accepted: it is split on
``PAGE_SEPARATOR`` when present and is otherwise a single page.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pdfmux.types import Chunk

# Page separator used throughout pdfmux
PAGE_SEPARATOR = "\n\n---\n\n"

# What the pipeline puts between two pages when it builds the document text.
PAGE_JOIN = "\n\n"

# Heading pattern: ATX-style headings at start of line
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Paragraph and sentence boundaries used when a section is over the token limit.
_PARAGRAPH_BREAK_RE = re.compile(r"\n\n+")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")

# (1-indexed page number, text of that page)
PageText = tuple[int, str]


@dataclass(frozen=True)
class _Span:
    """A titled character range [start, end) of the document text."""

    title: str
    start: int
    end: int


@dataclass(frozen=True)
class _PageMap:
    """Document text plus where each page sits in it.

    ``starts[i]`` is the offset at which page ``numbers[i]`` begins. Offsets
    that fall in the gap between two pages belong to the earlier page.
    """

    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    numbers: tuple[int, ...]

    def page_at(self, offset: int) -> int:
        """1-indexed page number holding the character at ``offset``."""
        if not self.starts:
            return 1
        i = bisect_right(self.starts, offset) - 1
        return self.numbers[max(i, 0)]

    def page_range(self, start: int, end: int) -> tuple[int, int]:
        """(page_start, page_end) of the non-blank text in ``[start, end)``."""
        piece = self.text[start:end]
        lead = len(piece) - len(piece.lstrip())
        body = len(piece.strip())
        if body == 0:
            page = self.page_at(start)
            return page, page
        first = start + lead
        last = first + body - 1
        return self.page_at(first), self.page_at(last)


@dataclass(frozen=True)
class _Piece:
    """Chunk text together with the document range it was taken from."""

    title: str
    text: str
    start: int
    end: int


def estimate_tokens(text: str) -> int:
    """Estimate token count using chars/4 approximation.

    Standard GPT-family approximation. No external tokenizer needed.
    """
    return max(1, len(text.strip()) // 4)


def pages_from_json(json_text: str) -> list[PageText]:
    """Read the per-page text out of pdfmux JSON output (``output_format="json"``).

    Returns ``(page_number, text)`` tuples with 1-indexed page numbers, ready to
    pass as ``pages=`` to :func:`chunk_by_sections` or :func:`chunk_for_rag`.
    """
    data = json.loads(json_text)
    return [
        (int(entry.get("page", i + 1)), str(entry.get("text") or ""))
        for i, entry in enumerate(data.get("pages") or [])
    ]


# Output format to run process() with when the result will be RAG-chunked: it is
# the one that carries true per-page text.
RAG_SOURCE_FORMAT = "json"


def chunk_result_for_rag(
    result: Any,
    *,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> list[Chunk]:
    """RAG-chunk a ``process(..., output_format=RAG_SOURCE_FORMAT)`` result.

    Chunks are built from the per-page text of the result, so ``page_start``
    and ``page_end`` are the real (1-indexed) pages of each chunk.
    """
    from pdfmux.formatters.markdown import format_markdown

    # Same Markdown normalisation a `-f markdown` conversion applies.
    pages = [(number, format_markdown(text)) for number, text in pages_from_json(result.text)]
    return chunk_for_rag(
        confidence=result.confidence,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        extractor=result.extractor_used,
        ocr_applied=bool(result.ocr_pages),
        pages=pages,
    )


def chunk_by_sections(
    text: str = "",
    confidence: float = 1.0,
    *,
    extractor: str = "",
    ocr_applied: bool = False,
    pages: Sequence[PageText] | None = None,
) -> list[Chunk]:
    """Split text into section-aware chunks at heading boundaries.

    Strategy:
    1. Build a page offset map (from ``pages`` when given, else from page
       separators in ``text``)
    2. Find all ATX headings to identify section boundaries
    3. Map each section to page_start/page_end via character offsets
    4. No headings → fall back to one chunk per page

    Args:
        text: Post-processed Markdown text. Used only when ``pages`` is not
            given; split on ``PAGE_SEPARATOR`` if present, else one page.
        confidence: Document-level confidence score to inherit.
        extractor: Name of the extractor that produced the text.
        ocr_applied: Whether OCR was used on any page.
        pages: Real per-page text as ``(page_number, text)`` tuples, 1-indexed.
            When given it is the source of both chunk text and page ranges.

    Returns:
        List of Chunk objects in document order. ``page_start`` and
        ``page_end`` are 1-indexed and inclusive.
    """
    page_map = _build_page_map(text, pages)
    if page_map is None:
        return []

    pieces = [
        _Piece(span.title, page_map.text[span.start : span.end].strip(), span.start, span.end)
        for span in _section_spans(page_map)
    ]
    return _to_chunks(pieces, page_map, confidence, extractor, ocr_applied)


def chunk_for_rag(
    text: str = "",
    confidence: float = 1.0,
    *,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    extractor: str = "",
    ocr_applied: bool = False,
    pages: Sequence[PageText] | None = None,
) -> list[Chunk]:
    """RAG-optimized chunking with token bounds and overlap.

    Strategy:
    1. Split at heading boundaries (layout-aware)
    2. If a chunk exceeds max_tokens, sub-split at paragraph boundaries
    3. Apply overlap: repeat last N tokens at start of next chunk
    4. Attach metadata: page range, confidence, extractor

    Args:
        text: Post-processed Markdown text. Used only when ``pages`` is not
            given; split on ``PAGE_SEPARATOR`` if present, else one page.
        confidence: Document-level confidence score.
        max_tokens: Maximum tokens per chunk.
        overlap_tokens: Tokens to repeat between adjacent chunks.
        extractor: Extractor name for metadata.
        ocr_applied: Whether OCR was used.
        pages: Real per-page text as ``(page_number, text)`` tuples, 1-indexed.
            When given it is the source of both chunk text and page ranges.

    Returns:
        List of Chunk objects, token-bounded with overlap. ``page_start`` and
        ``page_end`` are 1-indexed, inclusive, and describe the chunk's own
        content: a sub-split section reports the pages each part came from,
        and the overlap prefix repeated from the previous chunk is not counted.
    """
    page_map = _build_page_map(text, pages)
    if page_map is None:
        return []

    # Step 1: section spans. Step 2: split the oversized ones.
    pieces: list[_Piece] = []
    for span in _section_spans(page_map):
        section_text = page_map.text[span.start : span.end].strip()
        if estimate_tokens(section_text) <= max_tokens:
            pieces.append(_Piece(span.title, section_text, span.start, span.end))
        else:
            pieces.extend(_split_span(page_map.text, span, max_tokens))

    # Step 3: Apply overlap
    if overlap_tokens > 0 and len(pieces) > 1:
        pieces = _apply_overlap(pieces, overlap_tokens)

    # Step 4: Build result
    return _to_chunks(pieces, page_map, confidence, extractor, ocr_applied)


# ---------------------------------------------------------------------------
# Page map
# ---------------------------------------------------------------------------


def _build_page_map(text: str, pages: Sequence[PageText] | None) -> _PageMap | None:
    """Page map for the input, or None when there is no text to chunk."""
    if pages is not None:
        return _page_map_from_pages(pages)
    if not text or not text.strip():
        return None
    return _page_map_from_text(text)


def _page_map_from_pages(pages: Sequence[PageText]) -> _PageMap | None:
    """Join real per-page text and record where each page starts.

    Blank pages contribute no text and keep their number, so a chunk on the
    page after a blank one still reports the right page.
    """
    parts: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    numbers: list[int] = []
    pos = 0
    for number, page_text in pages:
        if not page_text or not page_text.strip():
            continue
        if parts:
            pos += len(PAGE_JOIN)
        parts.append(page_text)
        starts.append(pos)
        pos += len(page_text)
        ends.append(pos)
        numbers.append(int(number))
    if not parts:
        return None
    return _PageMap(PAGE_JOIN.join(parts), tuple(starts), tuple(ends), tuple(numbers))


def _page_map_from_text(text: str) -> _PageMap:
    """Page map for a joined string: pages are the ``PAGE_SEPARATOR`` segments."""
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for page_text in text.split(PAGE_SEPARATOR):
        starts.append(pos)
        pos += len(page_text)
        ends.append(pos)
        pos += len(PAGE_SEPARATOR)
    numbers = tuple(range(1, len(starts) + 1))
    return _PageMap(text, tuple(starts), tuple(ends), numbers)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _section_spans(page_map: _PageMap) -> list[_Span]:
    """Heading-based sections, or one span per non-blank page when there are no headings."""
    text = page_map.text
    matches = list(_HEADING_RE.finditer(text))

    if not matches:
        return [
            _Span(f"Page {number}", start, end)
            for start, end, number in zip(page_map.starts, page_map.ends, page_map.numbers)
            if text[start:end].strip()
        ]

    spans = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if text[start:end].strip():
            spans.append(_Span(match.group(2).strip(), start, end))
    return spans


def _to_chunks(
    pieces: list[_Piece],
    page_map: _PageMap,
    confidence: float,
    extractor: str,
    ocr_applied: bool,
) -> list[Chunk]:
    chunks = []
    for piece in pieces:
        page_start, page_end = page_map.page_range(piece.start, piece.end)
        chunks.append(
            Chunk(
                title=piece.title,
                text=piece.text,
                page_start=page_start,
                page_end=page_end,
                tokens=estimate_tokens(piece.text),
                confidence=confidence,
                extractor=extractor,
                ocr_applied=ocr_applied,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Token bounds and overlap
# ---------------------------------------------------------------------------


def _split_keeping_offsets(pattern: re.Pattern[str], text: str, base: int) -> list[tuple[str, int]]:
    """``pattern.split(text)`` that also reports where each part starts."""
    parts: list[tuple[str, int]] = []
    pos = 0
    for match in pattern.finditer(text):
        parts.append((text[pos : match.start()], base + pos))
        pos = match.end()
    parts.append((text[pos:], base + pos))
    return parts


def _split_span(text: str, span: _Span, max_tokens: int) -> list[_Piece]:
    """Split an oversized section at paragraph or sentence boundaries.

    Every part keeps the document offsets it was taken from, so its page
    range is its own and not the range of the whole section.
    """
    raw = text[span.start : span.end]
    base = span.start + (len(raw) - len(raw.lstrip()))
    section_text = raw.strip()

    # Paragraphs; any paragraph still over the limit is split at sentence ends.
    parts: list[tuple[str, int]] = []
    for para, para_start in _split_keeping_offsets(_PARAGRAPH_BREAK_RE, section_text, base):
        if estimate_tokens(para) > max_tokens:
            parts.extend(_split_keeping_offsets(_SENTENCE_BREAK_RE, para, para_start))
        else:
            parts.append((para, para_start))

    pieces: list[_Piece] = []
    current_text = ""
    current_tokens = 0
    current_start = base
    current_end = base

    def emit() -> None:
        pieces.append(_Piece(span.title, current_text.strip(), current_start, current_end))

    for part, part_start in parts:
        part_tokens = estimate_tokens(part)

        if current_tokens + part_tokens > max_tokens and current_text:
            emit()
            current_text = part + "\n\n"
            current_tokens = part_tokens
            current_start = part_start
        else:
            if not current_text:
                current_start = part_start
            current_text += part + "\n\n"
            current_tokens += part_tokens
        current_end = part_start + len(part)

    if current_text.strip():
        emit()

    return pieces if pieces else [_Piece(span.title, section_text, span.start, span.end)]


def _apply_overlap(pieces: list[_Piece], overlap_tokens: int) -> list[_Piece]:
    """Add overlap text from the previous chunk to the start of the next one.

    The offsets stay those of the chunk's own content, so the overlap prefix
    does not widen its page range.
    """
    result = [pieces[0]]

    for i in range(1, len(pieces)):
        prev_words = pieces[i - 1].text.split()

        # Take last N words as overlap (tokens ≈ words for English)
        overlap_words = prev_words[-overlap_tokens:] if len(prev_words) > overlap_tokens else []
        overlap_text = " ".join(overlap_words)

        piece = pieces[i]
        if overlap_text:
            piece = _Piece(
                piece.title, f"...{overlap_text}\n\n{piece.text}", piece.start, piece.end
            )
        result.append(piece)

    return result
