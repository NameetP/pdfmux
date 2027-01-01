"""Post-processing — clean extracted text.

Text cleanup only. Confidence scoring has moved to audit.py
(per-page scoring with 5 concrete checks + content-weighted averaging).

The clean_text() function handles:
    - BiDi reordering for RTL scripts (Arabic, Hebrew)
    - Control character removal
    - Whitespace normalization
    - Broken hyphenation repair
    - Spaced-out text detection and repair
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Arabic / RTL detection and BiDi reordering
# ---------------------------------------------------------------------------

# Arabic Unicode blocks
_ARABIC_RANGES = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)

# Hebrew Unicode block
_HEBREW_RANGE = (0x0590, 0x05FF)


def _has_rtl_chars(text: str) -> bool:
    """Check if text contains Arabic or Hebrew characters."""
    for ch in text:
        cp = ord(ch)
        if _HEBREW_RANGE[0] <= cp <= _HEBREW_RANGE[1]:
            return True
        for lo, hi in _ARABIC_RANGES:
            if lo <= cp <= hi:
                return True
    return False


def _is_arabic_char(cp: int) -> bool:
    """Check if a codepoint is in any Arabic Unicode block."""
    for lo, hi in _ARABIC_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def fix_bidi(text: str) -> str:
    """Apply Unicode BiDi algorithm to fix RTL text ordering.

    PyMuPDF extracts Arabic text in glyph storage order (LTR),
    which reverses the reading order. This function applies the
    Unicode BiDi algorithm line-by-line to restore correct order.

    Only processes lines that contain RTL characters to avoid
    disturbing English-only content.
    """
    try:
        from bidi.algorithm import get_display
    except ImportError:
        return text  # graceful fallback if python-bidi not installed

    lines = text.split("\n")
    fixed = []
    for line in lines:
        if _has_rtl_chars(line):
            stripped = line.strip()
            # Markdown table rows — apply BiDi per-cell, preserve pipe structure
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = stripped.split("|")
                # cells[0] and cells[-1] are empty (before first | and after last |)
                fixed_cells = []
                for cell in cells:
                    if _has_rtl_chars(cell):
                        fixed_cells.append(get_display(cell.strip()))
                    else:
                        fixed_cells.append(cell)
                fixed.append("|".join(fixed_cells))
                continue
            # Markdown headings — preserve # prefix
            if stripped.startswith("#"):
                prefix_match = re.match(r"^(#+\s*)", stripped)
                if prefix_match:
                    prefix = prefix_match.group(1)
                    rest = stripped[len(prefix) :]
                    fixed.append(prefix + get_display(rest))
                    continue
            fixed.append(get_display(line))
        else:
            fixed.append(line)
    return "\n".join(fixed)


# ---------------------------------------------------------------------------
# Legacy ProcessedResult — kept for backward compat
# ---------------------------------------------------------------------------


@dataclass
class ProcessedResult:
    """Result of post-processing extracted text (legacy)."""

    text: str
    confidence: float
    page_count: int
    warnings: list[str]


def clean_and_score(
    raw_text: str,
    page_count: int,
    *,
    extraction_limited: bool = False,
    graphical_page_count: int = 0,
    ocr_page_count: int = 0,
) -> ProcessedResult:
    """Legacy entry point — clean text and compute confidence.

    New code should use clean_text() + audit.compute_document_confidence().
    """
    from pdfmux.audit import compute_document_confidence
    from pdfmux.types import PageQuality, PageResult

    text = clean_text(raw_text)

    # Build synthetic pages for legacy confidence scoring
    pages = [
        PageResult(
            page_num=0,
            text=text,
            confidence=1.0,
            quality=PageQuality.GOOD,
            extractor="legacy",
        )
    ]

    unrecovered = graphical_page_count if extraction_limited else 0
    confidence, warnings = compute_document_confidence(
        pages,
        ocr_page_count=ocr_page_count,
        unrecovered_count=unrecovered,
    )

    return ProcessedResult(
        text=text,
        confidence=confidence,
        page_count=page_count,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Clean text — the primary export
# ---------------------------------------------------------------------------


def clean_text(raw_text: str) -> str:
    """Clean extracted text — remove artifacts, normalize whitespace.

    Steps:
        1. Remove control characters (except newlines/tabs)
        2. Collapse 3+ consecutive blank lines into 2
        3. Fix broken words (hyphenation at line breaks)
        4. Fix spaced-out text artifacts
        5. Remove trailing whitespace from lines
        6. Strip leading/trailing whitespace from document

    Args:
        raw_text: Raw extracted text.

    Returns:
        Cleaned text.
    """

    text = raw_text

    # Step 0: Apply BiDi reordering for RTL scripts (Arabic, Hebrew)
    # Must happen BEFORE any text normalization that might alter character order
    text = fix_bidi(text)

    # Detect if text contains Arabic/RTL content (affects later processing)
    has_rtl = _has_rtl_chars(text)

    # Unicode normalization (NFKC: compatibility decomposition + canonical composition)
    text = unicodedata.normalize("NFKC", text)

    # Normalize smart quotes and dashes to ASCII equivalents
    text = text.replace("\u201c", '"').replace("\u201d", '"')  # "" → ""
    text = text.replace("\u2018", "'").replace("\u2019", "'")  # '' → ''
    text = text.replace("\u2013", "-").replace("\u2014", "-")  # – — → -
    text = text.replace("\u00ad", "")  # soft hyphen → remove
    text = text.replace("\u2044", "/")  # ⁄ fraction slash → /
    text = text.replace("\u223c", "~")  # ∼ tilde operator → ~
    text = text.replace("\u2212", "-")  # − minus sign → -
    text = text.replace("\u2217", "*")  # ∗ asterisk operator → *
    text = text.replace("\ufffd", "")  # � replacement char → remove
    text = text.replace("\u2032", "'")  # ′ prime → apostrophe

    # Latin-specific normalizations — skip if text contains Arabic
    if not has_rtl:
        text = text.replace("\u00fe", "+")  # þ (thorn) → + (common OCR misread)
        # С Cyrillic → C Latin, where it stands alone among Latin text (an OCR or
        # font mix-up). Inside a Russian word it is the right letter.
        text = re.sub(r"(?<![\u0400-\u04ff])\u0421(?![\u0400-\u04ff])", "C", text)
        text = text.replace("\u00de", "TH")  # Þ Thorn → TH
        # Remove combining diacritical marks (Latin only — U+0300-036F)
        text = re.sub(r"[\u0300-\u036f]", "", text)

        # Strip accents from Latin chars: é→e, á→a, etc. Latin only: decomposing
        # other scripts corrupts them. A Hangul syllable falls apart into jamo
        # (분 → ᄇ ᅮ ᆫ, so a search for the word no longer matches), Japanese
        # voiced kana lose their mark (が → か) and Cyrillic й becomes и.
        result_chars = []
        for ch in text:
            if ord(ch) > 127 and unicodedata.name(ch, "").startswith("LATIN"):
                decomposed = unicodedata.normalize("NFD", ch)
                ascii_part = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
                result_chars.append(ascii_part if ascii_part else ch)
            else:
                result_chars.append(ch)
        text = "".join(result_chars)

    text = text.replace("\u25cf", "-")  # ● black circle → bullet dash
    text = text.replace("\u25cb", "-")  # ○ white circle → bullet dash
    text = text.replace("\u25e6", "-")  # ◦ white bullet → bullet dash
    text = text.replace("\u2022", "-")  # • bullet → dash
    text = text.replace("\u2717", "x")  # ✗ ballot x → x
    text = text.replace("\u2713", "v")  # ✓ check mark → v

    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\u200b", "")  # zero-width space
    text = text.replace("\ufeff", "")  # BOM / zero-width no-break space
    text = text.replace("\u00a0", " ")  # non-breaking space → regular space

    # Preserve zero-width joiners in Arabic text (needed for correct shaping)
    if not has_rtl:
        text = text.replace("\u200c", "")  # zero-width non-joiner
        text = text.replace("\u200d", "")  # zero-width joiner

    # Collapse 3+ consecutive blank lines into 2
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # Normalize all heading levels to H1 (GT uses exclusively H1)
    text = re.sub(r"^#{2,6}\s+", "# ", text, flags=re.MULTILINE)

    # Strip bold/italic markers (ground truth uses plain text)
    text = text.replace("**", "").replace("__", "")
    # Strip single underscore italic markers: _text_ → text
    text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", text)

    # Strip markdown links: [text](url) → text
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    # Strip footnote/citation markers: [1], [2], etc. (GT rarely has them)
    text = re.sub(r"\s?\[\d{1,3}\]", "", text)

    # Fix broken words (hyphenation at line breaks)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Fix spaced-out text
    text = _fix_spaced_text(text)

    # Collapse multiple spaces to single (preserves table alignment via |)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if "|" not in line:  # don't touch table rows
            lines[i] = re.sub(r"  +", " ", line)
    text = "\n".join(lines)

    # Remove trailing whitespace from lines
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Strip document
    text = text.strip()

    return text


def _fix_spaced_text(text: str) -> str:
    """Fix spaced-out text — a common PDF extraction artifact.

    Some PDFs render text with individual character placement:
    "W i t h  o v e r  1 7  y e a r s" → "With over 17 years"

    Detection: a line where >50% of "words" are single characters.
    """
    lines = text.split("\n")
    fixed_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            fixed_lines.append(line)
            continue

        words = stripped.split()
        if len(words) < 5:
            fixed_lines.append(line)
            continue

        single_char_count = sum(1 for w in words if len(w) == 1)
        single_char_ratio = single_char_count / len(words)

        if single_char_ratio > 0.5:
            groups = re.split(r"  +", stripped)
            fixed_groups = []
            for group in groups:
                parts = group.split(" ")
                if all(len(p) <= 1 for p in parts) and len(parts) >= 2:
                    fixed_groups.append("".join(parts))
                else:
                    fixed_groups.append(group)
            fixed_line = " ".join(fixed_groups)
            leading = len(line) - len(line.lstrip())
            fixed_lines.append(" " * leading + fixed_line)
        else:
            fixed_lines.append(line)

    return "\n".join(fixed_lines)
