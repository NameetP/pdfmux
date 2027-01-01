"""Decide whether an OCR reading may replace a page's own text layer.

A page with little text and a picture is re-read with OCR, and the longer text
used to win. Length says nothing about whether the OCR engine could read the
page: RapidOCR's default models read Chinese and Latin, so a Korean page came
back as a few wrong characters plus whatever was printed in the picture, and
that replaced the correct Korean text layer.

The rule here: OCR may replace a readable text layer only if it reproduces the
writing systems that layer is written in. For each script with enough letters
in the text layer, at least half of those letters must appear in the OCR text
(compared as a bag of letters, case and accents ignored). The comparison is
loose on purpose. Two readings of the same page in the same script share most
of their letters even when OCR makes mistakes; a reading in the wrong script
shares none.

A text layer that is itself unreadable (replacement characters, private-use
glyphs, ``(cid:N)`` tokens, mojibake) is not protected: OCR is the better
source for those pages.

``PDFMUX_OCR_MIN_TEXT_RECALL`` overrides the default of 0.5; 0 turns the check off.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache

logger = logging.getLogger(__name__)

DEFAULT_MIN_TEXT_RECALL = 0.5
_RECALL_ENV = "PDFMUX_OCR_MIN_TEXT_RECALL"

# A script needs this many letters in the text layer before it is checked.
MIN_SCRIPT_LETTERS = 6

# Share of a text layer's characters that may be undecodable before the layer
# stops being treated as readable.
_MAX_UNREADABLE_SHARE = 0.05

_MOJIBAKE_RE = re.compile(r"â€|Ã©|Ã¨|ï¿½")
_CID_RE = re.compile(r"\(cid:\d+\)")

_SCRIPT_LABELS = {"CJK": "Chinese or Japanese (CJK)"}


def min_text_recall() -> float:
    """Letters of a script OCR must reproduce to replace a text layer (0 = check off)."""
    raw = os.environ.get(_RECALL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MIN_TEXT_RECALL
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r", _RECALL_ENV, raw)
        return DEFAULT_MIN_TEXT_RECALL
    if 0.0 <= value <= 1.0:
        return value
    logger.warning("Ignoring %s=%r (must be between 0 and 1)", _RECALL_ENV, raw)
    return DEFAULT_MIN_TEXT_RECALL


@lru_cache(maxsize=8192)
def _script_of(ch: str) -> str:
    """Writing system of a letter, from its Unicode name (``HANGUL``, ``LATIN``, ...)."""
    try:
        return unicodedata.name(ch).split(" ", 1)[0]
    except ValueError:
        return ""


def _letters_by_script(text: str) -> dict[str, Counter[str]]:
    """Letters of ``text`` grouped by script, with case and accents folded away."""
    # Drop accents, then recompose so Hangul syllables stay whole letters.
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    folded = unicodedata.normalize("NFC", stripped).casefold()
    out: dict[str, Counter[str]] = {}
    for ch in folded:
        if not ch.isalpha():
            continue
        script = _script_of(ch)
        if script:
            out.setdefault(script, Counter())[ch] += 1
    return out


def text_layer_is_readable(text: str) -> bool:
    """False when the text layer is mostly undecodable glyphs rather than text."""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False
    bad = sum(1 for ch in non_space if ch == "�" or unicodedata.category(ch) in ("Co", "Cc", "Cn"))
    bad += 2 * len(_MOJIBAKE_RE.findall(text))
    bad += sum(len(m) for m in _CID_RE.findall(text))
    return bad / len(non_space) <= _MAX_UNREADABLE_SHARE


def unread_scripts(text_layer: str, ocr_text: str) -> tuple[str, ...]:
    """Scripts the text layer is written in that the OCR text fails to reproduce.

    Empty when OCR may replace the text layer: the layer is unreadable, has too
    few letters to judge, or OCR reproduced every script in it.
    """
    threshold = min_text_recall()
    if threshold <= 0 or not text_layer_is_readable(text_layer):
        return ()
    layer = _letters_by_script(text_layer)
    ocr = _letters_by_script(ocr_text)
    missing: list[str] = []
    for script, letters in layer.items():
        total = sum(letters.values())
        if total < MIN_SCRIPT_LETTERS:
            continue
        seen = ocr.get(script, Counter())
        matched = sum(min(count, seen[ch]) for ch, count in letters.items())
        if matched / total < threshold:
            missing.append(script)
    return tuple(sorted(missing))


def ocr_may_replace(text_layer: str, ocr_text: str) -> bool:
    """True when an OCR reading reproduces the text layer well enough to replace it."""
    return not unread_scripts(text_layer, ocr_text)


def _label(script: str) -> str:
    return _SCRIPT_LABELS.get(script, script.capitalize())


def kept_text_layer_note(page_num: int, scripts: tuple[str, ...] | list[str]) -> str:
    """Warning for a page whose text layer was kept because OCR could not read it."""
    names = " and ".join(_label(s) for s in scripts) or "existing"
    return (
        f"Page {page_num + 1}: OCR could not read this page's {names} text, so the page's "
        "own text layer was kept. Text inside pictures on this page may be missing."
    )
