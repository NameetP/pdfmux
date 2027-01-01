"""Pages that have both a text layer and pictures.

Regressions for issue #10 (a Korean PDF came back as Chinese characters in
standard quality while fast quality read it correctly). Four rules:

1. Text printed over a picture is read by the audit, as fast mode reads it.
2. Pictures are read with OCR and appended; the text layer is not re-read.
3. A full-page OCR reading replaces a text layer only if it reproduces the
   scripts that layer is written in.
4. A page OCR read and could not improve is not reported as unrecovered.

RapidOCR is not installed in CI, so the engine is replaced by a stand-in that
returns fixed lines in the shape RapidOCR 3.x returns them (``txts``,
``scores``, ``boxes``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz
import pytest

from pdfmux.audit import audit_document
from pdfmux.pipeline import process
from pdfmux.streaming import process_streaming
from pdfmux.types import PageQuality, PageResult

KOREAN = ["분기별 매출 보고서 — 서울 본사", "담당: 김민수 부장 (재무팀)"]
ENGLISH = ["Quarterly revenue report, Seoul office", "Owner: Minsu Kim, finance team"]
CAPTION = ["Figure 1. Revenue by region, 2026", "Seoul 1,250 Busan 840 Incheon 410"]
# RapidOCR's default models read Hangul as a few unrelated characters.
HANGUL_MISREAD = "：早（）"
# Output formatting rewrites the full-width punctuation, so look for the character.
MISREAD_MARK = "早"

PICTURE_BELOW = fitz.Rect(72, 320, 492, 520)  # clear of the text: OCR'd as a region
PICTURE_UNDER_TEXT = fitz.Rect(60, 60, 400, 180)  # text printed over it


@dataclass
class _Output:
    """Same attributes as ``rapidocr.RapidOCROutput``. Deliberately not subscriptable."""

    txts: tuple[str, ...] = ()
    scores: tuple[float, ...] = ()
    boxes: list | None = None


@dataclass
class FakeEngine:
    """Stand-in OCR engine: one fixed reading for a whole page, one for a picture."""

    full_page: list[str] = field(default_factory=list)
    picture: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    # Where a picture's lines sit inside the rendered clip, in pixels from its top-left.
    picture_top_px: int = 300

    def __call__(self, img_bytes: bytes) -> _Output:
        pix = fitz.Pixmap(img_bytes)
        whole_page = pix.width > 1500  # A4 at 200 DPI is 1654 px wide
        self.calls.append("page" if whole_page else "picture")
        lines = self.full_page if whole_page else self.picture
        top = 200 if whole_page else self.picture_top_px
        boxes = [
            [
                [40, top + 60 * i],
                [900, top + 60 * i],
                [900, top + 40 + 60 * i],
                [40, top + 40 + 60 * i],
            ]
            for i in range(len(lines))
        ]
        return _Output(tuple(lines), tuple(0.99 for _ in lines), boxes)


@pytest.fixture
def install_ocr(monkeypatch: pytest.MonkeyPatch):
    """Make RapidOCR look installed and answer with a FakeEngine."""
    from pdfmux.extractors import rapid_ocr

    def _install(engine: FakeEngine) -> FakeEngine:
        monkeypatch.setattr(rapid_ocr, "_check_rapidocr", lambda: True)
        monkeypatch.setattr(
            rapid_ocr.RapidOCRExtractor,
            "_init_engine",
            lambda self: setattr(self, "_engine", engine),
        )
        monkeypatch.setattr(rapid_ocr, "_shared", None)
        return engine

    return _install


@pytest.fixture
def no_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """A default install: no OCR engine, no LLM."""
    import sys

    from pdfmux.extractors import rapid_ocr

    monkeypatch.setattr(rapid_ocr, "_check_rapidocr", lambda: False)
    monkeypatch.setattr(rapid_ocr, "_shared", None)
    monkeypatch.setitem(sys.modules, "rapidocr", None)


@pytest.fixture(autouse=True)
def _no_other_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Surya, LLM vision and the agentic pass's other engines out of these tests."""
    from pdfmux import agentic
    from pdfmux.extractors import llm, ocr

    monkeypatch.setattr(ocr.OCRExtractor, "available", lambda self: False)
    monkeypatch.setattr(llm.LLMExtractor, "available", lambda self: False)
    monkeypatch.setattr(agentic, "_get_fallback_extractors", lambda current: [])
    # The image-table step builds its own engine when RapidOCR is installed locally.
    monkeypatch.setattr("pdfmux.image_table_ocr.ocr_image_to_table", lambda *a, **k: None)
    monkeypatch.delenv("PDFMUX_OCR_MIN_TEXT_RECALL", raising=False)


def _page(tmp_path: Path, name: str, lines: list[str], font: str, picture: fitz.Rect) -> Path:
    """One page: a picture, then ``lines`` printed from the top of the page."""
    path = tmp_path / name
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 100), False)
    pix.set_rect(pix.irect, (40, 90, 200))
    page.insert_image(picture, pixmap=pix)
    y = 90
    for line in lines:
        page.insert_text((72, y), line, fontname=font, fontsize=16)
        y += 34
    doc.save(str(path))
    doc.close()
    return path


def _standard(path: Path):
    return process(path, quality="standard", use_cache=False)


def _stream(path: Path):
    events = list(process_streaming(path, quality="standard"))
    pages = [e.data for e in events if e.type == "page"]
    warnings = next(e.data["warnings"] for e in events if e.type == "complete")
    return pages, warnings


# ---------------------------------------------------------------------------
# 1. Text printed over a picture
# ---------------------------------------------------------------------------


class TestTextOverAPicture:
    def test_audit_reads_the_text_layer(self, tmp_path: Path) -> None:
        path = _page(tmp_path, "over.pdf", ENGLISH, "helv", PICTURE_UNDER_TEXT)
        (page,) = audit_document(path).pages
        assert page.quality != "empty"
        assert "Quarterly revenue report" in page.text

    def test_standard_quality_returns_the_text_without_ocr(self, tmp_path: Path, no_ocr) -> None:
        """A default install used to return nothing for this page in standard quality."""
        path = _page(tmp_path, "over.pdf", ENGLISH, "helv", PICTURE_UNDER_TEXT)
        fast = process(path, quality="fast", use_cache=False)
        standard = _standard(path)
        assert "Quarterly revenue report, Seoul office" in fast.text
        assert "Quarterly revenue report, Seoul office" in standard.text
        assert "Owner: Minsu Kim, finance team" in standard.text
        assert "No text extracted from any page" not in standard.warnings

    def test_streaming_returns_the_text_without_ocr(self, tmp_path: Path, no_ocr) -> None:
        path = _page(tmp_path, "over.pdf", KOREAN, "korea", PICTURE_UNDER_TEXT)
        pages, _ = _stream(path)
        assert "보고서" in pages[0]["text"]


# ---------------------------------------------------------------------------
# 2. Pictures are read and appended; the text layer is left alone
# ---------------------------------------------------------------------------


class TestPictureTextIsAppended:
    def test_korean_text_layer_survives_and_caption_is_added(
        self, tmp_path: Path, install_ocr
    ) -> None:
        engine = install_ocr(FakeEngine(full_page=[HANGUL_MISREAD, *CAPTION], picture=CAPTION))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        result = _standard(path)

        assert "보고서" in result.text
        assert "김민수 부장" in result.text
        assert "Figure 1. Revenue by region, 2026" in result.text
        assert MISREAD_MARK not in result.text
        assert result.text.index("김민수") < result.text.index("Figure 1.")
        assert engine.calls == ["picture"], "the page itself must not be re-read"
        assert "rapidocr" in result.extractor_used

    def test_streaming_gives_the_same_page(self, tmp_path: Path, install_ocr) -> None:
        install_ocr(FakeEngine(full_page=[HANGUL_MISREAD, *CAPTION], picture=CAPTION))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        pages, _ = _stream(path)

        assert pages[0]["ocr_applied"] is True
        assert "보고서" in pages[0]["text"]
        assert "Seoul 1,250 Busan 840 Incheon 410" in pages[0]["text"]
        assert MISREAD_MARK not in pages[0]["text"]

    def test_only_picture_lines_are_ocr_readings(self, tmp_path: Path, install_ocr) -> None:
        """Review flags rank OCR readings; the digital text layer is not one."""
        from pdfmux.regions import region_ocr

        install_ocr(FakeEngine(picture=CAPTION))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        region = region_ocr(path, 0, "\n".join(KOREAN))

        assert region.n_recovered == 1
        assert [line.text for line in region.lines] == CAPTION
        assert [line.index for line in region.lines] == [0, 1]
        # Boxes are placed on the page, inside the picture they were read from.
        for line in region.lines:
            assert line.bbox is not None
            assert fitz.Rect(line.bbox) in PICTURE_BELOW

    def test_digital_text_over_a_picture_is_not_read_twice(
        self, tmp_path: Path, install_ocr
    ) -> None:
        """A picture under part of the text: OCR lines over that text are dropped."""
        from pdfmux.regions import WeakRegion, _rereads_text_layer, ocr_region_lines

        # A line 40 px down the rendered picture sits on top of the printed text.
        install_ocr(FakeEngine(picture=[HANGUL_MISREAD], picture_top_px=40))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_UNDER_TEXT)
        region = WeakRegion(page_num=0, bbox=tuple(PICTURE_UNDER_TEXT), reason="test")
        (line,) = ocr_region_lines(path, region)
        text_boxes = [
            fitz.Rect(b[:4]) for b in fitz.open(str(path))[0].get_text("blocks") if b[6] == 0
        ]
        assert _rereads_text_layer(line, text_boxes)

    def test_region_ocr_failure_is_logged_not_hidden(
        self, tmp_path: Path, install_ocr, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Region OCR failed on every page for months because the error was logged at DEBUG."""
        from pdfmux.regions import region_ocr

        class Broken(FakeEngine):
            def __call__(self, img_bytes: bytes):
                raise TypeError("'RapidOCROutput' object is not subscriptable")

        install_ocr(Broken())
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        with caplog.at_level(logging.WARNING, logger="pdfmux.regions"):
            region = region_ocr(path, 0, "\n".join(KOREAN))
        assert region.n_recovered == 0
        assert region.text == "\n".join(KOREAN)
        assert "Region OCR failed on page 0" in caplog.text


# ---------------------------------------------------------------------------
# 3. Full-page OCR may not replace a text layer it could not read
# ---------------------------------------------------------------------------


class TestWrongScriptReadingIsRefused:
    def test_korean_text_layer_is_kept_and_the_caller_is_told(
        self, tmp_path: Path, install_ocr
    ) -> None:
        install_ocr(FakeEngine(full_page=[HANGUL_MISREAD, *CAPTION]))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_UNDER_TEXT)
        result = _standard(path)

        assert "보고서" in result.text
        assert MISREAD_MARK not in result.text
        assert "Figure 1." not in result.text
        assert "rapidocr" not in result.extractor_used
        notes = [w for w in result.warnings if "OCR could not read this page's Hangul text" in w]
        assert len(notes) == 1 and notes[0].startswith("Page 1:")
        assert not any("could not be recovered" in w for w in result.warnings)

    def test_streaming_keeps_it_too(self, tmp_path: Path, install_ocr) -> None:
        install_ocr(FakeEngine(full_page=[HANGUL_MISREAD, *CAPTION]))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_UNDER_TEXT)
        pages, warnings = _stream(path)

        assert pages[0]["ocr_applied"] is False
        assert "보고서" in pages[0]["text"]
        assert any("OCR could not read this page's Hangul text" in w for w in warnings)

    def test_same_script_reading_still_replaces(self, tmp_path: Path, install_ocr) -> None:
        """The old behaviour stands when OCR read the page: the fuller reading wins."""
        install_ocr(FakeEngine(full_page=[*ENGLISH, *CAPTION]))
        path = _page(tmp_path, "en.pdf", ENGLISH, "helv", PICTURE_UNDER_TEXT)
        result = _standard(path)

        assert "Figure 1. Revenue by region, 2026" in result.text
        assert "rapidocr" in result.extractor_used
        assert not any("OCR could not read" in w for w in result.warnings)

    def test_check_can_be_turned_off(
        self, tmp_path: Path, install_ocr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PDFMUX_OCR_MIN_TEXT_RECALL", "0")
        install_ocr(FakeEngine(full_page=[HANGUL_MISREAD, *CAPTION]))
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_UNDER_TEXT)
        assert MISREAD_MARK in _standard(path).text

    def test_agentic_pass_does_not_bypass_the_rule(self) -> None:
        """OCR extractors report a fixed 0.85, which would beat any shorter page."""
        from pdfmux.agentic import _ocr_lost_the_text_layer

        digital = PageResult(0, "\n".join(KOREAN), 0.55, PageQuality.GOOD, "pymupdf4llm")
        misread = PageResult(
            0, HANGUL_MISREAD + "\nFigure 1", 0.85, PageQuality.GOOD, "rapidocr", ocr_applied=True
        )
        reread = PageResult(
            0, "\n".join(KOREAN) + "\n그림 1", 0.85, PageQuality.GOOD, "rapidocr", ocr_applied=True
        )
        other_digital = PageResult(0, "Figure 1", 0.9, PageQuality.GOOD, "opendataloader")

        assert _ocr_lost_the_text_layer(digital, misread)
        assert not _ocr_lost_the_text_layer(digital, reread)
        assert not _ocr_lost_the_text_layer(digital, other_digital)
        assert not _ocr_lost_the_text_layer(misread, reread)


# ---------------------------------------------------------------------------
# 4. A page OCR read and could not improve is not "unrecovered"
# ---------------------------------------------------------------------------


class TestCheckedPageIsNotUnrecovered:
    def test_picture_without_text_costs_nothing(self, tmp_path: Path, install_ocr) -> None:
        """Four correct sentences and a photo used to score 0.40 and ask for an OCR install."""
        install_ocr(FakeEngine())  # OCR finds no text anywhere
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        fast = process(path, quality="fast", use_cache=False)
        standard = _standard(path)

        assert "보고서" in standard.text
        assert standard.confidence == pytest.approx(fast.confidence)
        assert not any("could not be recovered" in w for w in standard.warnings)
        assert not any("Install pdfmux[ocr]" in w for w in standard.warnings)

    def test_without_ocr_the_install_hint_still_shows(self, tmp_path: Path, no_ocr) -> None:
        """Nothing read the picture, so saying so is still right."""
        path = _page(tmp_path, "ko.pdf", KOREAN, "korea", PICTURE_BELOW)
        standard = _standard(path)

        assert "보고서" in standard.text
        assert any("Install pdfmux[ocr]" in w for w in standard.warnings)
