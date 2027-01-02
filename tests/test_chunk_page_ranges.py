"""Chunks report the pages they came from.

Regression: in 1.10.0 ``load_llm_context()`` and ``chunk()`` returned
``page_start == page_end == 1`` for every chunk. The pipeline joins pages with
a blank line while the chunker looked for a ``---`` separator that is never
there, so the whole document counted as page 1.

Convention under test: ``page_start`` / ``page_end`` are 1-indexed, inclusive.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest
from typer.testing import CliRunner

from conftest import assert_cli_ok

import pdfmux
from pdfmux.chunking import chunk_by_sections, chunk_for_rag, pages_from_json
from pdfmux.cli import app
from pdfmux.formatters.json_fmt import format_llm

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_result_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fresh result cache per test: a cached 1.10.0 result would hide the bug or the fix."""
    import pdfmux.result_cache as result_cache_module

    monkeypatch.setenv("PDFMUX_CACHE_DIR", str(tmp_path / "pdfmux_cache"))
    monkeypatch.setenv("PDFMUX_NO_UPSELL", "1")
    result_cache_module.reset_default_cache()
    yield
    result_cache_module.reset_default_cache()


def _body(page, section: int, *, lines: int = 12, top: int = 130) -> None:
    y = top
    for j in range(lines):
        page.insert_text(
            (72, y),
            f"This is body sentence {j} of section {section}, with enough words to be prose.",
            fontsize=11,
        )
        y += 18


def _heading(page, title: str) -> None:
    page.insert_text((72, 90), title, fontsize=22)


@pytest.fixture
def three_section_pdf(tmp_path: Path) -> Path:
    """3 pages, one heading + body per page: 'Section N Heading' is on page N."""
    path = tmp_path / "three_sections.pdf"
    doc = fitz.open()
    for n in (1, 2, 3):
        page = doc.new_page()
        _heading(page, f"Section {n} Heading")
        _body(page, n)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def spanning_pdf(tmp_path: Path) -> Path:
    """3 pages: 'Alpha Heading' runs over pages 1-2, 'Beta Heading' is on page 3."""
    path = tmp_path / "spanning.pdf"
    doc = fitz.open()
    page = doc.new_page()
    _heading(page, "Alpha Heading")
    _body(page, 1)
    page = doc.new_page()
    _body(page, 2, top=90)
    page = doc.new_page()
    _heading(page, "Beta Heading")
    _body(page, 3)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def blank_middle_pdf(tmp_path: Path) -> Path:
    """3 pages: heading + body on page 1, page 2 blank, heading + body on page 3."""
    path = tmp_path / "blank_middle.pdf"
    doc = fitz.open()
    page = doc.new_page()
    _heading(page, "First Heading")
    _body(page, 1)
    doc.new_page()
    page = doc.new_page()
    _heading(page, "Last Heading")
    _body(page, 3)
    doc.save(str(path))
    doc.close()
    return path


def _ranges(chunks: list[dict]) -> dict[str, set[tuple[int, int]]]:
    out: dict[str, set[tuple[int, int]]] = {}
    for c in chunks:
        out.setdefault(c["title"], set()).add((c["page_start"], c["page_end"]))
    return out


# ---------------------------------------------------------------------------
# Public API on real PDFs
# ---------------------------------------------------------------------------


class TestLoadLlmContextPages:
    def test_each_section_reports_its_own_page(self, three_section_pdf: Path) -> None:
        chunks = pdfmux.load_llm_context(three_section_pdf)
        assert _ranges(chunks) == {
            "Section 1 Heading": {(1, 1)},
            "Section 2 Heading": {(2, 2)},
            "Section 3 Heading": {(3, 3)},
        }

    def test_section_spanning_two_pages(self, spanning_pdf: Path) -> None:
        chunks = pdfmux.load_llm_context(spanning_pdf)
        assert _ranges(chunks) == {"Alpha Heading": {(1, 2)}, "Beta Heading": {(3, 3)}}

    def test_blank_page_does_not_shift_numbering(self, blank_middle_pdf: Path) -> None:
        chunks = pdfmux.load_llm_context(blank_middle_pdf)
        assert _ranges(chunks) == {"First Heading": {(1, 1)}, "Last Heading": {(3, 3)}}

    def test_chunk_text_is_the_text_of_those_pages(self, three_section_pdf: Path) -> None:
        for c in pdfmux.load_llm_context(three_section_pdf):
            n = c["page_start"]
            assert f"of section {n}," in c["text"]
            for other in {1, 2, 3} - {n}:
                assert f"of section {other}," not in c["text"]


class TestChunkPages:
    def test_each_section_reports_its_own_page(self, three_section_pdf: Path) -> None:
        chunks = pdfmux.chunk(three_section_pdf)
        assert _ranges(chunks) == {
            "Section 1 Heading": {(1, 1)},
            "Section 2 Heading": {(2, 2)},
            "Section 3 Heading": {(3, 3)},
        }
        assert [c["index"] for c in chunks] == list(range(len(chunks)))

    def test_sub_split_chunks_keep_their_page(self, three_section_pdf: Path) -> None:
        """Sections split to fit max_tokens still report the page of their own text."""
        chunks = pdfmux.chunk(three_section_pdf, max_tokens=80, overlap=10)
        assert len(chunks) > 3
        assert _ranges(chunks) == {
            "Section 1 Heading": {(1, 1)},
            "Section 2 Heading": {(2, 2)},
            "Section 3 Heading": {(3, 3)},
        }

    def test_sub_split_of_spanning_section_narrows_the_range(self, spanning_pdf: Path) -> None:
        """A section over pages 1-2, split small, yields parts on page 1 and parts on page 2."""
        chunks = pdfmux.chunk(spanning_pdf, max_tokens=60, overlap=0)
        alpha = [(c["page_start"], c["page_end"]) for c in chunks if c["title"] == "Alpha Heading"]
        assert alpha[0] == (1, 1)
        assert alpha[-1] == (2, 2)
        assert all(1 <= start <= end <= 2 for start, end in alpha)
        assert alpha == sorted(alpha)
        for c in chunks:
            if c["title"] == "Alpha Heading" and c["page_start"] == c["page_end"]:
                assert f"of section {c['page_start']}," in c["text"]
        assert _ranges(chunks)["Beta Heading"] == {(3, 3)}

    def test_blank_page_does_not_shift_numbering(self, blank_middle_pdf: Path) -> None:
        chunks = pdfmux.chunk(blank_middle_pdf)
        assert _ranges(chunks) == {"First Heading": {(1, 1)}, "Last Heading": {(3, 3)}}

    def test_agrees_with_load_llm_context(self, spanning_pdf: Path) -> None:
        assert _ranges(pdfmux.chunk(spanning_pdf, max_tokens=100_000)) == _ranges(
            pdfmux.load_llm_context(spanning_pdf)
        )


class TestCliChunkPages:
    def test_convert_chunk_reports_pages(self, three_section_pdf: Path, tmp_path: Path) -> None:
        out = tmp_path / "out.chunks.json"
        result = runner.invoke(app, ["convert", str(three_section_pdf), "--chunk", "-o", str(out)])
        assert_cli_ok(result)
        payload = json.loads(out.read_text())
        assert payload["total_chunks"] == len(payload["chunks"])
        assert _ranges(payload["chunks"]) == {
            "Section 1 Heading": {(1, 1)},
            "Section 2 Heading": {(2, 2)},
            "Section 3 Heading": {(3, 3)},
        }

    def test_convert_chunk_ignores_format_flag(
        self, three_section_pdf: Path, tmp_path: Path
    ) -> None:
        """--chunk -f json used to chunk the JSON document itself."""
        out = tmp_path / "out.chunks.json"
        result = runner.invoke(
            app, ["convert", str(three_section_pdf), "--chunk", "-f", "json", "-o", str(out)]
        )
        assert_cli_ok(result)
        payload = json.loads(out.read_text())
        assert [c["title"] for c in payload["chunks"]] == [
            "Section 1 Heading",
            "Section 2 Heading",
            "Section 3 Heading",
        ]
        assert not any('"schema_version"' in c["text"] for c in payload["chunks"])

    def test_convert_format_llm_reports_pages(
        self, three_section_pdf: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out.json"
        result = runner.invoke(
            app, ["convert", str(three_section_pdf), "-f", "llm", "-o", str(out)]
        )
        assert_cli_ok(result)
        chunks = json.loads(out.read_text())["chunks"]
        assert [(c["page_start"], c["page_end"]) for c in chunks] == [(1, 1), (2, 2), (3, 3)]


# ---------------------------------------------------------------------------
# Chunker, page-aware input
# ---------------------------------------------------------------------------

PAGES = [
    (1, "# Intro\n\nIntro text on page one."),
    (2, "More intro on page two.\n\n# Methods\n\nMethods text on page two."),
    (3, "Methods continue on page three."),
    (4, "# Results\n\nResults on page four."),
]


class TestChunkBySectionsWithPages:
    def test_page_ranges(self) -> None:
        chunks = chunk_by_sections(pages=PAGES)
        assert [(c.title, c.page_start, c.page_end) for c in chunks] == [
            ("Intro", 1, 2),
            ("Methods", 2, 3),
            ("Results", 4, 4),
        ]

    def test_text_crosses_the_page_join(self) -> None:
        chunks = chunk_by_sections(pages=PAGES)
        assert chunks[0].text == "# Intro\n\nIntro text on page one.\n\nMore intro on page two."

    def test_blank_pages_keep_their_number(self) -> None:
        pages = [(1, "# A\n\nText a."), (2, ""), (3, "   \n"), (4, "# B\n\nText b.")]
        chunks = chunk_by_sections(pages=pages)
        assert [(c.title, c.page_start, c.page_end) for c in chunks] == [("A", 1, 1), ("B", 4, 4)]

    def test_no_headings_falls_back_to_real_page_numbers(self) -> None:
        pages = [(1, "First page."), (2, ""), (3, "Third page.")]
        chunks = chunk_by_sections(pages=pages)
        assert [(c.title, c.page_start, c.page_end, c.text) for c in chunks] == [
            ("Page 1", 1, 1, "First page."),
            ("Page 3", 3, 3, "Third page."),
        ]

    def test_page_numbers_are_taken_from_the_input(self) -> None:
        """A page subset keeps the document's numbering."""
        chunks = chunk_by_sections(pages=[(7, "# Seven\n\nText."), (9, "# Nine\n\nText.")])
        assert [(c.page_start, c.page_end) for c in chunks] == [(7, 7), (9, 9)]

    def test_empty_pages_give_no_chunks(self) -> None:
        assert chunk_by_sections(pages=[]) == []
        assert chunk_by_sections(pages=[(1, ""), (2, "  ")]) == []
        assert chunk_for_rag(pages=[]) == []

    def test_metadata_is_carried(self) -> None:
        chunks = chunk_by_sections(confidence=0.7, extractor="x", ocr_applied=True, pages=PAGES)
        assert all((c.confidence, c.extractor, c.ocr_applied) == (0.7, "x", True) for c in chunks)


class TestChunkForRagWithPages:
    def _long_pages(self) -> list[tuple[int, str]]:
        def para(page: int, i: int) -> str:
            return f"Paragraph {i} on page {page}. " + "word " * 30

        return [
            (1, "# Long\n\n" + "\n\n".join(para(1, i) for i in range(4))),
            (2, "\n\n".join(para(2, i) for i in range(4))),
            (3, "\n\n".join(para(3, i) for i in range(4)) + "\n\n# Short\n\nTail on page three."),
        ]

    def test_unsplit_section_reports_full_range(self) -> None:
        chunks = chunk_for_rag(pages=self._long_pages(), max_tokens=10_000, overlap_tokens=0)
        assert [(c.title, c.page_start, c.page_end) for c in chunks] == [
            ("Long", 1, 3),
            ("Short", 3, 3),
        ]

    def test_split_parts_report_their_own_pages(self) -> None:
        chunks = chunk_for_rag(pages=self._long_pages(), max_tokens=60, overlap_tokens=0)
        long_parts = [c for c in chunks if c.title == "Long"]
        assert len(long_parts) > 3
        for c in long_parts:
            pages_named = {int(p) for p in _pages_named(c.text)}
            assert pages_named == set(range(c.page_start, c.page_end + 1))
        assert {c.page_start for c in long_parts} == {1, 2, 3}

    def test_overlap_prefix_does_not_widen_the_range(self) -> None:
        pages = [(1, "# A\n\n" + "alpha " * 40), (2, "# B\n\n" + "beta " * 40)]
        chunks = chunk_for_rag(pages=pages, max_tokens=500, overlap_tokens=10)
        assert chunks[1].text.startswith("...")
        assert "alpha" in chunks[1].text
        assert (chunks[1].page_start, chunks[1].page_end) == (2, 2)

    def test_sentence_split_parts_report_their_own_pages(self) -> None:
        """One paragraph per page, each over the limit: falls through to sentence splitting."""
        pages = [
            (1, "# Dense\n\n" + " ".join(f"Sentence {i} on page 1 here." for i in range(20))),
            (2, " ".join(f"Sentence {i} on page 2 here." for i in range(20))),
        ]
        chunks = chunk_for_rag(pages=pages, max_tokens=30, overlap_tokens=0)
        assert len(chunks) > 4
        for c in chunks:
            assert {int(p) for p in _pages_named(c.text)} == set(
                range(c.page_start, c.page_end + 1)
            )


def _pages_named(text: str) -> list[str]:
    import re

    return re.findall(r"on page (\d+)", text)


# ---------------------------------------------------------------------------
# Joined-string input (no per-page data)
# ---------------------------------------------------------------------------


class TestJoinedStringInput:
    def test_section_ending_at_a_separator_stays_on_its_page(self) -> None:
        """A section that ends where the page ends does not leak onto the next page."""
        text = "# One\n\nText one.\n\n---\n\n# Two\n\nText two.\n\n---\n\n# Three\n\nText three."
        chunks = chunk_by_sections(text)
        assert [(c.title, c.page_start, c.page_end) for c in chunks] == [
            ("One", 1, 1),
            ("Two", 2, 2),
            ("Three", 3, 3),
        ]

    def test_string_without_separators_is_one_page(self) -> None:
        chunks = chunk_by_sections("# One\n\nText.\n\n# Two\n\nText.")
        assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (1, 1)]


# ---------------------------------------------------------------------------
# Formatter + helper
# ---------------------------------------------------------------------------


class TestFormatLlmPageEntries:
    def test_page_entries_drive_page_ranges(self) -> None:
        entries = [{"page": n, "text": t} for n, t in PAGES]
        joined = "\n\n".join(t for _, t in PAGES)
        data = json.loads(format_llm(joined, source="x.pdf", confidence=0.9, page_entries=entries))
        assert [(c["title"], c["page_start"], c["page_end"]) for c in data["chunks"]] == [
            ("Intro", 1, 2),
            ("Methods", 2, 3),
            ("Results", 4, 4),
        ]

    def test_without_page_entries_still_works(self) -> None:
        data = json.loads(format_llm("# A\n\nText.", source="x.pdf", confidence=0.9))
        assert [(c["page_start"], c["page_end"]) for c in data["chunks"]] == [(1, 1)]


class TestPagesFromJson:
    def test_reads_page_number_and_text(self, three_section_pdf: Path) -> None:
        from pdfmux.pipeline import process

        pages = pages_from_json(process(three_section_pdf, output_format="json").text)
        assert [n for n, _ in pages] == [1, 2, 3]
        assert all(f"of section {n}," in text for n, text in pages)

    def test_missing_pages_key(self) -> None:
        assert pages_from_json("{}") == []
