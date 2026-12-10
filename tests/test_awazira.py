"""Tests for the Awazira.PDF extractor."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdfmux.errors import ExtractorNotAvailable
from pdfmux.extractors import extractor_names
from pdfmux.extractors.awazira import AwaziraExtractor, _check_awazira
from pdfmux.types import PageQuality

requires_awazira = pytest.mark.skipif(not _check_awazira(), reason="awazira-pdf not installed")


class TestAwaziraCheck:
    """Availability check and registration."""

    def test_check_returns_bool(self) -> None:
        assert isinstance(_check_awazira(), bool)

    def test_registered(self) -> None:
        assert "awazira" in extractor_names()

    def test_extractor_name(self) -> None:
        assert AwaziraExtractor().name == "awazira"


class TestAwaziraUnavailable:
    """Behaviour when awazira-pdf is missing."""

    def test_unavailable_when_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("pdfmux.extractors.awazira._check_awazira", lambda: False)
        assert AwaziraExtractor().available() is False

    def test_extract_raises_when_unavailable(
        self, digital_pdf: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("pdfmux.extractors.awazira._check_awazira", lambda: False)
        with pytest.raises(ExtractorNotAvailable):
            list(AwaziraExtractor().extract(digital_pdf))


@requires_awazira
class TestAwaziraExtract:
    """Extraction against real PDFs."""

    def test_digital_pdf(self, digital_pdf: Path) -> None:
        pages = list(AwaziraExtractor().extract(digital_pdf))
        assert [p.page_num for p in pages] == [0, 1]
        assert all(p.quality == PageQuality.GOOD for p in pages)
        assert all(p.extractor == "awazira" for p in pages)
        assert "sample PDF document" in pages[0].text
        assert "second page" in pages[1].text

    def test_multi_page_pdf(self, multi_page_pdf: Path) -> None:
        pages = list(AwaziraExtractor().extract(multi_page_pdf))
        assert [p.page_num for p in pages] == [0, 1, 2, 3, 4]
        assert all(f"Page {i + 1} of 5" in p.text for i, p in enumerate(pages))

    def test_page_selection(self, multi_page_pdf: Path) -> None:
        pages = list(AwaziraExtractor().extract(multi_page_pdf, pages=[1, 0, 99]))
        assert [p.page_num for p in pages] == [0, 1]

    def test_empty_pdf(self, empty_pdf: Path) -> None:
        pages = list(AwaziraExtractor().extract(empty_pdf))
        assert all(p.quality == PageQuality.EMPTY for p in pages)
        assert all(p.confidence == 0.0 for p in pages)

    def test_not_a_pdf_yields_nothing(self, tmp_path: Path) -> None:
        bogus = tmp_path / "bogus.pdf"
        bogus.write_text("<html>not a pdf</html>")
        assert list(AwaziraExtractor().extract(bogus)) == []
