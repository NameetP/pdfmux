"""Awazira.PDF extractor — local text extraction without PyMuPDF.

Awazira.PDF (https://pypi.org/project/awazira-pdf/) reads the text of each
page through its own engine. It needs no Java runtime, no GPU and no model
download. Text extraction belongs to the free Core licence of Awazira.PDF:
no licence file, no account and no key.

Speed: comparable to PyMuPDF on digital PDFs.
Install: pip install pdfmux[awazira]

This extractor reads embedded text only. Scanned pages come back empty and
are flagged by the pipeline as usual.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

from pdfmux.extractors import register
from pdfmux.types import PageQuality, PageResult

logger = logging.getLogger(__name__)


def _check_awazira() -> bool:
    """Check if awazira-pdf is installed."""
    try:
        import awazira_pdf  # noqa: F401

        return True
    except ImportError:
        return False


@register(name="awazira", priority=12)
class AwaziraExtractor:
    """Extract the text of each page with Awazira.PDF."""

    @property
    def name(self) -> str:
        return "awazira"

    def available(self) -> bool:
        return _check_awazira()

    def extract(
        self,
        file_path: str | Path,
        pages: list[int] | None = None,
    ) -> Iterator[PageResult]:
        """Yield one PageResult per page via Awazira.PDF.

        Args:
            file_path: Path to the PDF.
            pages: Optional 0-indexed page list. None = all pages.
        """
        if not self.available():
            from pdfmux.errors import ExtractorNotAvailable

            raise ExtractorNotAvailable(
                "awazira-pdf is not installed. Install with: pip install pdfmux[awazira]"
            )

        from awazira_pdf import Document

        file_path = Path(file_path)

        try:
            doc = Document.open(file_path.read_bytes())
        except Exception as e:
            logger.warning("Awazira.PDF could not open %s: %s", file_path.name, e)
            return

        try:
            page_count = doc.page_count
            selected = range(page_count) if pages is None else sorted(set(pages))

            for i in selected:
                if i < 0 or i >= page_count:
                    continue
                try:
                    text = doc.text(i)
                except Exception as e:
                    logger.warning(
                        "Awazira.PDF could not read page %d of %s: %s", i + 1, file_path.name, e
                    )
                    text = ""

                has_text = len(text.strip()) > 10

                yield PageResult(
                    page_num=i,
                    text=text,
                    confidence=0.9 if has_text else 0.0,
                    quality=PageQuality.GOOD if has_text else PageQuality.EMPTY,
                    extractor=self.name,
                )
        finally:
            doc.close()
