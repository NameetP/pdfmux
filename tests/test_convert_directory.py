"""`pdfmux convert <directory>` converts every PDF and writes manifest.json.

Regression: in 1.10.0 the command crashed after writing the first file with
``AttributeError: 'ConversionResult' object has no attribute 'total_cost_usd'``.
The batch manifest read a field that only ``DocumentResult`` had, while
``process_batch()`` yields ``ConversionResult``. No test converted a directory.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import fitz
import pytest
from typer.testing import CliRunner

from conftest import assert_cli_ok

from pdfmux.cli import app
from pdfmux.pipeline import ConversionResult, process, process_batch

runner = CliRunner()

NAMES = ("alpha", "bravo", "charlie")


@pytest.fixture(autouse=True)
def _isolated_result_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import pdfmux.result_cache as result_cache_module

    monkeypatch.setenv("PDFMUX_CACHE_DIR", str(tmp_path / "pdfmux_cache"))
    monkeypatch.setenv("PDFMUX_NO_UPSELL", "1")
    monkeypatch.delenv("PDFMUX_NO_CACHE", raising=False)
    result_cache_module.reset_default_cache()
    yield
    result_cache_module.reset_default_cache()


def _make_pdf(path: Path, label: str, pages: int = 2) -> Path:
    doc = fitz.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        y = 90
        for j in range(10):
            page.insert_text(
                (72, y),
                f"Document {label}, page {n}, line {j}: plain digital text for extraction.",
                fontsize=11,
            )
            y += 18
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def pdf_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "inbox"
    directory.mkdir()
    for name in NAMES:
        _make_pdf(directory / f"{name}.pdf", name)
    return directory


class TestConvertDirectory:
    def test_converts_every_pdf(self, pdf_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "out"
        result = runner.invoke(app, ["convert", str(pdf_dir), "-o", str(out)])
        assert_cli_ok(result)

        for name in NAMES:
            md = out / f"{name}.md"
            assert md.is_file(), f"{name}.md was not written"
            assert f"Document {name}, page 1" in md.read_text()
            assert f"Document {name}, page 2" in md.read_text()
        assert "3 converted, 0 failed" in result.output

    def test_manifest_lists_every_document(self, pdf_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "out"
        result = runner.invoke(app, ["convert", str(pdf_dir), "-o", str(out)])
        assert_cli_ok(result)

        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["summary"]["total"] == 3
        assert manifest["summary"]["processed"] == 3
        assert manifest["summary"]["failed"] == 0
        assert manifest["summary"]["total_cost_usd"] == 0.0

        docs = {d["path"]: d for d in manifest["documents"]}
        assert set(docs) == {f"{name}.pdf" for name in NAMES}
        for name in NAMES:
            doc = docs[f"{name}.pdf"]
            assert doc["status"] == "ok"
            assert doc["output"] == f"{name}.md"
            assert doc["page_count"] == 2
            assert doc["cost_usd"] == 0.0
            assert 0.0 <= doc["confidence"] <= 1.0

    def test_default_output_is_the_input_directory(self, pdf_dir: Path) -> None:
        result = runner.invoke(app, ["convert", str(pdf_dir)])
        assert_cli_ok(result)
        assert sorted(p.name for p in pdf_dir.glob("*.md")) == [f"{n}.md" for n in NAMES]
        assert (pdf_dir / "manifest.json").is_file()

    @pytest.mark.parametrize("fmt,ext", [("json", ".json"), ("llm", ".json")])
    def test_other_formats(self, pdf_dir: Path, tmp_path: Path, fmt: str, ext: str) -> None:
        out = tmp_path / "out"
        result = runner.invoke(app, ["convert", str(pdf_dir), "-o", str(out), "-f", fmt])
        assert_cli_ok(result)
        for name in NAMES:
            json.loads((out / f"{name}{ext}").read_text())

    def test_second_run_served_from_cache(self, pdf_dir: Path, tmp_path: Path) -> None:
        """Results rebuilt from the cache carry the same fields as fresh ones."""
        for run in ("first", "second"):
            out = tmp_path / run
            result = runner.invoke(app, ["convert", str(pdf_dir), "-o", str(out)])
            assert_cli_ok(result, context=f"{run} run")
            manifest = json.loads((out / "manifest.json").read_text())
            assert manifest["summary"]["processed"] == 3

    def test_one_bad_file_does_not_stop_the_batch(self, pdf_dir: Path, tmp_path: Path) -> None:
        (pdf_dir / "broken.pdf").write_bytes(b"this is not a pdf")
        out = tmp_path / "out"
        runner.invoke(app, ["convert", str(pdf_dir), "-o", str(out)])

        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["summary"]["processed"] == 3
        assert manifest["summary"]["failed"] == 1
        docs = {d["path"]: d["status"] for d in manifest["documents"]}
        assert docs["broken.pdf"] == "error"
        for name in NAMES:
            assert (out / f"{name}.md").is_file()


class TestConversionResultCost:
    def test_process_reports_total_cost(self, pdf_dir: Path) -> None:
        result = process(pdf_dir / "alpha.pdf")
        assert result.total_cost_usd == 0.0

    def test_process_batch_results_have_total_cost(self, pdf_dir: Path) -> None:
        results = dict(process_batch(sorted(pdf_dir.glob("*.pdf"))))
        assert len(results) == 3
        for result in results.values():
            assert isinstance(result, ConversionResult)
            assert result.total_cost_usd == 0.0

    def test_total_cost_sums_page_costs(
        self, pdf_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A paid extractor's per-page cost reaches the result and the manifest."""
        import pdfmux.pipeline as pipeline_module
        from pdfmux.types import PageQuality, PageResult

        def _paid(file_path, classification, quality):
            pages = [
                PageResult(
                    page_num=i,
                    text=f"Paid page {i + 1} text with enough words to count as content.",
                    confidence=0.95,
                    quality=PageQuality.GOOD,
                    extractor="paid",
                    cost_usd=0.002,
                )
                for i in range(classification.page_count)
            ]
            return pages, "paid", []

        monkeypatch.setattr(pipeline_module, "_route_and_extract", _paid)
        monkeypatch.setattr(pipeline_module, "EXTRACTION_TIMEOUT_S", 0)

        result = process(pdf_dir / "alpha.pdf", quality="fast", use_cache=False)
        assert result.total_cost_usd == pytest.approx(0.004)

    def test_cache_round_trip_keeps_cost(self) -> None:
        from pdfmux.detect import PDFClassification
        from pdfmux.result_cache import _dict_to_result, _result_to_dict

        original = ConversionResult(
            text="x",
            format="markdown",
            confidence=0.9,
            extractor_used="paid",
            page_count=2,
            warnings=[],
            classification=PDFClassification(is_digital=True, page_count=2),
            total_cost_usd=0.004,
        )
        data = _result_to_dict(original)
        assert _dict_to_result(data).total_cost_usd == pytest.approx(0.004)

        # Entries written by 1.10.0 have no cost field.
        legacy = dict(asdict(original))
        del legacy["total_cost_usd"]
        assert _dict_to_result(legacy).total_cost_usd == 0.0


class TestConvertCreatesOutputDirectory:
    def test_output_in_new_directory(self, pdf_dir: Path, tmp_path: Path) -> None:
        """`-o newdir/out.md` used to fail with FileNotFoundError when newdir was missing."""
        out = tmp_path / "new" / "nested" / "out.md"
        result = runner.invoke(app, ["convert", str(pdf_dir / "alpha.pdf"), "-o", str(out)])
        assert_cli_ok(result)
        assert "Document alpha, page 1" in out.read_text()

    def test_chunk_output_in_new_directory(self, pdf_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "new" / "alpha.chunks.json"
        result = runner.invoke(
            app, ["convert", str(pdf_dir / "alpha.pdf"), "--chunk", "-o", str(out)]
        )
        assert_cli_ok(result)
        assert json.loads(out.read_text())["total_chunks"] >= 1
