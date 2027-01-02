"""CLI entry point — the user-facing interface.

Usage:
    pdfmux invoice.pdf                                  → invoice.md
    pdfmux ./docs/ -o ./output/                         → batch convert
    pdfmux report.pdf --confidence                      → show confidence score
    pdfmux report.pdf -f llm                            → LLM-ready chunked JSON
    pdfmux ./docs/ --strict --min-confidence 0.20       → fail on low confidence
    pdfmux analyze report.pdf                           → per-page breakdown
    pdfmux serve                                        → start MCP server
    pdfmux doctor                                       → check your setup
    pdfmux doctor --check ./docs/                       → check a batch directory
    pdfmux bench report.pdf                             → benchmark extractors

Exit codes:
    0 — success (all documents >= --min-confidence, if --strict)
    1 — extraction or runtime error (file unreadable, extractor crashed, etc.)
    2 — usage error (bad arguments, file not found, profile missing)
    3 — strict gate failed: at least one document below --min-confidence

A document confidence below 0.50 always emits a stderr WARNING regardless of
--strict, so silent low-quality batches are visible in CI logs.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from pdfmux import __version__
from pdfmux.manifest_verify import DEFAULT_PUBKEY_URL as _PUBKEY_URL
from pdfmux.pipeline import process, process_batch

app = typer.Typer(
    name="pdfmux",
    help="PDF extraction that checks its own work.",
    add_completion=False,
    no_args_is_help=True,
)
profiles_app = typer.Typer(
    name="profiles",
    help="Manage saved configuration profiles (invoices, receipts, papers, ...).",
    no_args_is_help=True,
)
app.add_typer(profiles_app, name="profiles")
review_app = typer.Typer(
    name="review",
    help=(
        "Track OCR review flags across a folder: scan, resolve, export. "
        "Flags rank what to check; an unflagged line is not a verified line."
    ),
    no_args_is_help=True,
)
app.add_typer(review_app, name="review")
console = Console()


def _configure_logging(verbose: bool = False, debug: bool = False, quiet: bool = False) -> None:
    """Configure pdfmux logging based on CLI flags."""
    logger = logging.getLogger("pdfmux")
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    elif quiet:
        level = logging.ERROR
    else:
        level = logging.WARNING

    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(name)s %(levelname)s: %(message)s"))
        logger.addHandler(handler)


@app.command()
def convert(
    input_path: Path = typer.Argument(
        ...,
        help="PDF file or directory to convert.",
        exists=True,
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output file or directory. Defaults to same name with .md extension.",
    ),
    format: str = typer.Option(
        "markdown",
        "--format",
        "-f",
        help="Output format: markdown (default), json, csv, llm.",
    ),
    quality: str = typer.Option(
        "standard",
        "--quality",
        "-q",
        help="Quality preset: fast (rule-based), standard (auto), high (ML-based).",
    ),
    confidence: bool = typer.Option(
        False,
        "--confidence",
        help="Show confidence score in output.",
    ),
    schema: str | None = typer.Option(
        None,
        "--schema",
        "-s",
        help="JSON schema file or preset for structured extraction. "
        "Extracts tables as JSON, key-value pairs, and maps to schema fields.",
    ),
    chunk: bool = typer.Option(
        False,
        "--chunk",
        help="Output RAG-ready chunks instead of a single document. Layout-aware splitting.",
    ),
    max_tokens: int = typer.Option(
        500,
        "--max-tokens",
        help="Maximum tokens per chunk (only with --chunk).",
    ),
    overlap: int = typer.Option(
        50,
        "--overlap",
        help="Token overlap between adjacent chunks (only with --chunk).",
    ),
    stdout: bool = typer.Option(
        False,
        "--stdout",
        help="Print output to stdout instead of writing to file.",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        "-m",
        help="Routing strategy: economy (cheapest), balanced (default), premium (best quality).",
    ),
    budget: float | None = typer.Option(
        None,
        "--budget",
        help="Maximum cost in USD for LLM extraction (e.g. 0.50).",
    ),
    llm_provider: str | None = typer.Option(
        None,
        "--llm-provider",
        help="LLM provider override: gemini, gemma, claude, openai, ollama, "
        "or a provider defined in providers.yaml.",
    ),
    llm_model: str | None = typer.Option(
        None,
        "--llm-model",
        help="LLM model override (e.g. gpt-6-luna, claude-sonnet-5).",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable the smart result cache for this run.",
    ),
    clear_cache: bool = typer.Option(
        False,
        "--clear-cache",
        help="Wipe the smart result cache before extracting.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show INFO-level logs, including per-page progress for the extract, "
        "audit, and OCR stages (useful on long documents).",
    ),
    debug: bool = typer.Option(False, "--debug", help="Show DEBUG-level logs."),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress all logs except errors."),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Apply a saved profile (e.g. invoices, receipts, papers, contracts, bulk-rag). "
        "Explicit flags override profile values.",
    ),
    min_confidence: float = typer.Option(
        0.75,
        "--min-confidence",
        help="Minimum acceptable document confidence (0.0–1.0). Documents below this "
        "threshold are flagged. With --strict (default in 1.7+), the run exits 3 if "
        "any document falls below. Default 0.75 since 1.7 (was 0.0 in 1.6.x).",
    ),
    strict: bool = typer.Option(
        True,
        "--strict/--no-strict",
        help="Exit with code 3 if any document confidence falls below --min-confidence. "
        "Default True since 1.7 — pass --no-strict to restore 1.6.x warn-only behaviour. "
        "Recommended for batch runs in CI where silent low-quality output is unacceptable.",
    ),
) -> None:
    """Convert a PDF (or directory of PDFs) to Markdown."""
    _configure_logging(verbose=verbose, debug=debug, quiet=quiet)

    if not 0.0 <= min_confidence <= 1.0:
        console.print(
            f"[red]--min-confidence must be between 0.0 and 1.0 (got {min_confidence}).[/red]"
        )
        raise typer.Exit(2)

    # Apply profile defaults — explicit flags win over profile values.
    if profile:
        from pdfmux.profiles import apply_profile_defaults

        explicit: dict[str, object | None] = {
            "quality": quality if quality != "standard" else None,
            "format": format if format != "markdown" else None,
            "mode": mode,
            "schema": schema,
            "chunk": True if chunk else None,
            "max_tokens": max_tokens if max_tokens != 500 else None,
            "overlap": overlap if overlap != 50 else None,
            "confidence": True if confidence else None,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "budget": budget,
        }
        try:
            merged = apply_profile_defaults(profile, explicit)
        except KeyError:
            console.print(
                f"[red]Profile '{profile}' not found.[/red] "
                "Run [bold]pdfmux profiles list[/bold] to see available profiles."
            )
            raise typer.Exit(2)

        quality = str(merged.get("quality") or "standard")
        format = str(merged.get("format") or "markdown")
        if merged.get("mode") is not None:
            mode = str(merged["mode"])
        if merged.get("schema") is not None:
            schema = str(merged["schema"])
        chunk = bool(merged.get("chunk")) or chunk
        max_tokens = int(merged.get("max_tokens") or max_tokens)
        overlap = int(merged.get("overlap") or overlap)
        confidence = bool(merged.get("confidence")) or confidence
        if not llm_provider and merged.get("llm_provider"):
            llm_provider = str(merged["llm_provider"])
        if not llm_model and merged.get("llm_model"):
            llm_model = str(merged["llm_model"])
        if budget is None and merged.get("budget") is not None:
            budget = float(merged["budget"])  # type: ignore[arg-type]

    # Set LLM provider/model via env vars so extractors pick them up
    if llm_provider:
        os.environ["PDFMUX_LLM_PROVIDER"] = llm_provider
    if llm_model:
        os.environ["PDFMUX_LLM_MODEL"] = llm_model
    if mode:
        os.environ["PDFMUX_MODE"] = mode
    if budget is not None:
        os.environ["PDFMUX_BUDGET"] = str(budget)

    # Smart cache controls
    if clear_cache:
        from pdfmux.result_cache import get_default_cache

        removed = get_default_cache().clear()
        console.print(f"[dim]Cleared {removed} cache entries[/dim]")

    # Auto-switch to JSON format when schema is provided
    effective_format = format
    if schema and format == "markdown":
        effective_format = "json"

    if input_path.is_dir():
        _convert_directory(
            input_path,
            output,
            effective_format,
            quality,
            confidence,
            use_cache=not no_cache,
            min_confidence=min_confidence,
            strict=strict,
        )
    else:
        _convert_file(
            input_path,
            output,
            effective_format,
            quality,
            confidence,
            stdout,
            schema=schema,
            chunk_mode=chunk,
            max_tokens=max_tokens,
            overlap_tokens=overlap,
            use_cache=not no_cache,
            min_confidence=min_confidence,
            strict=strict,
        )


def _version_callback(value: bool) -> None:
    if value:
        import sys

        sys.stderr.write(f"pdfmux {__version__}\n")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show pdfmux version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """PDF extraction that checks its own work."""


@app.command()
def serve(
    http: bool = typer.Option(
        False,
        "--http",
        help="Use Streamable HTTP transport instead of stdio. Required for Smithery deployment.",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="Port for HTTP transport (default: 8000). Only used with --http.",
    ),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help=(
            "Host to bind HTTP server to (default: 127.0.0.1 — loopback only). "
            "Set to 0.0.0.0 to expose on all interfaces (requires explicit opt-in). "
            "Override default via PDFMUX_HTTP_HOST env var. Only used with --http."
        ),
    ),
    remote: bool = typer.Option(
        False,
        "--remote",
        help=(
            "Serve the hosted ChatGPT plugin (one tool, extract_tables; files by upload or URL, "
            "parsed in a sandbox). Needs PDFMUX_REMOTE_TOKEN. Default port 8011."
        ),
    ),
) -> None:
    """Start the MCP server for AI agent integration.

    Default: stdio transport (for Claude Desktop, Cursor, etc.)
    With --http: Streamable HTTP transport (for Smithery, remote deployment)
    With --remote: the hosted ChatGPT plugin (pdfmux.remote.server)
    """
    import sys

    if remote:
        from pdfmux.remote.server import run as run_remote

        run_remote(host=host, port=8011 if port == 8000 else port)
        return

    # Also support TRANSPORT env var for Docker/Smithery
    use_http = http or os.environ.get("TRANSPORT", "").lower() == "http"

    try:
        from pdfmux.mcp_server import run_http_server, run_server
    except ImportError:
        console.print(
            '[red]MCP server requires the "mcp" package.[/red]\n'
            'Install with: [bold]pip install "pdfmux[serve]"[/bold]'
        )
        raise typer.Exit(1)

    if use_http:
        sys.stderr.write(f"Starting pdfmux MCP server (HTTP) on {host}:{port}...\n")
        run_http_server(host=host, port=port)
    else:
        # Print to stderr — stdout is reserved for MCP JSON-RPC protocol
        sys.stderr.write("Starting pdfmux MCP server (stdio)...\n")
        run_server()


def _doctor_check_directory(directory: Path, sample_size: int) -> None:
    """Sample PDFs from a directory and recommend missing extras.

    Implements the antidote to the silent-failure mode: classify before you
    extract, and tell the user which extras to install based on the classes
    actually present in their input.
    """
    import importlib
    import random

    if not directory.exists() or not directory.is_dir():
        console.print(f"[red]✗[/red] Not a directory: {directory}")
        raise typer.Exit(2)

    pdfs = list(directory.rglob("*.pdf")) + list(directory.rglob("*.PDF"))
    if not pdfs:
        console.print(f"[yellow]No PDFs found under {directory}[/yellow]")
        return

    sample_n = min(sample_size, len(pdfs))
    sample = random.sample(pdfs, sample_n) if sample_n < len(pdfs) else pdfs

    console.print(
        f"[bold]Batch check[/bold]: {len(pdfs)} PDFs in [dim]{directory}[/dim] "
        f"(sampling {sample_n})"
    )

    from pdfmux.detect import classify

    counts = {
        "digital": 0,
        "scanned": 0,
        "graphical": 0,
        "tables": 0,
        "arabic": 0,
        "mixed": 0,
        "errors": 0,
    }
    for pdf in sample:
        try:
            cls = classify(pdf)
            if getattr(cls, "is_arabic", False):
                counts["arabic"] += 1
            if getattr(cls, "is_scanned", False):
                counts["scanned"] += 1
            if getattr(cls, "is_digital", False):
                counts["digital"] += 1
            if getattr(cls, "is_graphical", False):
                counts["graphical"] += 1
            if getattr(cls, "has_tables", False):
                counts["tables"] += 1
            if getattr(cls, "is_mixed", False):
                counts["mixed"] += 1
        except Exception:
            counts["errors"] += 1

    table = Table(show_header=True, header_style="bold")
    table.add_column("Page type", min_width=14)
    table.add_column("Sample count")
    table.add_column("Estimated batch share")
    for label in ("digital", "scanned", "graphical", "tables", "arabic", "mixed", "errors"):
        if counts[label] == 0:
            continue
        share = counts[label] / max(sample_n, 1)
        share_pct = f"{share:.0%} (~{int(round(share * len(pdfs)))} of {len(pdfs)})"
        color = "green" if label in ("digital", "tables") else "yellow"
        table.add_row(label, str(counts[label]), f"[{color}]{share_pct}[/{color}]")
    console.print(table)

    # Recommendations: what extras you SHOULD install based on what we saw.
    def _have(import_name: str) -> bool:
        try:
            importlib.import_module(import_name)
            return True
        except ImportError:
            return False

    rec_lines: list[str] = []
    if counts["scanned"] > 0 and not _have("rapidocr"):
        share = counts["scanned"] / max(sample_n, 1)
        eta = int(round(share * len(pdfs)))
        rec_lines.append(
            f"  [yellow]⚠[/yellow]  ~{eta} of {len(pdfs)} PDFs look scanned. "
            f"Without OCR they will return empty text.\n"
            f"     Install: [bold]pip install 'pdfmux[ocr]'[/bold]"
        )
    if counts["tables"] > 0 and not _have("docling.document_converter"):
        rec_lines.append(
            "  [yellow]⚠[/yellow]  Table-heavy pages detected. Docling improves table fidelity.\n"
            "     Install: [bold]pip install 'pdfmux[tables]'[/bold]"
        )
    if counts["arabic"] > 0:
        # Arabic detection just needs python-bidi (base dep). Suggest Gemma vision LLM
        # for hard pages and surface that path.
        rec_lines.append(
            "  [yellow]⚠[/yellow]  Arabic / RTL content detected. python-bidi handles digital "
            "pages; for scanned Arabic install a vision LLM.\n"
            "     Recommended: [bold]pip install 'pdfmux[llm-all]'[/bold] (Gemma reuses "
            "GEMINI_API_KEY)"
        )
    if counts["errors"] > 0:
        rec_lines.append(
            f"  [red]✗[/red]  {counts['errors']} of {sample_n} sampled PDFs failed to classify "
            "(corrupt or unreadable)."
        )

    if rec_lines:
        console.print()
        console.print("[bold]Recommendations for this batch[/bold]")
        for line in rec_lines:
            console.print(line)
    else:
        console.print()
        console.print("[green]✓[/green] Your installed extractors cover everything in this sample.")


@app.command()
def doctor(
    check: Path | None = typer.Option(
        None,
        "--check",
        help="Sample PDFs in a directory and recommend missing extras. "
        "Use this BEFORE running batch extraction to avoid silent OCR failures.",
    ),
    sample_size: int = typer.Option(
        10,
        "--sample-size",
        help="Number of PDFs to sample when --check is given (default 10).",
    ),
) -> None:
    """Check your setup — installed extractors, versions, and readiness.

    With --check <dir>: samples PDFs from the directory, classifies them, and
    warns you about missing extras (e.g. "23% of your batch is scanned —
    install pdfmux[ocr] or those pages will return empty").
    """
    import importlib
    import sys

    console.print(f"\n[bold]pdfmux {__version__}[/bold]")
    console.print(f"Python {sys.version.split()[0]}\n")

    if check is not None:
        _doctor_check_directory(check, sample_size)
        console.print()

    checks = [
        ("pymupdf", "fitz", "PyMuPDF", "Base (always available)"),
        ("pymupdf4llm", "pymupdf4llm", "pymupdf4llm", "Base (always available)"),
        (
            "opendataloader-pdf",
            "opendataloader_pdf",
            "OpenDataLoader",
            r"pip install pdfmux\[opendataloader]",
        ),
        ("awazira-pdf", "awazira_pdf", "Awazira.PDF", r"pip install pdfmux\[awazira]"),
        ("docling", "docling.document_converter", "Docling", r"pip install pdfmux\[tables]"),
        ("rapidocr", "rapidocr", "RapidOCR", r"pip install pdfmux\[ocr]"),
        ("surya-ocr", "surya.recognition", "Surya OCR", r"pip install pdfmux\[ocr-heavy]"),
        ("marker-pdf", "marker.converters.pdf", "Marker", r"pip install pdfmux\[marker]"),
        ("mistralai", "mistralai", "Mistral OCR SDK", r"pip install pdfmux\[llm-mistral]"),
        ("google-genai", "google.genai", "Gemini Flash", r"pip install pdfmux\[llm]"),
    ]

    table = Table(show_header=True, header_style="bold")
    table.add_column("Extractor", min_width=14)
    table.add_column("Status", min_width=12)
    table.add_column("Version", min_width=10)
    table.add_column("Install", min_width=28)

    for pkg_name, import_name, display_name, install_hint in checks:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "—")
            table.add_row(display_name, "[green]✓ installed[/green]", ver, "")
        except ImportError:
            table.add_row(display_name, "[dim]✗ missing[/dim]", "—", f"[dim]{install_hint}[/dim]")

    console.print(table)

    # LLM providers
    console.print()
    console.print("[bold]LLM Providers[/bold]")

    llm_table = Table(show_header=True, header_style="bold")
    llm_table.add_column("Provider", min_width=10)
    llm_table.add_column("SDK", min_width=12)
    llm_table.add_column("API Key", min_width=12)
    llm_table.add_column("Default Model", min_width=20)
    llm_table.add_column("Install", min_width=28)

    install_hints = {
        "gemini": r"pip install pdfmux\[llm]",
        "claude": r"pip install pdfmux\[llm-claude]",
        "openai": r"pip install pdfmux\[llm-openai]",
        "ollama": r"pip install pdfmux\[llm-ollama]",
    }

    try:
        from pdfmux.providers import all_provider_status

        for p in all_provider_status():
            sdk_status = "[green]✓[/green]" if p["sdk_installed"] else "[dim]✗[/dim]"
            key_status = "[green]✓[/green]" if p["has_credentials"] else "[dim]✗[/dim]"
            hint = "" if p["available"] else f"[dim]{install_hints.get(p['name'], '')}[/dim]"
            display_name = f"{p['name']} [dim](custom)[/dim]" if p.get("custom") else p["name"]
            llm_table.add_row(display_name, sdk_status, key_status, str(p["default_model"]), hint)
    except Exception:
        llm_table.add_row("(error loading providers)", "", "", "", "")

    console.print(llm_table)

    # --- Coverage by document type ---
    console.print()
    console.print("[bold]Coverage by Document Type[/bold]")

    from pdfmux.router.engine import QUALITY_ESTIMATES, RouterEngine

    engine = RouterEngine()
    available = engine._get_available_extractors()

    page_types = [
        ("digital", "Digital text"),
        ("scanned", "Scanned docs"),
        ("tables", "Tables"),
        ("graphical", "Image-heavy"),
        ("mixed", "Mixed content"),
        ("handwritten", "Handwriting"),
        ("forms", "Forms"),
    ]

    # Best possible score per type (across ALL extractors including unavailable)
    best_possible: dict[str, tuple[float, str]] = {}
    best_available: dict[str, tuple[float, str]] = {}
    for pt, _ in page_types:
        best_p = (0.0, "none")
        best_a = (0.0, "none")
        for (ext, ptype), quality in QUALITY_ESTIMATES.items():
            if ptype == pt:
                if quality > best_p[0]:
                    best_p = (quality, ext)
                if ext in available and quality > best_a[0]:
                    best_a = (quality, ext)
        best_possible[pt] = best_p
        best_available[pt] = best_a

    for pt, display_name in page_types:
        avail_score, avail_ext = best_available.get(pt, (0.0, "none"))
        best_score, best_ext = best_possible.get(pt, (0.0, "none"))

        # Build bar
        bar_width = 20
        filled = int(avail_score * bar_width)
        bar = (
            "[green]" + "█" * filled + "[/green]" + "[dim]" + "░" * (bar_width - filled) + "[/dim]"
        )

        pct = f"{avail_score:.0%}"
        info = f"({avail_ext})"

        if best_score > avail_score + 0.05 and best_ext != avail_ext:
            gap = f" [yellow]→ add {best_ext} for {best_score:.0%}[/yellow]"
        else:
            gap = ""

        console.print(f"  {display_name:<15} {bar} {pct:>4}  [dim]{info}[/dim]{gap}")

    # --- Recommendations ---
    recommendations = []
    for pt, display_name in page_types:
        avail_score, avail_ext = best_available.get(pt, (0.0, "none"))
        best_score, best_ext = best_possible.get(pt, (0.0, "none"))
        improvement = best_score - avail_score
        if improvement > 0.05 and best_ext not in available:
            recommendations.append((improvement, pt, display_name, best_ext, best_score))

    if recommendations:
        recommendations.sort(reverse=True)
        console.print()
        console.print("[bold]Recommendations[/bold]")
        for improvement, pt, display_name, ext, score in recommendations[:3]:
            hint = install_hints.get(ext, f"pip install pdfmux[{ext}]")
            console.print(
                f"  [yellow]⚡[/yellow] Add [bold]{ext}[/bold] "
                f"for +{improvement:.0%} better {display_name.lower()} extraction"
            )
            console.print(f"     [dim]{hint}[/dim]")

    # --- Readiness score ---
    if best_available:
        avg_coverage = sum(s for s, _ in best_available.values()) / len(best_available)
        readiness = int(avg_coverage * 100)
        color = "green" if readiness >= 80 else "yellow" if readiness >= 60 else "red"
        console.print()
        console.print(f"[bold]Overall readiness: [{color}]{readiness}%[/{color}][/bold]")
        if readiness < 80:
            console.print("[dim]Add 1 more provider for better coverage[/dim]")

    console.print()


@app.command()
def benchmark(
    dataset: Path | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Directory containing benchmark PDFs + ground truth (.gt.md). Default: built-in dataset.",
    ),
    extractor: str | None = typer.Option(
        None,
        "--extractor",
        "-e",
        help="Benchmark a specific extractor only (e.g. pymupdf, docling, llm).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Save results JSON to this path. Default: ~/.config/pdfmux/eval_results.json",
    ),
) -> None:
    """Benchmark all available extractors against ground truth PDFs."""
    from pdfmux.eval.runner import BenchmarkRunner

    runner = BenchmarkRunner(dataset_dir=dataset)

    datasets = runner.discover_datasets()
    if not datasets:
        console.print("[red]No benchmark datasets found.[/red]")
        console.print(
            "Place PDFs with .gt.md ground truth files in eval/datasets/ or use --dataset."
        )
        raise typer.Exit(1)

    console.print(f"\n[bold]pdfmux benchmark[/bold] — {len(datasets)} documents\n")

    extractors_list = [extractor] if extractor else None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running benchmarks...", total=None)
        results = runner.run_all(extractors=extractors_list)
        progress.update(task, completed=True)

    # Display summary
    summary = results.summary_by_type()
    for page_type, extractors_data in summary.items():
        console.print(f"\n[bold]{page_type}[/bold]")
        table = Table(show_header=True, header_style="bold")
        table.add_column("Extractor", min_width=14)
        table.add_column("Overall", min_width=10, justify="right")
        table.add_column("Text Acc", min_width=10, justify="right")
        table.add_column("Structure", min_width=10, justify="right")
        table.add_column("Table F1", min_width=10, justify="right")
        table.add_column("Halluc", min_width=10, justify="right")
        table.add_column("Latency", min_width=10, justify="right")
        table.add_column("N", min_width=5, justify="right")

        # Sort by overall score
        sorted_ext = sorted(extractors_data.items(), key=lambda x: x[1]["overall"], reverse=True)
        for ext_name, metrics in sorted_ext:
            table.add_row(
                ext_name,
                f"{metrics['overall']:.2%}",
                f"{metrics['text_accuracy']:.2%}",
                f"{metrics['structure_preservation']:.2%}",
                f"{metrics['table_f1']:.2%}" if metrics["table_f1"] > 0 else "—",
                f"{metrics['hallucination_rate']:.2%}",
                f"{metrics['avg_latency_ms']:.0f}ms",
                str(int(metrics["n_documents"])),
            )
        console.print(table)

    # Save results
    saved_path = runner.save_results(results, output)
    console.print(f"\n[dim]Results saved to {saved_path}[/dim]")
    console.print()


@app.command()
def bench(
    input_path: Path = typer.Argument(
        ...,
        help="PDF file to benchmark.",
        exists=True,
    ),
) -> None:
    """Benchmark all available extractors on a PDF."""
    from pdfmux.detect import classify
    from pdfmux.extractors.fast import FastExtractor
    from pdfmux.postprocess import clean_and_score

    classification = classify(input_path)
    console.print(f"\n[bold]{input_path.name}[/bold] — {classification.page_count} pages")
    detected_types = []
    if classification.is_digital:
        detected_types.append("digital")
    if classification.is_scanned:
        detected_types.append("scanned")
    if classification.is_mixed:
        detected_types.append("mixed")
    if classification.is_graphical:
        n = len(classification.graphical_pages)
        detected_types.append(f"[yellow]graphical ({n} image-heavy pages)[/yellow]")
    if classification.has_tables:
        detected_types.append("tables")
    console.print(f"Detected: {', '.join(detected_types)}\n")

    extractors_list = [
        "PyMuPDF",
        "Multi-pass",
        "OpenDataLoader",
        "Docling",
        "RapidOCR",
        "Surya OCR",
        "LLM Vision",
    ]

    table = Table(show_header=True, header_style="bold")
    table.add_column("Extractor", min_width=16)
    table.add_column("Time", min_width=10, justify="right")
    table.add_column("Confidence", min_width=12, justify="right")
    table.add_column("Output", min_width=10, justify="right")
    table.add_column("Status")

    for name in extractors_list:
        try:
            start = time.perf_counter()

            if name == "PyMuPDF":
                ext = FastExtractor()
                raw = ext.extract_text(input_path)
                elapsed = time.perf_counter() - start
                processed = clean_and_score(
                    raw,
                    classification.page_count,
                    extraction_limited=classification.is_graphical,
                    graphical_page_count=(
                        len(classification.graphical_pages) if classification.is_graphical else 0
                    ),
                )
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            elif name == "Multi-pass":
                result = process(
                    file_path=input_path,
                    output_format="markdown",
                    quality="standard",
                )
                elapsed = time.perf_counter() - start
                chars = len(result.text)
                conf = result.confidence
                n_ocr = len(result.ocr_pages)
                status = (
                    f"[green]✓[/green] {n_ocr} pages OCR'd"
                    if n_ocr > 0
                    else "[green]✓[/green] all pages good"
                )

            elif name == "OpenDataLoader":
                from pdfmux.extractors.opendataloader import OpenDataLoaderExtractor

                ext_o = OpenDataLoaderExtractor()
                if not ext_o.available():
                    raise ImportError("Not installed")
                raw = "\n\n---\n\n".join(p.text for p in ext_o.extract(input_path))
                elapsed = time.perf_counter() - start
                processed = clean_and_score(raw, classification.page_count)
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            elif name == "Docling":
                from pdfmux.extractors.tables import TableExtractor

                ext_t = TableExtractor()
                if not ext_t.available():
                    raise ImportError("Not installed")
                raw = "\n\n---\n\n".join(p.text for p in ext_t.extract(input_path))
                elapsed = time.perf_counter() - start
                processed = clean_and_score(raw, classification.page_count)
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            elif name == "RapidOCR":
                from pdfmux.extractors.rapid_ocr import RapidOCRExtractor

                ext_r = RapidOCRExtractor()
                if not ext_r.available():
                    raise ImportError("Not installed")
                raw = "\n\n---\n\n".join(p.text for p in ext_r.extract(input_path))
                elapsed = time.perf_counter() - start
                processed = clean_and_score(raw, classification.page_count)
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            elif name == "Surya OCR":
                from pdfmux.extractors.ocr import OCRExtractor

                ext_s = OCRExtractor()
                if not ext_s.available():
                    raise ImportError("Not installed")
                raw = "\n\n---\n\n".join(p.text for p in ext_s.extract(input_path))
                elapsed = time.perf_counter() - start
                processed = clean_and_score(raw, classification.page_count)
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            elif name == "LLM Vision":
                from pdfmux.extractors.llm import LLMExtractor

                ext_l = LLMExtractor()
                if not ext_l.available():
                    raise ImportError("Not installed")
                raw = "\n\n---\n\n".join(p.text for p in ext_l.extract(input_path))
                elapsed = time.perf_counter() - start
                processed = clean_and_score(raw, classification.page_count)
                chars = len(raw)
                conf = processed.confidence
                status = "[green]✓[/green]"

            else:
                continue

            table.add_row(
                name,
                f"{elapsed:.2f}s",
                f"{conf:.0%}",
                f"{chars:,} chars",
                status,
            )
        except ImportError:
            table.add_row(name, "—", "—", "—", "[dim]not installed[/dim]")
        except Exception as e:
            msg = str(e)[:40]
            table.add_row(name, "—", "—", "—", f"[red]✗ {msg}[/red]")

    console.print(table)
    console.print()


@app.command()
def analyze(
    input_path: Path = typer.Argument(
        ...,
        help="PDF file to analyze.",
        exists=True,
    ),
) -> None:
    """Analyze a PDF — per-page extraction breakdown with confidence scores."""
    from pdfmux.audit import audit_document
    from pdfmux.detect import classify

    classification = classify(input_path)
    audit = audit_document(input_path)

    console.print(f"\n[bold]{input_path.name}[/bold] — {classification.page_count} pages\n")

    table = Table(show_header=True, header_style="bold")
    table.add_column("Page", min_width=6, justify="right")
    table.add_column("Type", min_width=12)
    table.add_column("Quality", min_width=14)
    table.add_column("Chars", min_width=10, justify="right")

    for page_audit in audit.pages:
        page_num = page_audit.page_num + 1

        if page_audit.page_num in getattr(classification, "graphical_pages", []):
            page_type = "[yellow]graphical[/yellow]"
        elif page_audit.page_num in getattr(classification, "scanned_pages", []):
            page_type = "[cyan]scanned[/cyan]"
        else:
            page_type = "[green]digital[/green]"

        if page_audit.quality == "good":
            quality_str = "[green]good[/green] → fast extraction"
        elif page_audit.quality == "bad":
            quality_str = "[yellow]bad[/yellow] → needs OCR"
        else:
            quality_str = "[red]empty[/red] → needs OCR"

        table.add_row(
            str(page_num),
            page_type,
            quality_str,
            f"{page_audit.text_len:,}",
        )

    console.print(table)

    result = process(
        file_path=input_path,
        output_format="markdown",
        quality="standard",
    )

    console.print()

    conf = result.confidence
    if conf >= 0.8:
        conf_str = f"[green]{conf:.0%}[/green]"
    elif conf >= 0.5:
        conf_str = f"[yellow]{conf:.0%}[/yellow]"
    else:
        conf_str = f"[red]{conf:.0%}[/red]"

    console.print(f"  Confidence: {conf_str}")

    if result.ocr_pages:
        ocr_display = ", ".join(str(p + 1) for p in result.ocr_pages)
        console.print(f"  OCR pages:  {ocr_display}")

    console.print(f"  Extractor:  {result.extractor_used}")

    if result.warnings:
        console.print()
        for warning in result.warnings:
            console.print(f"  [yellow]⚠[/yellow] {rich_escape(warning)}")

    console.print()


@app.command()
def stream(
    input_path: Path = typer.Argument(
        ...,
        help="PDF file to stream-extract.",
        exists=True,
    ),
    quality: str = typer.Option(
        "standard",
        "--quality",
        "-q",
        help="Quality preset: fast (no OCR), standard (default), high.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write NDJSON to this file instead of stdout.",
    ),
) -> None:
    """Stream-extract a PDF, page-by-page, as NDJSON.

    Each line is a JSON object with ``type`` and ``data``. The first event
    is always ``classified``; the last is always ``complete``. Pipe into
    ``jq`` for live processing of large documents::

        pdfmux stream report.pdf | jq 'select(.type=="page") | .data.text'
    """
    import json as _json
    import sys

    from pdfmux.streaming import process_streaming

    out = output.open("w", encoding="utf-8") if output else None
    try:
        for ev in process_streaming(input_path, quality=quality):
            line = _json.dumps(ev.to_dict(), ensure_ascii=False)
            if out is not None:
                out.write(line)
                out.write("\n")
                out.flush()
            else:
                sys.stdout.write(line)
                sys.stdout.write("\n")
                sys.stdout.flush()
    finally:
        if out is not None:
            out.close()


@app.command()
def audit(
    against: Path = typer.Option(
        ...,
        "--against",
        "-a",
        help="Path to your existing extractor's output. CSV with columns "
        "(filename, text) or JSON object {filename: text}.",
        exists=True,
    ),
    on: Path = typer.Option(
        ...,
        "--on",
        help="Directory of PDFs to audit (those your existing extractor processed).",
        exists=True,
    ),
    output: Path = typer.Option(
        Path("./audit-report.csv"),
        "--output",
        "-o",
        help="Output CSV path. Default: ./audit-report.csv",
    ),
    quality: str = typer.Option(
        "standard",
        "--quality",
        "-q",
        help="pdfmux quality preset for the audit run.",
    ),
    overlap_threshold: float = typer.Option(
        0.70,
        "--overlap-threshold",
        help="Minimum word-set Jaccard overlap to consider extractions equivalent. "
        "Default 0.70 — anything below recommended for review.",
    ),
    confidence_threshold: float = typer.Option(
        0.50,
        "--confidence-threshold",
        help="Minimum pdfmux confidence to skip review. Default 0.50.",
    ),
) -> None:
    """Diff your current PDF extractor's output against pdfmux. Find silent failures.

    Run pdfmux on the same PDFs your existing extractor (LlamaParse / pypdf /
    Unstructured / Reducto / your own pipeline) already processed, then compute
    per-document word-set Jaccard overlap between the two. Documents with low
    overlap OR low pdfmux confidence are flagged for review — those are the
    silent failures your existing pipeline is hiding.

    Examples::

        # CSV input from your existing pipeline
        pdfmux audit --against ./my-extractor-out.csv --on ./pdfs/

        # JSON input
        pdfmux audit --against ./my-extractor-out.json --on ./pdfs/ -o audit.csv

    The output CSV has columns: filename, my_extractor_chars, pdfmux_chars,
    jaccard_overlap, pdfmux_confidence, recommendation. ``recommendation`` is
    ``review`` when overlap < --overlap-threshold OR confidence < --confidence-threshold,
    else ``ok``.
    """
    import csv as _csv
    import json as _json
    import re as _re
    import sys

    if not on.is_dir():
        console.print(f"[red]✗[/red] --on must be a directory: {on}")
        raise typer.Exit(2)

    # ---- 1. load other-extractor output ----------------------------------
    other_text: dict[str, str] = {}
    suffix = against.suffix.lower()
    if suffix == ".csv":
        with against.open(newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f)
            field_lc = {h.lower(): h for h in reader.fieldnames or []}
            fname_col = field_lc.get("filename") or field_lc.get("file") or field_lc.get("path")
            text_col = field_lc.get("text") or field_lc.get("content") or field_lc.get("output")
            if not fname_col or not text_col:
                console.print(
                    "[red]✗[/red] --against CSV must have 'filename' and 'text' columns "
                    "(or 'file/path' + 'content/output')."
                )
                raise typer.Exit(2)
            for row in reader:
                other_text[Path(row[fname_col]).name] = row[text_col] or ""
    elif suffix == ".json":
        try:
            data = _json.loads(against.read_text(encoding="utf-8"))
        except _json.JSONDecodeError as e:
            console.print(f"[red]✗[/red] --against JSON parse error: {e}")
            raise typer.Exit(2) from e
        if not isinstance(data, dict):
            console.print("[red]✗[/red] --against JSON must be an object {filename: text}.")
            raise typer.Exit(2)
        other_text = {Path(k).name: (v or "") for k, v in data.items()}
    else:
        console.print(f"[red]✗[/red] --against must be .csv or .json (got {suffix})")
        raise typer.Exit(2)

    pdfs = sorted(list(on.glob("*.pdf")) + list(on.glob("*.PDF")))
    if not pdfs:
        console.print(f"[yellow]No PDFs found in {on}[/yellow]")
        raise typer.Exit(2)

    console.print(
        f"[bold]Auditing {len(pdfs)} PDFs[/bold] against {against.name} (quality={quality})…"
    )

    # ---- 2. tokenize for Jaccard ---------------------------------------
    _word_re = _re.compile(r"[a-z0-9]+")

    def _tokens(text: str) -> set[str]:
        return set(_word_re.findall(text.lower()))

    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    # ---- 3. extract via pdfmux + diff ----------------------------------
    rows: list[dict] = []
    flagged = 0
    only_in_yours = 0  # PDF mentioned in --against but not in --on
    not_in_yours = 0  # PDF in --on directory but not in --against

    from pdfmux.pipeline import process_batch

    name_to_path = {p.name: p for p in pdfs}
    audit_paths = [p for p in pdfs if p.name in other_text]
    not_in_yours = sum(1 for p in pdfs if p.name not in other_text)
    only_in_yours = sum(1 for n in other_text if n not in name_to_path)

    if not audit_paths:
        console.print(
            "[red]✗[/red] No filename overlap between --against and --on. "
            "Check that the filenames in your CSV/JSON match the PDFs in the directory."
        )
        raise typer.Exit(2)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(f"Extracting {len(audit_paths)} PDFs via pdfmux…", total=None)
        for path, result in process_batch(audit_paths, output_format="markdown", quality=quality):
            if isinstance(result, Exception):
                rows.append(
                    {
                        "filename": path.name,
                        "my_extractor_chars": len(other_text.get(path.name, "")),
                        "pdfmux_chars": 0,
                        "jaccard_overlap": 0.0,
                        "pdfmux_confidence": 0.0,
                        "recommendation": "review",
                        "error": type(result).__name__ + ": " + str(result)[:120],
                    }
                )
                flagged += 1
                continue

            mine = other_text.get(path.name, "")
            theirs = result.text
            jacc = _jaccard(_tokens(mine), _tokens(theirs))
            conf = result.confidence
            should_review = jacc < overlap_threshold or conf < confidence_threshold
            if should_review:
                flagged += 1

            rows.append(
                {
                    "filename": path.name,
                    "my_extractor_chars": len(mine),
                    "pdfmux_chars": len(theirs),
                    "jaccard_overlap": round(jacc, 4),
                    "pdfmux_confidence": round(conf, 4),
                    "recommendation": "review" if should_review else "ok",
                    "error": "",
                }
            )

    # ---- 4. write CSV ---------------------------------------------------
    fields = [
        "filename",
        "my_extractor_chars",
        "pdfmux_chars",
        "jaccard_overlap",
        "pdfmux_confidence",
        "recommendation",
        "error",
    ]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # ---- 5. report ------------------------------------------------------
    pct = (flagged / len(rows) * 100) if rows else 0.0
    console.print()
    console.print(f"  Audited:        [bold]{len(rows)}[/bold] documents")
    if not_in_yours:
        console.print(f"  In dir but not in --against: [yellow]{not_in_yours}[/yellow]")
    if only_in_yours:
        console.print(f"  In --against but not in dir: [yellow]{only_in_yours}[/yellow]")
    console.print(f"  Flagged for review: [bold red]{flagged}[/bold red] ({pct:.1f}%)")
    console.print(f"  Output: [bold]{output}[/bold]")
    console.print()

    if flagged:
        console.print(
            "[yellow]These are documents your current extractor and pdfmux disagree on, "
            "OR pdfmux flagged as low confidence. Review the flagged rows in the CSV.[/yellow]"
        )
        sys.stderr.write(
            f"pdfmux audit: {flagged} of {len(rows)} documents flagged for review "
            f"({pct:.1f}% disagreement rate).\n"
        )
    console.print(
        "[dim]Need this signed for an auditor? pdfmux Cloud returns an Ed25519-signed "
        "manifest, verifiable offline with `pdfmux verify-manifest`: "
        "https://app.pdfmux.com/pricing[/dim]"
    )

    # Non-zero exit if anything was flagged — same convention as --strict
    if flagged > 0:
        raise typer.Exit(3)


@app.command()
def verify(
    source: Path = typer.Option(
        ...,
        "--source",
        "-s",
        help="Source PDF (the ground truth). A directory enables batch mode.",
        exists=True,
    ),
    extracted: Path | None = typer.Option(
        None,
        "--extracted",
        "-e",
        help="External extraction to certify (.json/.md/.txt). A directory in "
        "batch mode. Mutually exclusive with --engine.",
    ),
    engine: str | None = typer.Option(
        None,
        "--engine",
        help="Run this engine on the source, then certify its output "
        "(pdfmux live; reducto/mistral/llamaparse are documented stubs). "
        "Mutually exclusive with --extracted.",
    ),
    engine_name: str = typer.Option(
        "external",
        "--engine-name",
        help="Label for the engine under audit in the manifest (with --extracted).",
    ),
    fmt: str = typer.Option(
        "auto",
        "--extracted-format",
        help="Extraction format hint: auto | json | markdown | text.",
    ),
    output: Path | None = typer.Option(
        None, "-o", "--output", help="Write the certification manifest JSON here."
    ),
    report: Path | None = typer.Option(
        None, "--report", help="Write a human-readable Markdown report here."
    ),
    out_format: str = typer.Option(
        "table", "--format", "-f", help="Console output: table | json | markdown."
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit 3 unless the overall verdict is PASS (for CI gating).",
    ),
    check_numeric_literals: bool = typer.Option(
        False,
        "--check-numeric-literals",
        help="Opt-in, default off (NameetP/pdfmux#41). Adds a REVIEW finding per "
        "page for numeric literals present in the source text layer but "
        "under-represented in the page-aligned extraction — e.g. a financial "
        "figure silently dropped from one row. Presence/count only, format-"
        "normalized (thousands separators and trailing decimal zeros do not "
        "cause false positives); never attributes a value to a specific row, "
        "column, or period, and never flips an otherwise-PASS result to FAIL. "
        "No effect on output or exit code unless passed.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show INFO logs."),
    quiet: bool = typer.Option(False, "--quiet", help="Errors only."),
) -> None:
    """Certify ANY extraction engine's output against the source PDF.

    Point it at a source PDF plus an external extraction (from Reducto, Mistral
    OCR, LlamaParse, Docling, your own parser — anything) and get a certification
    manifest: per-page confidence, silent-drop detection, table/heading
    integrity, hallucination-risk, and a PASS/REVIEW/FAIL verdict.

    Examples::

        pdfmux verify --source doc.pdf --extracted reducto.json --engine-name reducto
        pdfmux verify --source doc.pdf --engine pdfmux           # call + certify
        pdfmux verify --source ./pdfs/ --extracted ./outputs/ -o report.json  # batch
        pdfmux verify --source doc.pdf --extracted out.json --check-numeric-literals

    Exit codes: 0 = ran (see verdict); 2 = usage error; 3 = --strict gate failed.
    """
    _configure_logging(verbose=verbose, quiet=quiet)

    from pdfmux.verifier import (
        verify_batch,
        verify_extraction,
        verify_with_engine,
    )

    if extracted is not None and engine is not None:
        console.print("[red]Error:[/red] pass either --extracted or --engine, not both.")
        raise typer.Exit(2)
    if extracted is None and engine is None:
        console.print("[red]Error:[/red] one of --extracted or --engine is required.")
        raise typer.Exit(2)

    # --- Batch mode: --source is a directory. ---
    if source.is_dir():
        if engine is not None:
            console.print("[red]Error:[/red] batch mode requires --extracted <dir>, not --engine.")
            raise typer.Exit(2)
        if extracted is None or not extracted.is_dir():
            console.print("[red]Error:[/red] batch mode needs --extracted to be a directory.")
            raise typer.Exit(2)

        pairs = _match_verify_pairs(source, extracted)
        if not pairs:
            console.print("[red]Error:[/red] no (PDF, extraction) pairs matched by stem.")
            raise typer.Exit(2)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task(f"Certifying {len(pairs)} documents…", total=None)
            batch = verify_batch(
                pairs,
                engine=engine_name,
                fmt=fmt,
                check_numeric_literals=check_numeric_literals,
            )

        if out_format == "json":
            console.print_json(batch.to_json())
        elif out_format == "markdown":
            console.print(batch.to_markdown())
        else:
            _render_batch_table(batch)

        if output is not None:
            output.write_text(batch.to_json(), encoding="utf-8")
            console.print(f"[dim]Manifest written to {output}[/dim]")
        if report is not None:
            report.write_text(batch.to_markdown(), encoding="utf-8")
            console.print(f"[dim]Report written to {report}[/dim]")

        failed = len(batch.docs_failed) > 0
        if strict and (failed or batch.docs_review):
            raise typer.Exit(3)
        return

    # --- Single-document mode. ---
    try:
        if engine is not None:
            manifest = verify_with_engine(
                source, engine, check_numeric_literals=check_numeric_literals
            )
        else:
            assert extracted is not None
            if not extracted.exists():
                console.print(f"[red]Error:[/red] extraction not found: {extracted}")
                raise typer.Exit(2)
            manifest = verify_extraction(
                source,
                extracted,
                engine=engine_name,
                fmt=fmt,
                check_numeric_literals=check_numeric_literals,
            )
    except NotImplementedError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(2) from exc
    except (KeyError, FileNotFoundError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(2) from exc

    if out_format == "json":
        console.print_json(manifest.to_json())
    elif out_format == "markdown":
        console.print(manifest.to_markdown())
    else:
        _render_manifest_table(manifest)

    if output is not None:
        output.write_text(manifest.to_json(), encoding="utf-8")
        console.print(f"[dim]Manifest written to {output}[/dim]")
    if report is not None:
        report.write_text(manifest.to_markdown(), encoding="utf-8")
        console.print(f"[dim]Report written to {report}[/dim]")

    if strict and manifest.verdict != "PASS":
        raise typer.Exit(3)


def _match_verify_pairs(pdf_dir: Path, ext_dir: Path) -> list[tuple[Path, Path]]:
    """Match source PDFs to extraction files by filename stem."""
    ext_by_stem: dict[str, Path] = {}
    for p in sorted(ext_dir.iterdir()):
        if p.suffix.lower() in {".json", ".md", ".markdown", ".txt"}:
            ext_by_stem.setdefault(p.stem, p)
    pairs: list[tuple[Path, Path]] = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        match = ext_by_stem.get(pdf.stem)
        if match is not None:
            pairs.append((pdf, match))
    return pairs


_VERIFY_VERDICT_STYLE = {
    "PASS": "bold green",
    "REVIEW": "bold yellow",
    "FAIL": "bold red",
    "pass": "green",
    "review": "yellow",
    "fail": "red",
    "unverifiable": "dim",
}


def _render_manifest_table(manifest) -> None:
    """Rich console rendering of a single-document certification manifest."""
    from rich.panel import Panel

    style = _VERIFY_VERDICT_STYLE.get(manifest.verdict, "white")
    console.print()
    console.print(
        Panel(
            f"[{style}]{manifest.verdict}[/{style}]  "
            f"confidence [bold]{manifest.confidence:.0%}[/bold] · "
            f"coverage [bold]{manifest.coverage:.0%}[/bold]\n"
            f"[dim]{manifest.summary}[/dim]",
            title=f"pdfmux verify — {rich_escape(manifest.source)} · engine: {rich_escape(manifest.engine)}",
            expand=False,
        )
    )

    if manifest.page_aligned:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Page", justify="right", min_width=5)
        table.add_column("Verdict", min_width=12)
        table.add_column("Conf", justify="right")
        table.add_column("Cover", justify="right")
        table.add_column("Align", justify="right")
        table.add_column("Halluc", justify="right")
        table.add_column("Src ch", justify="right")
        table.add_column("Ext ch", justify="right")
        table.add_column("Flags")
        for p in manifest.pages:
            pstyle = _VERIFY_VERDICT_STYLE.get(p.verdict, "white")
            flags = ", ".join(p.flags) if p.flags else "—"
            table.add_row(
                str(p.page_num + 1),
                f"[{pstyle}]{p.verdict}[/{pstyle}]",
                f"{p.confidence:.0%}",
                f"{p.coverage:.0%}",
                f"{p.alignment:.0%}",
                f"{p.hallucination_risk:.0%}",
                str(p.source_chars),
                str(p.extracted_chars),
                rich_escape(flags),
            )
        console.print(table)

    if manifest.silent_drops:
        drops = ", ".join(str(p) for p in manifest.silent_drops)
        console.print(
            f"[bold red]❌ {len(manifest.silent_drops)} page(s) SILENTLY DROPPED:[/bold red] {drops}"
        )
    console.print(f"[dim]signature: {manifest.signature}[/dim]")
    console.print()


def _render_batch_table(batch) -> None:
    """Rich console rendering of a batch certification — the killer report."""
    from rich.panel import Panel

    console.print()
    console.print(
        Panel(
            f"Ran [bold]{rich_escape(batch.engine)}[/bold] through pdfmux's certifier on "
            f"[bold]{batch.doc_count}[/bold] documents ({batch.total_pages} pages)\n"
            f"[bold red]❌ {batch.total_silent_drops} pages silently dropped[/bold red] · "
            f"[yellow]⚠️  {batch.total_low_confidence} low-confidence[/yellow]\n"
            f"[green]{len(batch.docs_passed)} PASS[/green] · "
            f"[yellow]{len(batch.docs_review)} REVIEW[/yellow] · "
            f"[red]{len(batch.docs_failed)} FAIL[/red]",
            title="Certification Report",
            expand=False,
        )
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("Document", min_width=16)
    table.add_column("Verdict", min_width=10)
    table.add_column("Conf", justify="right")
    table.add_column("Cover", justify="right")
    table.add_column("Silent drops", justify="right")
    table.add_column("Review", justify="right")
    table.add_column("Pages", justify="right")
    for m in batch.manifests:
        mstyle = _VERIFY_VERDICT_STYLE.get(m.verdict, "white")
        table.add_row(
            rich_escape(m.source),
            f"[{mstyle}]{m.verdict}[/{mstyle}]",
            f"{m.confidence:.0%}",
            f"{m.coverage:.0%}",
            str(len(m.silent_drops)),
            str(len(m.review_pages)),
            str(m.page_count),
        )
    console.print(table)
    if batch.errors:
        console.print(f"[red]{len(batch.errors)} document(s) errored:[/red]")
        for name, err in batch.errors:
            console.print(f"  [dim]{rich_escape(name)}: {rich_escape(err)}[/dim]")
    console.print()


@app.command()
def version() -> None:
    """Show the version."""
    console.print(f"pdfmux {__version__}")


def _maybe_print_funnel_upsell() -> None:
    """Print the OSS→cloud line on convert completion, when interactive.

    Sells the one thing this local install definitionally cannot produce: a
    third-party-verifiable signed certificate of the extraction. "A free
    dashboard" is not a reason to leave your terminal; an attestation your
    auditor can check without trusting us is.

    Suppressed when stdout is piped or PDFMUX_NO_UPSELL=1 is set, so it never
    pollutes CI logs or downstream pipes. Single line, dim styling.
    """
    import os
    import sys

    if os.environ.get("PDFMUX_NO_UPSELL") == "1":
        return
    if not sys.stdout.isatty():
        return
    console.print(
        "[dim]💡 Need to prove this extraction to someone else? pdfmux Cloud returns "
        "an Ed25519-signed manifest they verify offline — `pdfmux verify-manifest`, "
        "no account needed: https://app.pdfmux.com/pricing "
        "(PDFMUX_NO_UPSELL=1 to silence)[/dim]"
    )


def _emit_low_confidence_warning(name: str, conf: float) -> None:
    """Always emit a stderr WARNING when document confidence < 0.50.

    This runs regardless of --strict so silent low-quality batches are
    visible in CI logs. Format is intentionally machine-parseable.
    """
    if conf < 0.50:
        import sys

        sys.stderr.write(f"pdfmux WARNING: {name} confidence {conf:.2f} (below 0.50 threshold)\n")


def _convert_file(
    input_path: Path,
    output: Path | None,
    fmt: str,
    quality: str,
    confidence: bool,
    to_stdout: bool,
    *,
    schema: str | None = None,
    chunk_mode: bool = False,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    use_cache: bool = True,
    min_confidence: float = 0.0,
    strict: bool = False,
) -> None:
    """Convert a single PDF file."""
    if output is None:
        if chunk_mode:
            ext = ".chunks.json"
        else:
            ext = {"markdown": ".md", "json": ".json", "csv": ".csv", "llm": ".json"}.get(
                fmt, ".md"
            )
        output = input_path.with_suffix(ext)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(f"Converting {input_path.name}...", total=None)
        if chunk_mode:
            # Chunks are built from per-page text so each one reports its real
            # pages; --format does not apply to the .chunks.json output.
            from pdfmux.chunking import RAG_SOURCE_FORMAT

            fmt = RAG_SOURCE_FORMAT
        result = process(
            file_path=input_path,
            output_format=fmt,
            quality=quality,
            show_confidence=confidence,
            schema=schema,
            use_cache=use_cache,
        )

    # RAG chunking mode
    if chunk_mode:
        import json

        from pdfmux.chunking import chunk_result_for_rag

        chunks = chunk_result_for_rag(result, max_tokens=max_tokens, overlap_tokens=overlap_tokens)

        chunk_output = {
            "source": str(input_path),
            "total_chunks": len(chunks),
            "total_tokens": sum(c.tokens for c in chunks),
            "confidence": result.confidence,
            "chunks": [
                {
                    "index": i,
                    "title": c.title,
                    "text": c.text,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "tokens": c.tokens,
                    "confidence": c.confidence,
                }
                for i, c in enumerate(chunks)
            ],
        }

        output_text = json.dumps(chunk_output, indent=2, ensure_ascii=False)

        if to_stdout:
            import sys

            sys.stdout.write(output_text)
            sys.stdout.write("\n")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(output_text, encoding="utf-8")
            console.print(
                f"[green]✓[/green] {input_path.name} → {output.name} "
                f"({len(chunks)} chunks, ~{sum(c.tokens for c in chunks)} tokens, "
                f"max {max_tokens} tok/chunk, {overlap_tokens} overlap)"
            )
        return

    if to_stdout:
        import sys

        sys.stdout.write(result.text)
        sys.stdout.write("\n")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.text, encoding="utf-8")

        conf = result.confidence
        if conf >= 0.8:
            conf_str = f"[green]{conf:.0%} confidence[/green]"
        elif conf >= 0.5:
            conf_str = f"[yellow]{conf:.0%} confidence[/yellow]"
        else:
            conf_str = f"[red]{conf:.0%} confidence[/red]"

        ocr_info = ""
        if result.ocr_pages:
            ocr_info = f", {len(result.ocr_pages)} pages OCR'd"

        console.print(
            f"[green]✓[/green] {input_path.name} → {output.name} "
            f"({result.page_count} pages, {conf_str}{ocr_info}, "
            f"via {result.extractor_used})"
        )

    if result.warnings:
        for warning in result.warnings:
            console.print(f"  [yellow]⚠[/yellow] {rich_escape(warning)}")

    # Emit machine-parseable stderr WARNING below 0.50 (always, regardless of --strict)
    _emit_low_confidence_warning(input_path.name, result.confidence)

    # OSS → cloud funnel upsell line (TTY only, suppressed by PDFMUX_NO_UPSELL=1)
    if not to_stdout:
        _maybe_print_funnel_upsell()

    # --strict: fail the run if confidence < --min-confidence
    if strict and result.confidence < min_confidence:
        import sys

        sys.stderr.write(
            f"pdfmux ERROR: --strict gate failed — {input_path.name} confidence "
            f"{result.confidence:.2f} < --min-confidence {min_confidence:.2f}\n"
        )
        raise typer.Exit(3)


def _convert_directory(
    input_dir: Path,
    output_dir: Path | None,
    fmt: str,
    quality: str,
    confidence: bool,
    *,
    use_cache: bool = True,
    min_confidence: float = 0.0,
    strict: bool = False,
) -> None:
    """Convert all PDFs in a directory using process_batch().

    Always writes ``manifest.json`` to ``output_dir`` summarizing the batch:
    per-document confidence, extractor used, cost, and a confidence breakdown.
    """
    if output_dir is None:
        output_dir = input_dir

    pdfs = list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF"))
    if not pdfs:
        console.print(f"[yellow]No PDF files found in {input_dir}[/yellow]")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"Converting {len(pdfs)} PDFs from {input_dir}...")

    success = 0
    failed = 0
    low_confidence = 0  # confidence < min_confidence (when --strict, this triggers exit 3)
    documents: list[dict] = []  # for manifest.json
    start_time = time.time()

    for path, result_or_error in process_batch(
        pdfs,
        output_format=fmt,
        quality=quality,
        use_cache=use_cache,
    ):
        ext = {"markdown": ".md", "json": ".json", "csv": ".csv", "llm": ".json"}.get(fmt, ".md")
        out_file = output_dir / path.with_suffix(ext).name

        if isinstance(result_or_error, Exception):
            console.print(f"  [red]✗[/red] {path.name}: {result_or_error}")
            failed += 1
            documents.append(
                {
                    "path": path.name,
                    "status": "error",
                    "error": str(result_or_error),
                    "confidence": None,
                }
            )
        else:
            out_file.write_text(result_or_error.text, encoding="utf-8")
            console.print(
                f"  [green]✓[/green] {path.name} → {out_file.name} "
                f"({result_or_error.confidence:.0%})"
            )
            success += 1
            _emit_low_confidence_warning(path.name, result_or_error.confidence)
            if result_or_error.confidence < min_confidence:
                low_confidence += 1
            documents.append(
                {
                    "path": path.name,
                    "status": "ok",
                    "output": out_file.name,
                    "confidence": result_or_error.confidence,
                    "extractor": result_or_error.extractor_used,
                    "page_count": result_or_error.page_count,
                    "ocr_pages": list(result_or_error.ocr_pages),
                    "cost_usd": result_or_error.total_cost_usd,
                    "warnings": list(result_or_error.warnings),
                }
            )

    duration = time.time() - start_time

    # Build manifest.json — the missing primary output of any batch run.
    confidence_values = [
        d["confidence"]
        for d in documents
        if d.get("status") == "ok" and d.get("confidence") is not None
    ]

    def _bucket(threshold: float) -> int:
        return sum(1 for c in confidence_values if c >= threshold)

    manifest = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "format": fmt,
        "quality": quality,
        "duration_seconds": round(duration, 2),
        "summary": {
            "total": len(pdfs),
            "processed": success,
            "failed": failed,
            "low_confidence": low_confidence,
            "min_confidence_threshold": min_confidence,
            "strict": strict,
            "confidence_breakdown": {
                "high_ge_0.80": _bucket(0.80),
                "medium_0.50_to_0.80": _bucket(0.50) - _bucket(0.80),
                "low_lt_0.50": len(confidence_values) - _bucket(0.50),
            },
            "total_cost_usd": round(
                sum(d.get("cost_usd", 0.0) for d in documents if d.get("status") == "ok"), 6
            ),
        },
        "documents": documents,
    }
    import json

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_line = f"\nDone: {success} converted, {failed} failed"
    if low_confidence:
        summary_line += f", {low_confidence} below --min-confidence {min_confidence:.2f}"
    summary_line += f" → {manifest_path.name}"
    console.print(summary_line)

    # OSS → cloud funnel upsell line (TTY only)
    _maybe_print_funnel_upsell()

    # --strict: fail the run if any document fell below --min-confidence
    if strict and low_confidence > 0:
        import sys

        sys.stderr.write(
            f"pdfmux ERROR: --strict gate failed — {low_confidence} of {success} "
            f"documents below --min-confidence {min_confidence:.2f}. "
            f"See {manifest_path} for the per-document list.\n"
        )
        raise typer.Exit(3)


# ---------------------------------------------------------------------------
# Profiles subcommands
# ---------------------------------------------------------------------------


@profiles_app.command("list")
def profiles_list_cmd() -> None:
    """List all available profiles (built-in + user)."""
    from pdfmux.profiles import list_profiles, load_profile

    rows = list_profiles()
    if not rows:
        console.print("[dim]No profiles found.[/dim]")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Profile", min_width=12)
    table.add_column("Source", min_width=8)
    table.add_column("Highlights", min_width=40)

    for name, source in rows:
        try:
            settings = load_profile(name)
        except KeyError:
            settings = {}
        highlights = ", ".join(
            f"{k}={v}" for k, v in sorted(settings.items()) if v not in (None, False)
        )
        if not highlights:
            highlights = "[dim](empty)[/dim]"
        src_color = "green" if source == "user" else "cyan"
        table.add_row(name, f"[{src_color}]{source}[/{src_color}]", highlights)

    console.print(table)


@profiles_app.command("show")
def profiles_show_cmd(
    name: str = typer.Argument(..., help="Profile name to show."),
) -> None:
    """Show the settings for a single profile."""
    from pdfmux.profiles import load_profile

    try:
        settings = load_profile(name)
    except KeyError:
        console.print(f"[red]Profile '{name}' not found.[/red]")
        raise typer.Exit(2)

    console.print(f"\n[bold]{name}[/bold]")
    if not settings:
        console.print("[dim](no settings)[/dim]")
        return
    table = Table(show_header=True, header_style="bold")
    table.add_column("Setting", min_width=14)
    table.add_column("Value", min_width=20)
    for k, v in sorted(settings.items()):
        table.add_row(k, str(v))
    console.print(table)


@profiles_app.command("save")
def profiles_save_cmd(
    name: str = typer.Argument(..., help="Profile name to save."),
    quality: str | None = typer.Option(None, "--quality", "-q"),
    format: str | None = typer.Option(None, "--format", "-f"),
    mode: str | None = typer.Option(None, "--mode", "-m"),
    schema: str | None = typer.Option(None, "--schema", "-s"),
    chunk: bool = typer.Option(False, "--chunk"),
    max_tokens: int | None = typer.Option(None, "--max-tokens"),
    overlap: int | None = typer.Option(None, "--overlap"),
    confidence: bool = typer.Option(False, "--confidence"),
    llm_provider: str | None = typer.Option(None, "--llm-provider"),
    llm_model: str | None = typer.Option(None, "--llm-model"),
    budget: float | None = typer.Option(None, "--budget"),
) -> None:
    """Save a new profile with the supplied flags."""
    from pdfmux.profiles import save_profile

    settings: dict[str, object] = {
        "quality": quality,
        "format": format,
        "mode": mode,
        "schema": schema,
        "chunk": True if chunk else None,
        "max_tokens": max_tokens,
        "overlap": overlap,
        "confidence": True if confidence else None,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "budget": budget,
    }
    cleaned = {k: v for k, v in settings.items() if v is not None}
    if not cleaned:
        console.print("[yellow]No settings supplied — refusing to save an empty profile.[/yellow]")
        raise typer.Exit(2)

    try:
        path = save_profile(name, cleaned)
    except (ValueError, RuntimeError) as e:
        console.print(f"[red]Failed to save profile:[/red] {e}")
        raise typer.Exit(1)

    console.print(f"[green]✓[/green] Saved profile '[bold]{name}[/bold]' → {path}")


@profiles_app.command("delete")
def profiles_delete_cmd(
    name: str = typer.Argument(..., help="Profile name to delete."),
) -> None:
    """Delete a user profile (built-ins cannot be deleted)."""
    from pdfmux.profiles import delete_profile

    try:
        deleted = delete_profile(name)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2)

    if deleted:
        console.print(f"[green]✓[/green] Deleted profile '{name}'")
    else:
        console.print(f"[yellow]Profile '{name}' not found.[/yellow]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Watch mode
# ---------------------------------------------------------------------------


@app.command()
def watch(
    directory: Path = typer.Argument(
        ...,
        help="Directory to watch for new PDFs.",
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Profile to apply when processing each file.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Directory to write outputs to. Defaults to the watched directory.",
    ),
    quality: str = typer.Option("standard", "--quality", "-q"),
    format: str = typer.Option("markdown", "--format", "-f"),
    mode: str | None = typer.Option(None, "--mode", "-m"),
    schema: str | None = typer.Option(None, "--schema", "-s"),
    chunk: bool = typer.Option(False, "--chunk"),
    max_tokens: int = typer.Option(500, "--max-tokens"),
    overlap: int = typer.Option(50, "--overlap"),
    process_existing: bool = typer.Option(
        False,
        "--process-existing",
        help="Also process PDFs that already exist in the directory at startup.",
    ),
) -> None:
    """Watch a directory and auto-process new PDFs as they appear.

    Press Ctrl+C to stop. A summary of processed/failed files is printed on exit.
    """
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        console.print(
            "[red]Watch mode requires the 'watchdog' package.[/red]\n"
            'Install with: [bold]pip install "pdfmux[watch]"[/bold]'
        )
        raise typer.Exit(1)

    if profile:
        from pdfmux.profiles import apply_profile_defaults

        explicit = {
            "quality": quality if quality != "standard" else None,
            "format": format if format != "markdown" else None,
            "mode": mode,
            "schema": schema,
            "chunk": True if chunk else None,
            "max_tokens": max_tokens if max_tokens != 500 else None,
            "overlap": overlap if overlap != 50 else None,
        }
        try:
            merged = apply_profile_defaults(profile, explicit)
        except KeyError:
            console.print(f"[red]Profile '{profile}' not found.[/red]")
            raise typer.Exit(2)
        quality = str(merged.get("quality") or quality)
        format = str(merged.get("format") or format)
        if merged.get("mode") is not None:
            mode = str(merged["mode"])
        if merged.get("schema") is not None:
            schema = str(merged["schema"])
        chunk = bool(merged.get("chunk")) or chunk
        max_tokens = int(merged.get("max_tokens") or max_tokens)
        overlap = int(merged.get("overlap") or overlap)

    if mode:
        os.environ["PDFMUX_MODE"] = mode

    out_dir = output_dir or directory
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"processed": 0, "failed": 0}

    def _process_pdf(pdf_path: Path) -> None:
        try:
            console.print(f"[dim]→ processing {pdf_path.name}...[/dim]")
            effective_format = format
            if schema and format == "markdown":
                effective_format = "json"
            if chunk:
                # Chunks are built from per-page text (real page ranges).
                from pdfmux.chunking import RAG_SOURCE_FORMAT

                effective_format = RAG_SOURCE_FORMAT

            from pdfmux.pipeline import process

            result = process(
                file_path=pdf_path,
                output_format=effective_format,
                quality=quality,
                schema=schema,
            )

            if chunk:
                import json

                from pdfmux.chunking import chunk_result_for_rag

                chunks = chunk_result_for_rag(result, max_tokens=max_tokens, overlap_tokens=overlap)
                payload = {
                    "source": str(pdf_path),
                    "total_chunks": len(chunks),
                    "confidence": result.confidence,
                    "chunks": [
                        {
                            "index": i,
                            "title": c.title,
                            "text": c.text,
                            "page_start": c.page_start,
                            "page_end": c.page_end,
                            "tokens": c.tokens,
                            "confidence": c.confidence,
                        }
                        for i, c in enumerate(chunks)
                    ],
                }
                out_file = out_dir / f"{pdf_path.stem}.chunks.json"
                out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            else:
                ext = {"markdown": ".md", "json": ".json", "csv": ".csv", "llm": ".json"}.get(
                    effective_format, ".md"
                )
                out_file = out_dir / f"{pdf_path.stem}{ext}"
                out_file.write_text(result.text, encoding="utf-8")

            console.print(
                f"[green]✓[/green] {pdf_path.name} → {out_file.name} ({result.confidence:.0%})"
            )
            counts["processed"] += 1
        except Exception as e:
            console.print(f"[red]✗[/red] {pdf_path.name}: {e}")
            counts["failed"] += 1

    class PdfEventHandler(FileSystemEventHandler):
        def on_created(self, event: object) -> None:
            src_path = getattr(event, "src_path", None)
            is_dir = getattr(event, "is_directory", False)
            if is_dir or not src_path:
                return
            p = Path(str(src_path))
            if p.suffix.lower() != ".pdf":
                return
            time.sleep(0.5)
            if p.exists():
                _process_pdf(p)

    if process_existing:
        existing = sorted(directory.glob("*.pdf")) + sorted(directory.glob("*.PDF"))
        if existing:
            console.print(f"[dim]Processing {len(existing)} existing PDFs...[/dim]")
            for p in existing:
                _process_pdf(p)

    observer = Observer()
    handler = PdfEventHandler()
    observer.schedule(handler, str(directory), recursive=False)
    observer.start()

    console.print(f"[bold]Watching[/bold] {directory} — press [bold]Ctrl+C[/bold] to stop")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping...[/dim]")
    finally:
        observer.stop()
        observer.join()

    console.print(
        f"\nDone: [green]{counts['processed']} processed[/green], "
        f"[red]{counts['failed']} failed[/red]"
    )


# ---------------------------------------------------------------------------
# Estimate command
# ---------------------------------------------------------------------------


@app.command()
def estimate(
    input_path: Path = typer.Argument(
        ...,
        help="PDF file to estimate cost for.",
        exists=True,
    ),
    mode: str = typer.Option(
        "balanced",
        "--mode",
        "-m",
        help="Routing strategy: economy / balanced / premium.",
    ),
) -> None:
    """Estimate extraction cost across all available LLM providers.

    Classifies the PDF (cheap), then for each provider/model shows the
    expected cost given the chosen routing strategy.
    """
    from pdfmux.detect import classify
    from pdfmux.providers import discover_all_providers
    from pdfmux.router.engine import RouterEngine
    from pdfmux.router.strategies import Strategy

    classification = classify(input_path)
    n_pages = classification.page_count

    page_types: list[str] = []
    for i in range(n_pages):
        if i in classification.scanned_pages:
            page_types.append("scanned")
        elif i in classification.graphical_pages:
            page_types.append("graphical")
        elif classification.has_tables:
            page_types.append("tables")
        else:
            page_types.append("digital")

    try:
        strategy = Strategy(mode)
    except ValueError:
        console.print(f"[red]Invalid mode '{mode}'. Use economy/balanced/premium.[/red]")
        raise typer.Exit(2)

    engine = RouterEngine()
    base_estimate = engine.estimate_document_cost(page_types, strategy)

    console.print(f"\n[bold]{input_path.name}[/bold] — {n_pages} pages, mode=[bold]{mode}[/bold]\n")

    llm_pages = 0
    for pt in page_types:
        decision = engine.select(pt, strategy)
        if decision.extractor == "llm":
            llm_pages += 1

    table = Table(show_header=True, header_style="bold")
    table.add_column("Provider", min_width=10)
    table.add_column("Model", min_width=24)
    table.add_column("Per page", min_width=10, justify="right")
    table.add_column(f"Total ({llm_pages} LLM pages)", min_width=18, justify="right")
    table.add_column("Available", min_width=10)

    providers = discover_all_providers()
    if not providers:
        console.print("[yellow]No LLM providers discovered.[/yellow]")
    else:
        for name, provider in sorted(providers.items()):
            available = provider.available()
            avail_str = "[green]✓[/green]" if available else "[dim]—[/dim]"
            for model_info in provider.supported_models() or []:
                cost = provider.estimate_cost(image_bytes_count=200_000)
                per_page = cost.cost_usd
                total = per_page * llm_pages
                table.add_row(
                    name,
                    model_info.id,
                    f"${per_page:.4f}",
                    f"${total:.4f}",
                    avail_str,
                )

    console.print(table)
    console.print(f"\n[dim]Router-estimated total (current mode): ${base_estimate:.4f}[/dim]\n")


# ---------------------------------------------------------------------------
# Diff command
# ---------------------------------------------------------------------------


@app.command()
def diff(
    file1: Path = typer.Argument(..., help="First PDF.", exists=True),
    file2: Path = typer.Argument(..., help="Second PDF.", exists=True),
    output_format: str = typer.Option(
        "table",
        "--format",
        "-f",
        help="Output format: table (default) or unified.",
    ),
) -> None:
    """Extract two PDFs and report a structural diff.

    Compares page count, total chars, headings, table count, and confidence
    so you can spot regressions or differences between document versions.
    """
    from pdfmux.pipeline import process

    def _summary(path: Path) -> dict[str, object]:
        result = process(file_path=path, output_format="markdown", quality="standard")
        text = result.text
        lines = text.splitlines()
        headings = [
            line.strip()
            for line in lines
            if line.strip().startswith("#") and not line.strip().startswith("#!")
        ]
        tables = sum(
            1
            for line in lines
            if line.strip().startswith("|---") or line.strip().startswith("| ---")
        )
        return {
            "path": path,
            "page_count": result.page_count,
            "total_chars": len(text),
            "headings": headings,
            "tables": tables,
            "text": text,
            "confidence": result.confidence,
            "extractor": result.extractor_used,
        }

    s1 = _summary(file1)
    s2 = _summary(file2)

    if output_format == "unified":
        import difflib

        diff_lines = list(
            difflib.unified_diff(
                str(s1["text"]).splitlines(keepends=True),
                str(s2["text"]).splitlines(keepends=True),
                fromfile=str(file1),
                tofile=str(file2),
                n=3,
            )
        )
        if not diff_lines:
            console.print("[green]Files are identical at the text level.[/green]")
        else:
            console.print("".join(diff_lines))
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Metric", min_width=18)
    table.add_column(file1.name, min_width=20)
    table.add_column(file2.name, min_width=20)
    table.add_column("Δ", min_width=10)

    def _delta(a: int, b: int) -> str:
        d = b - a
        if d == 0:
            return "[dim]0[/dim]"
        sign = "+" if d > 0 else ""
        return f"[yellow]{sign}{d}[/yellow]"

    h1_list = s1["headings"]
    h2_list = s2["headings"]
    assert isinstance(h1_list, list) and isinstance(h2_list, list)

    table.add_row(
        "Page count",
        str(s1["page_count"]),
        str(s2["page_count"]),
        _delta(int(s1["page_count"]), int(s2["page_count"])),  # type: ignore[arg-type]
    )
    table.add_row(
        "Total chars",
        f"{int(s1['total_chars']):,}",
        f"{int(s2['total_chars']):,}",
        _delta(int(s1["total_chars"]), int(s2["total_chars"])),  # type: ignore[arg-type]
    )
    table.add_row(
        "Headings",
        str(len(h1_list)),
        str(len(h2_list)),
        _delta(len(h1_list), len(h2_list)),
    )
    table.add_row(
        "Table rows",
        str(s1["tables"]),
        str(s2["tables"]),
        _delta(int(s1["tables"]), int(s2["tables"])),  # type: ignore[arg-type]
    )
    table.add_row(
        "Confidence",
        f"{float(s1['confidence']):.0%}",
        f"{float(s2['confidence']):.0%}",
        "",
    )
    table.add_row("Extractor", str(s1["extractor"]), str(s2["extractor"]), "")

    console.print(f"\n[bold]Diff:[/bold] {file1.name} vs {file2.name}\n")
    console.print(table)

    h1 = set(h1_list)
    h2 = set(h2_list)
    only1 = sorted(h1 - h2)
    only2 = sorted(h2 - h1)
    if only1 or only2:
        console.print()
        console.print("[bold]Heading differences[/bold]")
        for h in only1:
            console.print(f"  [red]- {h}[/red]")
        for h in only2:
            console.print(f"  [green]+ {h}[/green]")
    else:
        console.print("\n[dim]Same headings on both files.[/dim]")
    console.print()


@app.command(name="verify-manifest")
def verify_manifest(
    manifest_file: Path = typer.Argument(
        ...,
        help="Signed manifest to verify: a GET /v1/jobs/{id} response "
        '({"manifest": {...}, "signature": "..."}) or a bare manifest object '
        "(pass the signature with --signature). Use '-' to read from stdin.",
    ),
    pubkey: Path | None = typer.Option(
        None,
        "--pubkey",
        "-k",
        help="Path to the pdfmux public key (PEM). Offline verification — no "
        "network. Fetch it once from the /.well-known URL and cache it.",
    ),
    online: bool = typer.Option(
        False,
        "--online",
        "-o",
        help="Fetch the public key over the network instead of using --pubkey "
        f"(default source: {_PUBKEY_URL}). Offline is the default and the point.",
    ),
    pubkey_url: str = typer.Option(
        _PUBKEY_URL,
        "--pubkey-url",
        help="URL to fetch the public key from when --online is set.",
    ),
    signature: str | None = typer.Option(
        None,
        "--signature",
        "-s",
        help="Base64 signature, if it isn't already in the manifest file.",
    ),
    out_format: str = typer.Option("text", "--format", "-f", help="Output: text | json."),
) -> None:
    """Verify a pdfmux Cloud signed manifest OFFLINE — no account, no API call.

    Every paid (Verified / Verified Pro) extraction ships an Ed25519 signature
    over its manifest. pdfmux signs with a private key it never discloses; you
    verify with the published public key. If verification passes, the manifest is
    byte-for-byte what pdfmux signed — alter any field (a page count, a filename,
    the extracted text, the tier) and it fails.

    Generating a signed manifest is the paid product; verifying one is free and
    open — that asymmetry is the point.

    Examples::

        pdfmux verify-manifest job.json --pubkey pdfmux.pem
        curl .../v1/jobs/ID | pdfmux verify-manifest - --pubkey-url
        pdfmux verify-manifest manifest.json -s "<b64sig>" -k key.pem --format json

    Exit codes: 0 = valid signed manifest; 4 = invalid/unsigned; 2 = usage error.
    """
    import json as _json
    import sys

    from pdfmux.manifest_verify import (
        ManifestVerificationError,
        VerifyResult,
        fetch_public_key,
        verify_payload,
    )

    # --- load the manifest payload ---
    try:
        raw = sys.stdin.read() if str(manifest_file) == "-" else manifest_file.read_text()
        payload = _json.loads(raw)
    except FileNotFoundError:
        console.print(f"[red]Manifest file not found:[/red] {rich_escape(str(manifest_file))}")
        raise typer.Exit(2)
    except _json.JSONDecodeError as exc:
        console.print(f"[red]Manifest is not valid JSON:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(2)
    if not isinstance(payload, dict):
        console.print("[red]Manifest must be a JSON object.[/red]")
        raise typer.Exit(2)

    # --- resolve the public key ---
    if pubkey is not None and online:
        console.print("[red]Pass only one of --pubkey / --online.[/red]")
        raise typer.Exit(2)
    try:
        if pubkey is not None:
            pubkey_pem = pubkey.read_text()
        elif online:
            pubkey_pem = fetch_public_key(pubkey_url)
        else:
            console.print(
                "[red]No public key.[/red] Pass --pubkey <file.pem> (offline, "
                "preferred) or --online to fetch it. Get the key once from\n"
                f"  {_PUBKEY_URL}"
            )
            raise typer.Exit(2)
    except FileNotFoundError:
        console.print(f"[red]Public key file not found:[/red] {rich_escape(str(pubkey))}")
        raise typer.Exit(2)
    except ManifestVerificationError as exc:
        console.print(f"[red]Could not fetch/parse public key:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(2)

    # --- verify ---
    try:
        result: VerifyResult = verify_payload(payload, pubkey_pem, signature_override=signature)
    except ManifestVerificationError as exc:
        console.print(f"[red]Verification error:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(2)

    if out_format == "json":
        # Plain stdout (not rich) so the JSON is machine-parseable — no ANSI,
        # no syntax highlighting, no reflow.
        typer.echo(
            _json.dumps(
                {
                    "valid": result.valid,
                    "signed": result.signed,
                    "tier": result.tier,
                    "verified": result.verified_flag,
                    "reason": result.reason,
                },
                indent=2,
            )
        )
    elif result.valid:
        console.print("[bold green]✓ VERIFIED[/bold green] — signature is valid.")
        console.print(f"  tier: [bold]{rich_escape(str(result.tier))}[/bold]  ·  {result.reason}")
    elif not result.signed:
        console.print("[yellow]○ UNSIGNED[/yellow] — nothing to verify.")
        console.print(f"  {result.reason}")
    else:
        console.print("[bold red]✗ INVALID[/bold red] — verification FAILED.")
        console.print(f"  {result.reason}")

    if not result.valid:
        raise typer.Exit(4)


# ---------------------------------------------------------------------------
# pdfmux review — OCR review flags as tracked work
# ---------------------------------------------------------------------------


def _review_pdfs(targets: list[Path], recursive: bool) -> list[Path]:
    found: list[Path] = []
    for t in targets:
        if t.is_dir():
            it = t.rglob("*") if recursive else t.glob("*")
            found.extend(p for p in it if p.is_file() and p.suffix.lower() == ".pdf")
        elif t.is_file() and t.suffix.lower() == ".pdf":
            found.append(t)
        else:
            console.print(f"[yellow]Skipping {rich_escape(str(t))}: not a PDF or folder[/yellow]")
    return sorted(set(found))


def _load_manifest_or_exit(path: Path) -> dict:
    from pdfmux.review_manifest import ManifestError, load

    try:
        return load(path)
    except ManifestError as e:
        console.print(f"[red]{rich_escape(str(e))}[/red]")
        raise typer.Exit(2) from None


@review_app.command("scan")
def review_scan(
    targets: list[Path] = typer.Argument(..., help="PDF files and/or folders."),
    manifest: Path | None = typer.Option(
        None, "--manifest", "-m", help="Manifest file (default: <folder>/.pdfmux-review.json)."
    ),
    quality: str = typer.Option("standard", "--quality", "-q", help="fast | standard | high"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Recurse folders."),
    show: int = typer.Option(20, "--show", help="Flags to list per document (0 = none)."),
) -> None:
    """Convert PDFs and record their review flags; report only new and open ones."""
    from pdfmux.review_manifest import default_manifest_path, file_sha256, record_run, save

    pdfs = _review_pdfs(targets, recursive)
    if not pdfs:
        console.print("[yellow]No PDFs found.[/yellow]")
        raise typer.Exit(1)
    mpath = manifest or default_manifest_path(targets)
    data = _load_manifest_or_exit(mpath)

    table = Table(title=f"Review flags — {len(pdfs)} PDF(s)")
    for col in ("document", "new", "open", "reopened", "resolved", "gone"):
        table.add_column(col, justify="left" if col == "document" else "right")
    totals = {"new": 0, "open": 0, "reopened": 0, "failed": 0}
    listings = []
    for pdf in pdfs:
        try:
            sha = file_sha256(pdf)
            result = process(pdf, output_format="json", quality=quality)
        except Exception as e:  # one bad file must not stop the folder
            totals["failed"] += 1
            console.print(f"[red]✗ {rich_escape(str(pdf))}: {rich_escape(str(e))}[/red]")
            continue
        summary = record_run(
            data,
            sha256=sha,
            document=str(pdf),
            flags=getattr(result, "review_flags", []) or [],
            pdfmux_version=__version__,
        )
        totals["new"] += len(summary.new)
        totals["open"] += len(summary.still_open)
        totals["reopened"] += len(summary.reopened)
        table.add_row(
            rich_escape(str(pdf)),
            str(len(summary.new)),
            str(len(summary.still_open)),
            str(len(summary.reopened)),
            str(summary.resolved_skipped),
            str(len(summary.gone)),
        )
        if summary.to_review and show:
            listings.append(summary)
        save(mpath, data)  # after every file: an interrupted folder run keeps its progress

    console.print(table)
    for summary in listings:
        console.print(f"\n[bold]{rich_escape(summary.document)}[/bold]")
        for f in summary.to_review[:show]:
            tag = "new" if f in summary.new else "reopened" if f in summary.reopened else "open"
            console.print(
                f"  [{tag}] {f.get('id')}  p{f.get('page')}  {f.get('kind')}: "
                f"{rich_escape(str(f.get('reason', '')))}"
            )
        hidden = len(summary.to_review) - show
        if hidden > 0:
            console.print(f"  … {hidden} more (pdfmux review export)")
    console.print(
        f"\n{totals['new']} new, {totals['reopened']} reopened, {totals['open']} still open. "
        f"Manifest: {rich_escape(str(mpath))}"
    )
    console.print("[dim]Flags rank what to check first; an unflagged line is not verified.[/dim]")
    if totals["failed"]:
        raise typer.Exit(1)


@review_app.command("resolve")
def review_resolve(
    ids: list[str] = typer.Argument(..., help="Flag ids (or unique prefixes of 6+ chars)."),
    manifest: Path = typer.Option(
        Path(".pdfmux-review.json"), "--manifest", "-m", help="Manifest file or its folder."
    ),
    note: str | None = typer.Option(None, "--note", help="Why it was cleared."),
    reopen: bool = typer.Option(False, "--reopen", help="Set the flags back to open."),
) -> None:
    """Mark flags as checked, so later scans stop reporting them."""
    from pdfmux.review_manifest import MANIFEST_NAME, save, set_state

    mpath = manifest / MANIFEST_NAME if manifest.is_dir() else manifest
    if not mpath.exists():
        console.print(f"[red]No review manifest at {rich_escape(str(mpath))}[/red]")
        raise typer.Exit(2)
    data = _load_manifest_or_exit(mpath)
    changed, unknown = set_state(data, ids, "open" if reopen else "resolved", note=note)
    if changed:
        save(mpath, data)
    verb = "Reopened" if reopen else "Resolved"
    console.print(f"{verb} {len(changed)} flag(s).")
    for u in unknown:
        console.print(f"[yellow]Unknown flag id: {rich_escape(u)}[/yellow]")
    if unknown:
        raise typer.Exit(1)


@review_app.command("export")
def review_export(
    manifest: Path = typer.Argument(
        Path("."), help="Manifest file, or the folder holding .pdfmux-review.json."
    ),
    fmt: str = typer.Option("csv", "--format", "-f", help="csv | json"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write here (default: stdout)."
    ),
    state: str = typer.Option("open", "--state", help="open | resolved | gone | all"),
) -> None:
    """Export review flags as a spreadsheet-ready file, worst documents first."""
    from pdfmux.review_manifest import MANIFEST_NAME, STATES, rows, to_csv, to_json

    mpath = manifest / MANIFEST_NAME if manifest.is_dir() else manifest
    if not mpath.exists():
        console.print(
            f"[red]No review manifest at {rich_escape(str(mpath))}. "
            "Run `pdfmux review scan` first.[/red]"
        )
        raise typer.Exit(2)
    if fmt not in ("csv", "json"):
        console.print("[red]--format must be csv or json[/red]")
        raise typer.Exit(2)
    if state != "all" and state not in STATES:
        console.print(f"[red]--state must be one of {', '.join(STATES)} or all[/red]")
        raise typer.Exit(2)
    data = _load_manifest_or_exit(mpath)
    selected = rows(data, STATES if state == "all" else (state,))
    text = to_csv(selected) if fmt == "csv" else to_json(selected)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"Wrote {len(selected)} flag(s) to {rich_escape(str(output))}")
    else:
        typer.echo(text, nl=False)


if __name__ == "__main__":
    app()
