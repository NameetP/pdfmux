# pdfmux

[![CI](https://github.com/NameetP/pdfmux/actions/workflows/ci.yml/badge.svg)](https://github.com/NameetP/pdfmux/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pdfmux)](https://pypi.org/project/pdfmux/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/pdfmux)](https://pypi.org/project/pdfmux/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://img.shields.io/pypi/dm/pdfmux)](https://pypi.org/project/pdfmux/)

**Self-healing PDF extraction that flags the pages it can't read instead of dropping them — and now certifies any extractor's output for silent drops.** Open-source LlamaParse alternative for RAG pipelines, MCP server for Claude Desktop, LangChain + LlamaIndex loaders.

> pdfmux extracts PDFs and checks its own work — and now certifies any extractor's, telling you which pages it silently dropped. Free, MIT. Patent-pending method. `pip install pdfmux`.

**Two jobs, one tool:**

- **Self-healing extraction.** The only PDF extractor that audits its own output. Catches blank pages, scrambled columns, broken tables — re-extracts them with a stronger backend, and flags what it still can't read instead of silently dropping it. So your LLM gets clean data, not silent garbage. Routes each page to the best of 7 built-in extraction backends + BYOK LLM fallback (Gemini / Gemma 3 / Claude / OpenAI / Ollama). One CLI. One API. Zero config.
- **[Certify Anything](#certify-anything) — new in v1.8.1.** `pdfmux verify` audits *any* extraction engine's output against the source PDF — Reducto, Mistral OCR, LlamaParse, Docling, your in-house parser — and tells you which pages it silently dropped. Free, MIT, patent-clean.

<p align="center">
  <img src="demo.svg" alt="pdfmux terminal demo" width="700" />
</p>

```
PDF ──> pdfmux router ──> best extractor per page ──> audit ──> re-extract failures ──> Markdown / JSON / chunks
            |
            ├─ PyMuPDF         (digital text, 0.01s/page)
            ├─ OpenDataLoader  (complex layouts, 0.05s/page)
            ├─ RapidOCR        (scanned pages, CPU-only)
            ├─ Docling         (tables, 97.9% TEDS)
            ├─ Surya           (heavy OCR fallback)
            ├─ Marker          (academic papers, neural)
            ├─ Mistral OCR     ($0.002/page, 96.6% tables)
            └─ YOUR LLM        (Gemini / Gemma 3 / Claude / OpenAI / Ollama, or any OpenAI-compatible API via YAML)

Optional, not auto-routed:
            Awazira.PDF        (digital text without PyMuPDF; call it with get_extractor("awazira"))
```

## Install

```bash
pip install pdfmux
```

That handles digital PDFs. **For any real-world batch, install `pdfmux[ocr]` too** — almost every directory of PDFs has at least one scan, and without OCR those pages return empty text:

```bash
pip install "pdfmux[ocr]"             # ⭐ recommended — RapidOCR for scanned pages (~200MB, CPU)
```

Other backends, by document type:

```bash
pip install "pdfmux[tables]"          # Docling — table-heavy docs (~500MB)
pip install "pdfmux[opendataloader]"  # OpenDataLoader — complex layouts (Java 11+)
pip install "pdfmux[marker]"          # Marker — neural extraction for academic papers
pip install "pdfmux[ocr-heavy]"       # Surya — heavy OCR fallback
pip install "pdfmux[awazira]"         # Awazira.PDF — digital text without PyMuPDF (registered, not auto-routed)
pip install "pdfmux[llm]"             # Gemini fallback (default LLM, gemini-2.5-flash)
pip install "pdfmux[llm-claude]"      # Claude (default claude-sonnet-5)
pip install "pdfmux[llm-openai]"      # OpenAI (default gpt-6-luna) — also the SDK the Gemma provider uses
pip install "pdfmux[llm-ollama]"      # Ollama (any local model)
pip install "pdfmux[llm-mistral]"     # Mistral OCR API ($0.002/page)
pip install "pdfmux[llm-all]"         # all LLM providers (incl. Gemma via Gemini key)
pip install "pdfmux[serve]"           # `pdfmux serve` MCP server
pip install "pdfmux[watch]"           # `pdfmux watch <dir>` auto-convert on change
pip install "pdfmux[all]"             # everything
```

Requires Python 3.11+.

## Quick Start

### CLI

```bash
# zero config — just works
pdfmux convert invoice.pdf
# invoice.pdf -> invoice.md (2 pages, 95% confidence, via pymupdf4llm)

# RAG-ready chunks with token limits
pdfmux convert report.pdf --chunk --max-tokens 500

# cost-aware extraction with budget cap
pdfmux convert report.pdf --mode economy --budget 0.50

# schema-guided structured extraction (5 built-in presets)
pdfmux convert invoice.pdf --schema invoice

# BYOK any LLM for hardest pages
pdfmux convert scan.pdf --llm-provider claude

# use a built-in or saved profile (invoices, receipts, papers, contracts, bulk-rag)
pdfmux convert invoice.pdf --profile invoices

# predict cost before running anything (per provider and model)
pdfmux estimate big-report.pdf --mode premium

# stream pages as NDJSON as they finish (great for long documents)
pdfmux stream report.pdf --quality high

# auto-convert any new PDFs that land in a folder
pdfmux watch ./inbox/ -o ./output/

# extract two PDFs and compare them (pages, chars, headings, table rows, confidence)
pdfmux diff old.pdf new.pdf

# batch a directory — writes manifest.json with per-doc confidence
pdfmux convert ./docs/ -o ./output/

# CI mode: fail the run if any document is below 0.20 confidence
pdfmux convert ./docs/ -o ./output/ --strict --min-confidence 0.20

# track OCR review flags across a folder; re-runs report only new and open flags
pdfmux review scan ./archive/

# pre-flight a directory: which extras do you actually need for THIS batch?
pdfmux doctor --check ./docs/

# results are cached by file hash — re-runs are instant; bypass with --no-cache
pdfmux convert report.pdf --no-cache
pdfmux convert report.pdf --clear-cache
```

### Python

For batch processing, use `batch_extract()` — not a `subprocess.run(['pdfmux', ...])` loop. Same pipeline, no per-file process spawn, handles non-ASCII filenames:

```python
import pdfmux
from pathlib import Path

# Batch extract — yields (path, result) tuples as each PDF completes.
pdfs = list(Path("./inbox").glob("*.pdf"))
for path, result in pdfmux.batch_extract(pdfs, quality="standard"):
    if isinstance(result, Exception):
        print(f"FAILED {path.name}: {result}")
        continue
    if result.confidence < 0.50:
        print(f"REVIEW {path.name} ({result.confidence:.2f})")
    else:
        print(f"OK     {path.name} ({result.confidence:.2f})")

# Single-file helpers.
text   = pdfmux.extract_text("report.pdf")             # markdown string
data   = pdfmux.extract_json("report.pdf")             # locked schema dict
chunks = pdfmux.chunk("report.pdf", max_tokens=500)    # RAG-ready chunks
```

> **Don't wrap pdfmux with your own pypdf/pdfplumber fallback.** pdfmux already routes per page through PyMuPDF → RapidOCR → vision LLM. PyMuPDF tolerates malformed PDFs that pypdf rejects ("Stream has ended unexpectedly"), so a downstream pypdf fallback turns recoverable PDFs into failures. Trust the router; check the confidence score on the result.

## Certify Anything

`pdfmux verify` audits **any extraction engine's output** against the source PDF and tells you which pages it silently dropped — not just pdfmux's own extraction. Point it at the output of Reducto, Mistral OCR, LlamaParse, Docling, or your in-house parser and it re-derives the source text with pdfmux's own audit pass, aligns the extraction to it, and scores every page.

**The failure it catches:** a page where the source has real text but the engine returned nothing — while reporting success. That "silent drop" is the exact failure that poisons a RAG index without a single error in the logs.

```bash
# Certify pdfmux's own extraction of a document
pdfmux verify --source report.pdf --engine pdfmux

# Certify ANOTHER engine's output (JSON / Markdown / text)
pdfmux verify --source report.pdf --extracted reducto.json --engine-name reducto

# Batch a whole directory — the "M pages silently dropped across N docs" report
pdfmux verify --source ./pdfs/ --extracted ./engine-outputs/ -o certification.json

# CI gate: exit non-zero unless the overall verdict is PASS
pdfmux verify --source report.pdf --extracted out.json --strict
```

Every run prints a `PASS` / `REVIEW` / `FAIL` verdict, overall confidence and coverage, and — when it finds them — the silently dropped pages by number:

```
pdfmux verify — report.pdf · engine: reducto
  FAIL   confidence 71% · coverage 68%
  reducto: FAIL; 3 page(s) SILENTLY DROPPED (pages 7, 12, 31); overall
  confidence 71%, coverage 68% across 40 page(s).

❌ 3 page(s) SILENTLY DROPPED: 7, 12, 31
```

Per page you get a verdict (`pass` / `review` / `fail`), confidence, coverage, alignment, hallucination-risk, and table/heading integrity. Batch mode rolls that up into a single **"N pages silently dropped across M documents"** line — the report you run on 100 of your own PDFs to find the silent failures already in your pipeline.

### It works on any engine's output

`--extracted` accepts JSON, Markdown, or plain text (`--extracted-format auto | json | markdown | text`). When the extraction exposes real per-page structure, pdfmux compares page-by-page; when it's a single blob, it falls back to content-presence checks so it never fabricates a "silent drop" from a pagination mismatch.

### Python API

```python
from pdfmux import verify_extraction, verify_batch

# Single document → a CertificationManifest
manifest = verify_extraction("report.pdf", "reducto.json", engine="reducto")
print(manifest.verdict)        # "PASS" | "REVIEW" | "FAIL"
print(manifest.silent_drops)   # e.g. (7, 12, 31)  — 1-indexed page numbers
print(manifest.coverage)       # 0.0–1.0

# Many documents → a BatchCertification ("M pages dropped across N docs")
batch = verify_batch([("a.pdf", "a.json"), ("b.pdf", "b.json")], engine="llamaparse")
print(batch.total_silent_drops, "pages dropped across", batch.doc_count, "docs")
```

Each manifest carries a tamper-evident SHA-256 content signature over its canonical body and an embedded, honest limitations list: the certifier is **lexical, not linguistic** — it detects missing and garbled content, not faithful paraphrase or translation.

### MCP

`verify_extraction` is exposed as an MCP tool (the 7th — see [MCP Server](#mcp-server-ai-agents)), so an agent can certify an engine's output in the same session it extracts.

### Free, MIT, patent-clean

Certify Anything reuses only pdfmux's shipped MIT audit layer. It does **not** include, and does not require, the patent-pending decision-trace method — that stays in [pdfmux Cloud/Pro](#license). `pip install pdfmux` gives you the full `verify` command at no cost.

Full reference: **[docs/CERTIFY-ANYTHING.md](docs/CERTIFY-ANYTHING.md)**.

### When you need to prove it to someone else

A local install can audit an extraction, but it cannot *attest* to one — anything it signs, anyone could forge. [pdfmux Cloud](https://app.pdfmux.com/pricing) returns an **Ed25519-signed manifest** over the extraction: your auditor verifies it **offline**, against a published public key, without an account and without trusting pdfmux.

```bash
pdfmux verify-manifest manifest.json      # free, MIT, offline — no account
```

Verification is free and open forever; only *generation* is paid ($49/mo). That asymmetry is deliberate — you should never need our permission to check our work.

Free tool, no signup: **[app.pdfmux.com/audit](https://app.pdfmux.com/audit)** — upload a PDF and see which pages your current extractor silently dropped. Measured accuracy (and its blind spots) published in [pdfmux-bench](https://github.com/NameetP/pdfmux/blob/feat/pdfmux-bench/pdfmux-bench/VERIFIER-VALIDATION.md).

## Architecture

```
                           ┌─────────────────────────────┐
                           │     Segment Detector         │
                           │  text / tables / images /    │
                           │  formulas / headers per page │
                           └─────────────┬───────────────┘
                                         │
                    ┌────────────────────────────────────────┐
                    │            Router Engine                │
                    │                                        │
                    │   economy ── balanced ── premium        │
                    │   (minimize $)  (default)  (max quality)│
                    │   budget caps: --budget 0.50            │
                    └────────────────────┬───────────────────┘
                                         │
          ┌──────────┬──────────┬────────┴────────┬──────────┐
          │          │          │                  │          │
     PyMuPDF   OpenData    RapidOCR           Docling     LLM
     digital   Loader      scanned            tables    (BYOK)
     0.01s/pg  complex     CPU-only           97.9%    any provider
               layouts                        TEDS
          │          │          │                  │          │
          └──────────┴──────────┴────────┬────────┴──────────┘
                                         │
                    ┌────────────────────────────────────────┐
                    │           Quality Auditor               │
                    │                                        │
                    │   5-check per-page confidence scoring   │
                    │   per-page: good / bad / empty          │
                    │   if bad -> re-extract with next backend│
                    └────────────────────┬───────────────────┘
                                         │
                    ┌────────────────────────────────────────┐
                    │           Output Pipeline               │
                    │                                        │
                    │   heading injection (font-size analysis)│
                    │   table extraction + normalization      │
                    │   text cleanup + merge                  │
                    │   confidence score (honest, not inflated)│
                    └────────────────────────────────────────┘
```

### Key design decisions

- **Router, not extractor.** pdfmux does not compete with PyMuPDF or Docling. It picks the best one per page.
- **Agentic multi-pass.** Extract, audit confidence, re-extract failures with a stronger backend. Bad pages get retried automatically.
- **Segment-level detection.** Each page is classified by content type (text, tables, images, formulas, headers) before routing.
- **Scored, not assumed.** Every page gets 5 checks: character density, alphabetic ratio, word structure, whitespace sanity, encoding quality (mojibake). LLM output gets its own 4-signal score (text coherence, structure preservation, completeness, consistency with the PyMuPDF text) in place of a fixed number.
- **Document cache.** Each PDF is opened once, not once per extractor. Shared across the full pipeline.
- **Data flywheel.** Local telemetry tracks which extractors win per document type. Routing improves with usage.

## Features

| Feature | What it does | Command |
|---------|-------------|---------|
| Zero-config extraction | Routes to best backend automatically | `pdfmux convert file.pdf` |
| RAG chunking | Section-aware chunks with token estimates | `pdfmux convert file.pdf --chunk --max-tokens 500` |
| Cost modes | economy / balanced / premium with budget caps | `pdfmux convert file.pdf --mode economy --budget 0.50` |
| Schema extraction | 5 built-in presets (invoice, receipt, contract, resume, paper) | `pdfmux convert file.pdf --schema invoice` |
| Profiles | Save and re-use config; built-ins for invoices/receipts/papers/contracts/bulk-rag | `pdfmux convert file.pdf --profile invoices` |
| BYOK LLM | Gemini, Gemma 3, Claude, OpenAI, Ollama, any OpenAI-compatible API; Mistral OCR as an extractor | `pdfmux convert file.pdf --llm-provider claude` |
| Cost estimate | Predict spend before running, per provider and model | `pdfmux estimate file.pdf` |
| Streaming output | NDJSON events page-by-page for long docs | `pdfmux stream file.pdf` |
| Smart cache | Hash-keyed result cache, 30-day TTL, 1 GB LRU | `pdfmux convert file.pdf` (auto), `--no-cache` to bypass |
| Watch mode | Auto-convert any PDF added to a folder | `pdfmux watch ./inbox/` |
| OCR review flags | Low-confidence lines, impossible or ambiguous dates, misread numbers, out-of-place table cells; each located on its page | `pdfmux convert scan.pdf -f json` → `review_flags` |
| Review tracking | Resolve flags once; re-runs show only new ones; export to CSV | `pdfmux review scan ./archive/` |
| Diff | Extract two PDFs and compare them | `pdfmux diff a.pdf b.pdf` |
| Benchmark | Eval installed extractors against ground truth, or time them on one PDF | `pdfmux benchmark`, `pdfmux bench file.pdf` |
| Analyze | Per-page type, quality and char count before converting | `pdfmux analyze file.pdf` |
| Audit your extractor | Compare your current extractor's text with pdfmux across a folder; flag low overlap or low confidence | `pdfmux audit --against out.csv --on ./pdfs/` |
| Doctor | Show installed backends, coverage gaps, recommendations | `pdfmux doctor` |
| MCP server | AI agents read PDFs via stdio or HTTP | `pdfmux serve` |
| Batch processing | Convert entire directories | `pdfmux convert ./docs/` |
| Page-level streaming API | Bounded-memory page iteration for large files | `for page in ext.extract("500pg.pdf")` |
| Retry with backoff | Every LLM provider auto-retries with exponential backoff + `Retry-After` | (built-in) |

## CLI Reference

### `pdfmux convert`

```bash
pdfmux convert <file-or-dir> [options]

Options:
  -o, --output PATH          Output file or directory
  -f, --format FORMAT        markdown | json | csv | llm (default: markdown)
  -q, --quality QUALITY      fast | standard | high (default: standard)
  -s, --schema SCHEMA        JSON schema file or preset (invoice, receipt, contract, resume, paper)
  --chunk                    Output RAG-ready chunks (each with its 1-indexed page range)
  --max-tokens N             Max tokens per chunk (default: 500)
  --overlap N                Token overlap between adjacent chunks (default: 50)
  --mode MODE                economy | balanced | premium (default: balanced)
  --budget AMOUNT            Max spend per document in USD
  --llm-provider PROVIDER    LLM backend: gemini | gemma | claude | openai | ollama,
                             or a provider you defined in providers.yaml
  --llm-model MODEL          Model override (e.g. gpt-6-luna, claude-sonnet-5)
  --profile NAME             Apply a saved profile (explicit flags win)
  --min-confidence N         Flag documents below this confidence (default: 0.75)
  --strict / --no-strict     Exit 3 if any document is below --min-confidence (default: --strict)
  --no-cache                 Do not read or write the result cache for this run
  --clear-cache              Wipe the result cache before extracting
  --confidence               Include confidence score in output
  --stdout                   Print to stdout instead of file
```

A directory input converts every `*.pdf` in it and writes `manifest.json` (per-document
confidence, extractor, page count, cost) next to the outputs. A missing output directory
is created.

### `pdfmux serve`

Start the MCP server for AI agent integration.

```bash
pdfmux serve                     # stdio mode (Claude Desktop, Cursor)
pdfmux serve --http --port 8080  # Streamable HTTP mode (default port 8000, binds 127.0.0.1)
```

### `pdfmux doctor`

Output on a core install (`pip install pdfmux`, nothing else):

```bash
pdfmux doctor
# ┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃ Extractor       ┃ Status       ┃ Version    ┃ Install                            ┃
# ┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
# │ PyMuPDF         │ ✓ installed  │ 1.28.2     │                                    │
# │ pymupdf4llm     │ ✓ installed  │ 0.3.4      │                                    │
# │ OpenDataLoader  │ ✗ missing    │ —          │ pip install pdfmux[opendataloader] │
# │ Awazira.PDF     │ ✗ missing    │ —          │ pip install pdfmux[awazira]        │
# │ Docling         │ ✗ missing    │ —          │ pip install pdfmux[tables]         │
# │ RapidOCR        │ ✗ missing    │ —          │ pip install pdfmux[ocr]            │
# │ Surya OCR       │ ✗ missing    │ —          │ pip install pdfmux[ocr-heavy]      │
# │ Marker          │ ✗ missing    │ —          │ pip install pdfmux[marker]         │
# │ Mistral OCR SDK │ ✗ missing    │ —          │ pip install pdfmux[llm-mistral]    │
# │ Gemini Flash    │ ✗ missing    │ —          │ pip install pdfmux[llm]            │
# └─────────────────┴──────────────┴────────────┴────────────────────────────────────┘
```

It then lists each LLM provider (SDK, API key, default model), coverage by document type,
and recommendations. `pdfmux doctor --check ./docs/` samples a directory and names the
extras that batch needs.

### `pdfmux bench` and `pdfmux benchmark`

`pdfmux bench <file>` runs every installed extractor on one PDF:

```bash
pdfmux bench report.pdf
# ┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
# ┃ Extractor        ┃       Time ┃   Confidence ┃      Output ┃ Status           ┃
# ┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
# │ PyMuPDF          │      0.09s │         100% │ 3,146 chars │ ✓                │
# │ Multi-pass       │      0.00s │         100% │ 3,129 chars │ ✓ all pages good │
# │ OpenDataLoader   │          — │            — │           — │ not installed    │
# │ Docling          │          — │            — │           — │ not installed    │
# │ RapidOCR         │          — │            — │           — │ not installed    │
# │ Surya OCR        │          — │            — │           — │ not installed    │
# │ LLM Vision       │          — │            — │           — │ not installed    │
# └──────────────────┴────────────┴──────────────┴─────────────┴──────────────────┘
```

`pdfmux benchmark` takes no file. It scores extractors against ground truth
(`--dataset DIR` of PDFs with `.gt.md` files, default: the built-in dataset;
`--extractor NAME` for one extractor; `--output PATH` for the results JSON).

### `pdfmux estimate`

Per-page and total cost for every provider and model, before processing. The only
option is `--mode economy | balanced | premium`.

```bash
pdfmux estimate report.pdf
# report.pdf — 3 pages, mode=balanced
#
# Provider   Model              Per page   Total (0 LLM pages)
# claude     claude-sonnet-5     $0.0129               $0.0000
# claude     claude-haiku-4-5    $0.0129               $0.0000
# gemini     gemini-2.5-flash    $0.0004               $0.0000
# gemini     gemini-2.5-pro      $0.0004               $0.0000
# gemma      gemma-3-27b-it      $0.0002               $0.0000
# gemma      gemma-3-12b-it      $0.0002               $0.0000
# openai     gpt-6-luna          $0.0003               $0.0000
# openai     gpt-4o              $0.0003               $0.0000
# openai     gpt-4o-mini         $0.0003               $0.0000
#
# Router-estimated total (current mode): $0.0000
```

The per-page figure is one estimate per provider, priced at its default model, so two
models of the same provider show the same number. The OpenAI figure uses the verified
`gpt-6-luna` rate with an image-token count that has not been recalibrated for that model.

### `pdfmux stream`

Emit NDJSON events as pages complete — useful for very long PDFs and live UIs.
`page_num` is 0-indexed.

```bash
pdfmux stream long.pdf --quality fast
# {"type": "classified", "data": {"page_count": 3, "page_types": ["digital", "digital", "digital"]}}
# {"type": "page", "data": {"page_num": 0, "text": "# Section 1 Heading\n\n...", ...}}
# {"type": "page", "data": {"page_num": 1, "text": "# Section 2 Heading\n\n...", ...}}
# ...
# {"type": "complete", "data": {"total_confidence": 1.0, "ocr_pages": [], "extractor_used": "pymupdf4llm", "warnings": [], "page_count": 3}}
```

`-o FILE` writes the NDJSON to a file instead of stdout.

### `pdfmux analyze`

Per-page breakdown without writing any output.

```bash
pdfmux analyze report.pdf
# report.pdf — 3 pages
#
#   Page   Type      Quality                   Chars
#      1   digital   good → fast extraction    1,041
#      2   digital   good → fast extraction    1,041
#      3   digital   good → fast extraction    1,041
#
#   Confidence: 100%
#   Extractor:  pymupdf4llm
```

### `pdfmux audit`

Runs pdfmux on the PDFs your existing extractor already processed and compares the two
texts per document (word-set Jaccard overlap). Low overlap or low pdfmux confidence is
marked `review`.

```bash
# --against: CSV with columns (filename, text), or a JSON object {filename: text}
pdfmux audit --against ./my-extractor-out.csv --on ./pdfs/ -o audit.csv
```

The CSV has `filename, my_extractor_chars, pdfmux_chars, jaccard_overlap,
pdfmux_confidence, recommendation`. Defaults: `--overlap-threshold 0.70`,
`--confidence-threshold 0.50`, output `./audit-report.csv`.

### `pdfmux watch`

Auto-convert any PDFs that land in a directory. Survives until Ctrl+C.

```bash
pdfmux watch ./inbox/ -o ./output/ --profile bulk-rag
```

### `pdfmux diff`

Extracts two PDFs and compares page count, total chars, headings, table rows,
confidence and extractor, then lists heading differences.

```bash
pdfmux diff a.pdf b.pdf                  # table (default)
pdfmux diff a.pdf b.pdf --format unified # unified text diff
```

### `pdfmux profiles`

Saved configs at `~/.config/pdfmux/profiles.yaml`. Built-ins ship for the
common shapes; save your own for project defaults.

```bash
pdfmux profiles list
# bulk-rag    chunk=True, format=llm, max_tokens=500, mode=economy, overlap=50, quality=standard
# contracts   confidence=True, format=markdown, mode=premium, quality=high
# invoices    confidence=True, format=json, mode=balanced, quality=high, schema=invoice
# papers      chunk=True, format=llm, max_tokens=800, mode=balanced, overlap=80, quality=high
# receipts    confidence=True, format=json, mode=economy, quality=standard, schema=receipt

pdfmux profiles show invoices
pdfmux profiles save my-default --quality high --format llm --chunk
pdfmux profiles delete my-default

# use a profile when converting
pdfmux convert file.pdf --profile invoices
```

## Python API

### Text extraction

```python
import pdfmux

text = pdfmux.extract_text("report.pdf")                    # -> str (markdown)
text = pdfmux.extract_text("report.pdf", quality="fast")    # PyMuPDF only, instant
text = pdfmux.extract_text("report.pdf", quality="high")    # LLM-assisted
```

### Structured extraction

```python
data = pdfmux.extract_json("report.pdf")
# data["page_count"]   -> 12
# data["confidence"]   -> 0.91
# data["ocr_pages"]    -> [2, 5, 8]          # 0-indexed
# data["pages"][0]     -> {"page": 1, "text": "...", "ocr": False}   # "page" is 1-indexed
# data["key_values"]   -> [{"key": "Date", "value": "2026-02-28", "page": 1}]   # when found
# data["tables"]       -> [{"page": 1, "headers": [...], "rows": [...]}]        # when found
```

### RAG chunking

```python
chunks = pdfmux.chunk("report.pdf", max_tokens=500)
for c in chunks:
    print(f"{c['title']}: {c['tokens']} tokens (pages {c['page_start']}-{c['page_end']})")

sections = pdfmux.load_llm_context("report.pdf")   # one chunk per heading, no token limit
```

`page_start` and `page_end` are 1-indexed and inclusive. A section that is split to fit
`max_tokens` reports the pages of each part, not of the whole section.

### Schema-guided extraction

```python
data = pdfmux.extract_json("invoice.pdf", schema="invoice")
# Uses built-in invoice preset: extracts date, vendor, line items, totals
# Also accepts a path to a custom JSON Schema file
```

### Streaming (bounded memory)

```python
from pdfmux.extractors import get_extractor

ext = get_extractor("fast")
for page in ext.extract("large-500-pages.pdf"):  # Iterator[PageResult]
    process(page.text)  # constant memory, even on 500-page PDFs
```

### Types and errors

```python
from pdfmux import (
    # Enums
    Quality,              # FAST, STANDARD, HIGH
    OutputFormat,         # MARKDOWN, JSON, CSV, LLM
    PageQuality,          # GOOD, BAD, EMPTY

    # Data objects (frozen dataclasses)
    PageResult,           # page: text, page_num, confidence, quality, extractor
    DocumentResult,       # document: pages, source, confidence, extractor_used
    Chunk,                # chunk: title, text, page_start, page_end, tokens

    # Errors
    PdfmuxError,          # base -- catch this for all pdfmux errors
    FileError,            # file not found, unreadable, not a PDF
    ExtractionError,      # extraction failed
    ExtractorNotAvailable,# requested backend not installed
    FormatError,          # invalid output format
    AuditError,           # audit could not complete
)
```

## Framework Integrations

### LangChain

```bash
pip install langchain-pdfmux
```

```python
from langchain_pdfmux import PDFMuxLoader

loader = PDFMuxLoader("report.pdf", quality="standard")
docs = loader.load()  # -> list[Document] with confidence metadata
```

### LlamaIndex

```bash
pip install llama-index-readers-pdfmux
```

```python
from llama_index.readers.pdfmux import PDFMuxReader

reader = PDFMuxReader(quality="standard")
docs = reader.load_data("report.pdf")  # -> list[Document]
```

### MCP Server (AI Agents)

Listed on [mcpservers.org](https://mcpservers.org). One-line setup:

```json
{
  "mcpServers": {
    "pdfmux": {
      "command": "npx",
      "args": ["-y", "pdfmux-mcp"]
    }
  }
}
```

Or via Claude Code:

```bash
claude mcp add pdfmux -- npx -y pdfmux-mcp
```

Tools exposed (7): `convert_pdf`, `analyze_pdf`, `extract_structured`,
`extract_streaming`, `get_pdf_metadata`, `batch_convert`, `verify_extraction`.

## BYOK LLM Configuration

Bring your own keys. Nothing leaves your machine unless you set a key.

Built-in providers need an API key in the environment and nothing else:

```bash
export GEMINI_API_KEY=...       # gemini and gemma (GOOGLE_API_KEY also works)
export ANTHROPIC_API_KEY=...    # claude
export OPENAI_API_KEY=...       # openai
export MISTRAL_API_KEY=...      # Mistral OCR extractor

pdfmux convert scan.pdf --llm-provider claude --llm-model claude-sonnet-5
# same thing through the environment:
PDFMUX_LLM_PROVIDER=claude PDFMUX_LLM_MODEL=claude-sonnet-5 pdfmux convert scan.pdf
```

With no `--llm-provider`, pdfmux uses the first built-in provider that has its SDK and
key, in this order: gemini, gemma, claude, openai, ollama. Ollama has no default model:
set `PDFMUX_LLM_MODEL` (and `OLLAMA_BASE_URL` if it is not `http://localhost:11434`).

Any other OpenAI-compatible endpoint is a few lines of YAML (needs PyYAML and the
`openai` SDK: `pip install "pdfmux[llm-openai]" pyyaml`). pdfmux reads the first file
that exists of `$PDFMUX_CONFIG`, `./.pdfmux.yaml`, `~/.pdfmux/providers.yaml`:

```yaml
# ~/.pdfmux/providers.yaml
providers:
  kimi:                                  # then: --llm-provider kimi
    type: openai_compatible
    base_url: https://api.moonshot.cn/v1
    api_key_env: KIMI_API_KEY            # name of the env var that holds the key
    models:
      - id: moonshot-v1-128k
        supports_vision: true
        input_cost_per_mtok: 0.8
        output_cost_per_mtok: 0.8
```

Cap spend per document with `--budget 0.50`.

Supported providers:

| Provider | `--llm-provider` | Models in code | Local? | Est. cost/page (`pdfmux estimate`) |
|----------|------------------|----------------|--------|------------------------------------|
| Gemini | `gemini` | `gemini-2.5-flash` (default), `gemini-2.5-pro` | No | $0.0004 |
| Gemma 3 | `gemma` | `gemma-3-27b-it` (default), `gemma-3-12b-it` (good for Arabic) | No (via Gemini key) | $0.0002 |
| Claude | `claude` | `claude-sonnet-5` (default), `claude-haiku-4-5` | No | $0.0129 |
| OpenAI | `openai` | `gpt-6-luna` (default); `gpt-4o`, `gpt-4o-mini` until OpenAI retires them on 2027-01-14 | No | $0.0003 |
| Ollama | `ollama` | Any local model (`PDFMUX_LLM_MODEL`) | Yes | Free |
| Custom | name from YAML | Any OpenAI-compatible API | Configurable | Varies |
| Mistral OCR | extractor, not an LLM provider | `mistral-ocr-latest` (`PDFMUX_MISTRAL_MODEL`) | No | $0.002 |

Every provider's `extract_page()` is wrapped in `@with_retry(max_attempts=3,
backoff_base=2.0)`, which honors `Retry-After` headers on 429s and skips
retries on auth failures so a bad key fails fast.

## Arabic & RTL Support

pdfmux ships first-class support for Arabic, Persian, Urdu, and Hebrew.
Out of the box, RTL detection runs on every PDF and PyMuPDF-extracted
pages are passed through the Unicode Bidirectional Algorithm so glyphs
that were stored in left-to-right order render in correct reading order.

```bash
# Default install — already includes python-bidi for RTL reordering
pip install pdfmux

# Recommended for Arabic-heavy docs — adds Gemma vision OCR
# (Gemma speaks the OpenAI protocol, so it needs the openai SDK)
pip install "pdfmux[llm-openai]"

# One credential covers Gemma + Gemini (same Google endpoint)
export GEMINI_API_KEY=...
```

What happens automatically:

- `pdfmux convert` detects Arabic content and routes pages with >5%
  Arabic characters through the Arabic-aware extractor chain.
- PyMuPDF, RapidOCR, and Docling outputs are post-processed with the
  Bidi algorithm — markdown headings (`#`) and pipe-table rows preserve
  structure, only inner text is reordered.
- `DocumentResult.has_arabic` is set to `True` whenever any page contains
  Arabic script.

What requires opt-in:

- Vision LLM extraction. Set `--llm-provider gemma` (or any vision
  provider) to route Arabic pages through Gemma instead of PyMuPDF.
- Aggressive normalization (Tatweel removal, Alef/Yeh unification,
  Tashkeel stripping) — call `pdfmux.arabic.normalize_arabic(text)`
  on extracted strings if you need canonicalized output for search or
  embedding.

```python
from pdfmux.arabic import (
    is_arabic_text,
    is_rtl_dominant,
    fix_bidi_order,
    normalize_arabic,
)

text = "مرحبا بالعالم"
assert is_arabic_text(text)
assert is_rtl_dominant(text)

# Fix glyph order from PyMuPDF / OCR engines
visual = fix_bidi_order(text)

# Canonicalize for indexing — strip Tatweel, unify Alef variants, drop diacritics
indexable = normalize_arabic("أَحْمَدْ")  # → "احمد"
```

## Proof: a real customer batch

We measured pdfmux on **433 real customer documents** — technical and safety data sheets, mixed digital and scanned, some encoding-corrupted. Run the naive way first (an early pdfmux CLI in a subprocess, pypdf fallback, no OCR), the pipeline **silently dropped 16 documents — 11 of them with no log line at all.** That was our own tool failing at the exact thing it promises.

Rebuilt with the per-page audit + budgeted OCR cascade: **433 of 433 processed, zero silent failures.** Every unrecoverable page is flagged, not dropped.

*(A small internal confidence-calibration set also ships under `eval/` — it's a regression guard on the confidence gate, not a competitive benchmark; see [`eval/README.md`](eval/README.md).)*

## Benchmark

On [opendataloader-bench](https://github.com/opendataloader-project/opendataloader-bench) — 200 real-world PDFs (financial filings, academic papers, legal contracts, government reports) — pdfmux scores **0.903 overall — #2 of the 8 engines measured**, behind `opendataloader-hybrid` (0.909). Re-run 2026-07-16 (reproduction below).

| Rank | Engine | Overall | Reading order | Tables (TEDS) | License | GPU |
|---:|---|---:|---:|---:|---|---|
| 1 | opendataloader-hybrid | 0.909 | 0.935 | 0.928 | Apache-2.0 | No |
| **2** | **pdfmux** | **0.903** | **0.920** | **0.911** | **MIT** | **No** |
| 3 | Docling | 0.877 | 0.900 | 0.887 | MIT | Optional |
| 4 | marker | 0.861 | 0.890 | 0.808 | free | GPU |
| 5 | mineru | 0.831 | 0.857 | 0.873 | free | GPU |

Full per-document scores: the [200-PDF head-to-head](https://pdfmux.com/blog/pdfmux-vs-pymupdf-vs-marker-vs-docling/) · methodology: [best PDF extraction library, benchmarked](https://pdfmux.com/blog/best-pdf-extraction-library-python/).

## Smart Result Cache

Re-running the same extraction is instant. pdfmux hashes every input PDF
(SHA-256) and keys results on `(file_hash, quality, format, schema, pdfmux version)`. Cache
files live under `~/.cache/pdfmux/results/`, expire after 30 days, and are
LRU-evicted at 1 GB.

```bash
pdfmux convert big-report.pdf            # first run: 14.2s
pdfmux convert big-report.pdf            # cache hit: 0.05s
pdfmux convert big-report.pdf --no-cache # bypass cache (no read, no write)
pdfmux convert big-report.pdf --clear-cache  # purge and re-run
```

The cache also speeds up `--profile`, `--schema`, and `--format` switches —
each combination is keyed independently, so you can flip between Markdown
and JSON for the same document for free after the first extraction.

## Confidence Scoring

Every result includes a confidence score, built from 5 checks on every page:

- **95-100%** -- clean digital text, fully extractable
- **80-95%** -- good extraction, minor OCR noise on some pages
- **50-80%** -- partial extraction, some pages unrecoverable
- **<50%** -- significant content missing, warnings included

When confidence drops below 80%, pdfmux tells you exactly what went wrong and how to fix it:

```
Page 4: 32% confidence. 0 chars extracted from image-heavy page.
  -> Install pdfmux[ocr] for RapidOCR support on 6 image-heavy pages.
```

### OCR review flags

OCR text is for search, not a record. pdfmux never corrects what it reads, but it
tells you which readings to check against the original page:

| Kind | What is flagged |
|---|---|
| `low_confidence` | An OCR line scored under 0.92 (`PDFMUX_OCR_MIN_LINE_SCORE`; `0` turns it off) |
| `implausible_date` | Impossible (`31/02/1985`), before 1900, more than 10 years ahead, or later than today when the nearest label is a past event ("collected", "DOB", "reported"). "Next", "due", "valid until", "expiry" and "appointment" make a future date expected. Catches confident one-digit misreads such as 2026 read as 2096. |
| `ambiguous_date` | `03/04/2026` when nothing in the document says day-first or month-first (one `25/12/…` anywhere settles it) |
| `suspect_number` | On a result line or table row with a unit (value and unit may be separate OCR boxes): a decimal point read as a colon (`Glucose (fasting): "8:02"`), letters in a number (`1O.2`). Opt-in `PDFMUX_OCR_RANGE_CHECK=1`: a value 5x outside the reference range on its row |
| `table_cell` | In a table on an OCR'd page, including tables rebuilt from OCR box positions: a cell that breaks its column's type (a word in a number column, `7p/6` in a unit column), or a row that only fits once moved one column over |

```
⚠ Page 1: OCR "12/03/2096" is more than 10 years in the future — check the original ("Collected on 12/03/2096")
```

In JSON, each entry in `review_flags` has a stable `id`, `page`, `kind`, `text`, `reason`,
`score`, and where it applies `line_index` + `bbox` (PDF points from the top-left of the
page) or a table `anchor`. Every `line_index` resolves to `pages[].ocr_lines`, the lines as
the OCR engine read them, so a flag can be drawn on the page image even if its line did
not survive into the Markdown. Scanned tables are rebuilt from box positions into
`pages[].ocr_tables`, a grid where every cell keeps its own `score` and `bbox`. Key-value fields from OCR'd pages carry `confidence`,
`line_index` and the ids of the `flags` that touch them.

Flags decide what to check first. They do not tell you what to skip: an unflagged line
is not a verified line (JSON says so in `review_note`).

#### Tracking review across a folder

```bash
pdfmux review scan ./archive            # convert, record flags in ./archive/.pdfmux-review.json
pdfmux review resolve 4a4964d4b6e0 --note "checked against paper copy"
pdfmux review scan ./archive            # reports only new, reopened and still-open flags
pdfmux review export ./archive -o flags.csv   # every open flag, worst documents first
```

The manifest is keyed by each PDF's SHA-256, so renaming or moving a file keeps its review.
`--state all` exports resolved and gone flags too.

### Memory

OCR needs about 1.3 GB per worker process. `PDFMUX_OCR_WORKERS` (default 4) sets how many
pages are OCR'd at once. Use `1` on hosts with less than 2 GB free.
`PDFMUX_MAX_RENDER_PIXELS` (default 16 MP) caps page renders.

## Cost Modes

| Mode | Behavior | Typical cost |
|------|----------|-------------|
| economy | Rule-based backends only. No LLM calls. | $0/page |
| balanced | LLM only for pages that fail rule-based extraction. | ~$0.002/page avg |
| premium | LLM on every page for maximum quality. | ~$0.01/page |

Set a hard budget cap: `--budget 0.50` stops LLM calls when spend reaches $0.50 per document.

## Why pdfmux?

pdfmux is not another PDF extractor. It is the orchestration layer that picks the right extractor per page, verifies the result, and retries failures.

| Tool | Good at | Limitation |
|------|---------|-----------|
| PyMuPDF | Fast digital text | Cannot handle scans or image layouts |
| Docling | Tables (97.9% accuracy) | Slow on non-table documents |
| Marker | Neural extraction for academic papers | Needs GPU for speed; overkill for digital PDFs |
| Mistral OCR | Tables (96.6% TEDS), $0.002/page | Cloud-only API |
| Unstructured | Enterprise platform | Complex setup, paid tiers |
| LlamaParse | Cloud-native | Requires API keys, not local |
| Reducto | High accuracy | $0.015/page, closed source |
| **pdfmux** | **Orchestrates all of the above** | Routes per page, audits, re-extracts |

Open source Reducto alternative: what costs $0.015/page elsewhere is free with pdfmux's rule-based backends, or ~$0.002/page average with BYOK LLM fallback.

## Development

```bash
git clone https://github.com/NameetP/pdfmux.git
cd pdfmux
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest
ruff check src/ tests/
ruff format src/ tests/
```

## Contributing

1. Fork the repo
2. Create a branch (`git checkout -b feature/your-feature`)
3. Write tests for new functionality
4. Ensure `pytest` and `ruff check` pass
5. Open a PR

## License

The pdfmux library and MCP server in this repository are **[MIT](LICENSE)** licensed — free for any use, and every released version stays MIT.

The confidence-budgeted **decision-trace** method (the persisted per-page decision trace with retained rejected candidates, and the monotonic repair guard) is **patent-pending** (US Provisional App No. 64/106,302) and is reserved for pdfmux Cloud/Pro under a separate commercial license — it is not part of the MIT grant. See **[LICENSING.md](LICENSING.md)** and **[NOTICE](NOTICE)**.

<!-- mcp-name: io.github.NameetP/pdfmux -->

