# Changelog

## Unreleased — pages with a text layer and pictures; non-Latin text

Found by reproducing #10 (a Korean PDF came back as Chinese characters through the MCP server). The report was right about the cause: `quality="standard"` sent pages to OCR that `quality="fast"` read correctly. Four separate faults were behind it, and three of them affect English documents too.

### Fixed

- **Text printed over a picture was read as an empty page.** pymupdf4llm returns nothing for text that sits on a picture covering part of the page. The fast extractor already falls back to the raw text layer for such pages; the audit that decides which pages need OCR did not, so it called the page empty. With `pdfmux[ocr]` installed the page was replaced by an OCR reading of its own digital text. Without it (the default install) standard quality returned **no text at all** for the page, where fast quality returned all of it. The audit now reads the same text layer.
- **Region OCR never ran.** The step that reads only a page's pictures and keeps its text layer called RapidOCR with the pre-3.0 result shape. `rapidocr>=3.0.0` (the only range pdfmux allows) returns an object, the call raised `'RapidOCROutput' object is not subscriptable`, and the error was logged at DEBUG. Every page with some text and a picture therefore fell through to full-page OCR. It now reads the 3.x result, reuses one engine instead of loading the models per picture, and logs a failure as a warning.
- **A longer OCR reading replaced the text layer even when OCR could not read the page.** RapidOCR's default models read Chinese and Latin. A Korean page came back as a few wrong characters plus the caption in its picture, which was longer than the two Korean lines it replaced. A full-page reading now replaces a readable text layer only if it reproduces at least half the letters of each script that layer is written in (`PDFMUX_OCR_MIN_TEXT_RECALL`, default 0.5; 0 turns the check off). Otherwise the text layer is kept and a warning names the page and the script. The same rule applies in `extract_streaming` and in the agentic re-extraction pass.
- **Korean, Japanese and Russian output was altered.** The step that strips accents from Latin letters ran on every script. Hangul syllables came out as separate jamo (`분` as three code points, so searching the output for a Korean word found nothing), Japanese voiced kana lost their mark (`が` became `か`), and Russian `й`/`ё` became `и`/`е`. A Cyrillic `С` at the start of a Russian word was also turned into a Latin `C`. Accent stripping is now limited to Latin letters, and `С` is only replaced where it stands alone among Latin text.
- **A correct page was reported as unrecovered.** A page with under 200 characters and a picture that OCR read and found nothing more on was counted as "could not be recovered": confidence was cut by up to 0.4 and the warning said to install `pdfmux[ocr]`, which was already installed. Such a page now keeps the confidence of its text layer. Without an OCR engine the warning still shows, because nothing read the picture.

### Changed

- On a page with a text layer and pictures, picture text is appended after the page's own text instead of the whole page being replaced by OCR output. Only the appended lines are OCR readings: `ocr_lines` and review flags on such a page cover those lines, not the digital text.
- OCR lines that lie over text the page already has are dropped from region OCR, so text printed on a picture is not added a second time.
- `PageResult.notes` (tuple of strings, default empty) carries per-page handling notes; they appear in `warnings`.

### Measured

RapidOCR 3.10.1, PP-OCRv6 models, one-page fixtures built with PyMuPDF.

| Page | Before (standard) | After (standard) |
|---|---|---|
| 2 Korean lines + picture with a 4-line English caption | `:早()` + caption; Korean lost | Korean lines + caption |
| 4 English lines printed over a picture, no OCR installed | 0 characters, "No text extracted from any page" | 284 characters, same as fast |
| 4 Korean sentences + picture with no text, OCR installed | confidence 0.40, "Install pdfmux[ocr]" | confidence 0.80, no such warning |

### Not changed

- RapidOCR still cannot read Korean (or Arabic, Thai, Devanagari) **inside pictures or on scanned pages**: its default models do not cover those scripts. This release stops that from damaging text the PDF already carries; it does not add those languages to OCR.
- A full-page background picture is not counted as a picture by the audit, so text inside it is still not read.
- `þ` is still rewritten to `+` in Latin text, which is wrong for Icelandic.

## 1.10.0 (2026-12-24) — gpt-6-luna default ahead of gpt-4o retirement; scanned-table checks; MCP resource-guard close-out; optional Awazira extractor

Ships the changes that accumulated on `main` after 1.9.0. Headline: OpenAI retires `gpt-4o` and `gpt-4o-mini` from the API on **2027-01-14** and recommends `gpt-6-luna` as the successor, so the OpenAI provider now defaults to `gpt-6-luna`. Any `pip install pdfmux` before this release would have defaulted to a model that stops working on that date (#67, #69).

### Changed

- **OpenAI provider defaults to `gpt-6-luna`** (was `gpt-4o`). `supported_models()` adds `gpt-6-luna` (verified pricing: $0.10/$0.50 per MTok in/out, per OpenAI's pricing page, 2026-12-23). `gpt-4o` and `gpt-4o-mini` remain listed and callable via explicit `model=` until their 2027-01-14 shutdown — not removed early. `estimate_cost()` now prices against `gpt-6-luna`'s verified $/MTok rate; the per-image token estimate it uses is still gpt-4o's tile-based figure and has not been recalibrated for gpt-6-luna's patch-based vision tokenization — left as a documented TODO rather than an invented number.

### Fixed

- **`extract_streaming` had no hard timeout.** It enforced the size/page caps (via `process_streaming`) but ran the per-page extraction unbounded, so a small, under-limit but pathological PDF could wedge it indefinitely. The extraction now runs under the same `EXTRACTION_TIMEOUT_S` deadline `process()` applies, with the size/page gate kept in-process ahead of the walk. (Follow-up to GHSA-332c-cq58-rx3x.)
- **`verify_extraction` read the source PDF unbounded.** The verifier re-derives the source document's per-page text with pdfmux's own audit pass (walks every page); that read had the caps but no timeout. The source read now runs under `EXTRACTION_TIMEOUT_S` and its result is handed to the verifier so the document is not re-read, closing the same DoS vector on both the external-text and self-audit branches.
- **Table checks never ran on scanned pages.** RapidOCR returns one box per run of text, not a table, so 1.9.0 only checked tables that a table extractor or Markdown had already built. Lab reports scanned as images never became tables. Boxes that share a baseline band now form a visual row, and 3+ rows whose boxes line up in 3+ column bands form a scanned table (`find_ocr_tables`). Its cells are checked like any table, and each `table_cell` flag points at the exact cell box: `anchor: {ocr_table, row, col}`, plus that cell's `line_index`, `bbox` and `score`.
- **A misread number in a columned report was never checked.** In a lab table, "Glucose", "8:02" and "mmol/L" are separate boxes, so the unit check never saw a unit on the value's line. Number checks now also run across each visual row, and the flag names the row's label: `Glucose (fasting): "8:02" may be a decimal point read as a colon`. The text is unchanged.
- Regression tests added for both MCP resource-guard fixes (`tests/test_resource_limits.py`), mirroring the existing `test_triage_runs_under_hard_timeout`.

### Added

- **Optional Awazira extractor.** Registers an `awazira` extractor behind the new `pdfmux[awazira]` extra, surfaces it in `pdfmux doctor`, and covers it with tests that skip when `awazira-pdf` is not installed (#66).
- **Per-cell confidence for scanned tables:** JSON `pages[].ocr_tables` lists each rebuilt table with `header`, `bbox` and a grid of cells (`index`, `text`, `score`, `bbox`, or `null` for an empty cell).
- Line-level `suspect_number` reasons now start with their label too (`Glucose: "8:02" …`).

### Measured

- Columned lab-report scan with faults planted: `8:02` (labelled), "see note" in the Result column, and two **real RapidOCR misreads** (`g/dL` read as `7p/6` at 0.952 and `mg/dL` as `79/dl`, both above the 0.92 line cutoff) are flagged; every correct cell is left alone.
- Clean scanned letter, invoice (line-item table with blank cells and `1,500.00` amounts) and insurance form: no flags.


## 1.9.0 (2026-11-24) — review flags you can locate, track and export; table, number and ambiguous-date checks

Built from a field report on a ~150-PDF family medical archive (lab reports, imaging and ECG scans, insurance forms). The rule does not change: **extracted text is never corrected.** Flags rank what to check first; an unflagged line is not a verified line, and JSON output now says so in `review_note`.

### Added

- **Every flag can be found on its page.** RapidOCR's line boxes were thrown away; now each OCR line is kept as `PageResult.ocr_lines` (`index`, `text`, `score`, `bbox` in PDF points from the top-left of the visible page) and listed per page in JSON as `pages[].ocr_lines`. Each flag carries `line_index` and `bbox`, so it resolves to a spot on the page image even when Markdown cleanup dropped the line from `text` (the report found 17 of 176 flag texts missing from the body). Table flags carry `anchor: {table, row, col}`.
- **Stable flag ids.** `review_flags[].id` (12 hex chars) is derived from page, kind, the line text and its anchor, so the same reading gets the same id on every run.
- **`pdfmux review`: flags as tracked work.**
  - `pdfmux review scan <folder|files>` converts each PDF and records its flags in `<folder>/.pdfmux-review.json`, keyed by the PDF's SHA-256. Re-running reports only **new**, **reopened** and **still open** flags; flags a reviewer resolved stay resolved, flags that no longer appear become `gone` (and reopen if they return). A moved or renamed file keeps its review. One broken PDF does not stop the folder, and the manifest is saved after every file.
  - `pdfmux review resolve <id...> [--note] [--reopen]` (ids or unique 6+ character prefixes).
  - `pdfmux review export [folder] [--format csv|json] [--state open|resolved|gone|all] [-o file]`: every flag in one spreadsheet-ready file, worst documents first.
- **Ambiguous dates.** `03/04/2026` is 3 April or March 4. The day/month order is read from the whole document (any `25/12/…` settles day-first, `12/25/…` month-first). With no clue, each swappable date is flagged `ambiguous_date`; with both orders in one document, the flag says the document mixes them. A settled order also sharpens the existing date check: `Collected 05/12/2026` in a day-first document is 5 December, so later than today.
- **Suspect numbers** (`suspect_number`), on result lines that carry a measurement unit: a decimal point read as a colon (`Glucose 8:02 mmol/L`) and letters inside numbers (`1O.2`, `13.l`, `I.02`). Times, titres (`1:80`) and lines without a unit are left alone. Opt-in with `PDFMUX_OCR_RANGE_CHECK=1`: a value more than 5x outside the reference range printed on its own line (`Haemoglobin 132 g/dL 13-17`, a dropped decimal). Off by default because real results can be that far out (a CRP of 120 against 0-5).
- **Table cells** (`table_cell`), on tables from OCR'd pages: a column's type (number, range, unit) is inferred from its cells, and a cell that breaks it is flagged (`"see note" in the number column "Result"`). A row whose cells only fit once moved one column over is flagged once as shifted rather than cell by cell. Cells marked `H`/`L`/`*`, `<`/`>` values, accounting numbers (`(356)`, `$1,234`, `12%`, footnote marks like `45†`), stray `$`/`%` fragments and tables under 3 rows are not flagged. Digital pages are not checked: on 31 real digital filings the check raised 313 flags on accounting layouts and footnote marks, none of them extraction errors. On 755 degraded OCR lab-report lines the new checks flagged no correct line.
- **Key-value fields carry their reliability.** On OCR'd pages each `key_values` entry gets `confidence` (lowest score of the OCR lines it came from), `line_index`, and `flags` (ids of review flags on those lines). Digital pages are unchanged: their text layer has no OCR score.

### Changed

- Review flags are computed once per document in `process()` (dates need the whole document to know day/month order). Extractors still attach per-page flags for direct and streaming use.
- Flag warnings now group: dates and numbers listed individually (up to 10), ambiguous dates as one summary line, table cells and low-confidence lines summarised per page.

### Fixed

- The 1.8.8 entry for `verify --check-numeric-literals` said "not yet published to PyPI". It has been on PyPI since 1.8.8.


## 1.8.10 (2026-11-24) — OCR review flags: low-confidence lines and dates that cannot be right

### Added

- **pdfmux now says which OCR readings to check against the original page.** Before, an OCR'd page got one fixed confidence (0.85) and the per-line scores from RapidOCR were thrown away. A scanned lab report dated 2026 came back as 2096 with no signal. Extracted text is never changed. The flags only rank what a person should check first.
  - **Low-confidence lines.** RapidOCR's line scores are now kept (`PageOCRResult.lines`, `RapidOCRExtractor.extract_page_lines()`). Lines under 0.92 are flagged; `PDFMUX_OCR_MIN_LINE_SCORE` overrides, `0` disables. Calibrated on 12 degraded synthetic lab-report pages (5-8 pt, JPEG quality 15-60, 100-200 DPI; 755 lines): 83 of 130 misread lines flagged, 2 of 625 correct lines flagged.
  - **Dates that cannot be right**, checked on every OCR'd page, including Surya and LLM-vision pages that have no line scores: impossible calendar dates, years before 1900, more than 10 years ahead, or later than today. A future date is judged by the nearest label before it on the line. "next", "due", "valid", "expiry", "until", "appointment" and "follow-up" make it expected. "collected", "DOB", "reported", "issued" or no label make it a likely misread. Numeric (`12/03/2026`, `2026-03-12`, `03/2026`) and written-out (`12 Mar 2026`, `March 12, 2026`) dates are recognised. "Batch 13/2026" is treated as a code, not a date.
  - **Where they show up:** warnings (CLI, MCP, Markdown confidence note), a `review_flags` list in JSON output (present only when non-empty), `ConversionResult.review_flags`, and `PageResult.review_flags`. Low-confidence warnings are summarised per page with up to 3 examples. Date warnings list each date, up to 10.
  - **Streaming too.** `process_streaming()` (MCP `extract_streaming`) adds `review_flags` to each OCR'd page event, and the flags reach its warning events.

### Fixed

- **An upgrade could be hidden by the result cache.** The cache is on by default with a 30-day TTL, and its key was PDF hash + quality + format + schema, with no pdfmux version. A scan already processed by 1.8.9 came back from cache with none of this release's flags, and nothing said why. The installed pdfmux version is now part of the key. Old entries are not read again and age out under the TTL and size cap.

## 1.8.9 (2026-11-24) — OCR on oversized scan pages: bounded render size, memory-safe concurrency

### Fixed

- **Scans from phone-scanner apps rendered at up to 8400 x 11200 px per page.** Every OCR and vision path (`rapid_ocr`, Surya `ocr`, `llm`, region OCR, image-table OCR) called `page.get_pixmap()` at a fixed DPI. DPI is relative to the page's *point* size, and phone-scanner apps and `img2pdf` place a 12 MP photo at 1 px = 1 pt, so the page is 3024 x 4032 pt (42 x 56 inches). At 200 DPI that is 282 MB of raw RGB per page before PNG encoding. RapidOCR then shrinks it back to 2000 px anyway, so the extra pixels bought nothing.
  - **Fix:** one renderer, `pdfmux.render.render_pixmap()`, keeps the requested DPI for normal pages and lowers it only when a render would exceed 16 MP (`PDFMUX_MAX_RENDER_PIXELS` overrides). A4 and Letter at 300 DPI and A3 at 200 DPI render unchanged. A test fails if any module calls `get_pixmap()` directly again.
  - **Measured** on a 4-page phone-scan PDF: 37.6 s → 4.3 s with 4 workers, and peak memory 1756 → 1303 MB with 1 worker.
- **A page that ran out of memory during parallel OCR came back empty.** It is now retried on its own after the pool finishes. Allocation errors (`MemoryError`, ONNX `bad_alloc` / "failed to allocate") are retried. Every other error is reported as before.

### Added

- **`PDFMUX_OCR_WORKERS`** sets how many pages OCR runs at once (default 4). One RapidOCR engine needs about 1.2-1.3 GB on a full page, so 4 workers peak around 1.6 GB. On hosts with less than 2 GB of memory, set it to 1.

### Not changed, on purpose

- **RapidOCR's internal 2000 px resize is kept.** It is the main memory cost, but shrinking it loses small print. Token recall on a degraded 5 pt lab-report scan was 0.998 at 2000 px, 0.946 at 1400 px and 0.839 at 1200 px. Medical and financial reports carry 5-6 pt footnotes and reference ranges.

## 1.8.8 (2026-11-19) — Security: size, page and time limits now apply before any page is read (GHSA-332c-cq58-rx3x)

### Security

- **Four MCP tools read every page of a PDF with no size limit, page limit or timeout.** `get_pdf_metadata` and `analyze_pdf` called `classify()`/`audit_document()` directly. `extract_streaming` (via `process_streaming()`) and `verify_extraction` with caller-supplied `extracted_text` (via the verifier's source read) did the same. A high-page-count PDF could tie up a CPU core in the MCP server for minutes, with no upper bound, because the 500 MB file limit was never checked on these paths either. Availability only: no code execution and no file access outside `PDFMUX_ALLOWED_DIRS`. Reported privately by @arpitjain099.
  - **`process()` was only partly protected.** It checked the page count only after `classify()` had already walked every page, so it paid the full cost before rejecting the file.
  - **Fix:** a single guard, `pipeline.check_resource_limits()`, enforces `PDFMUX_MAX_FILE_SIZE_MB` and `PDFMUX_MAX_PAGES` before any per-page work, on all five entry points. It reads the page count from the page tree only (no page is loaded), which takes about 8 ms on a 20,000-page file, compared with 2.6 s for `classify()`. The two triage tools also run under the hard `PDFMUX_TIMEOUT` deadline through `pipeline.run_bounded()`. `analyze_pdf` now raises the same "File not found" error as the other tools.
  - Tests: `tests/test_resource_limits.py`. Each entry point is asserted to reject an oversized file **without** calling `classify()`/`audit_document()`, and a separate test checks that a stalled `classify()` returns control at the deadline.

## 1.8.8 (2026-11-19) — captioned scans are routed to OCR instead of being called digital

### Fixed

- **A scanned page carrying a printed letterhead was classified `digital` and never OCR'd.** `detect.py` decided digital-vs-scanned on character count alone — `elif text_len > 50: digital` — with no reference to how much of the page was image. Real scans routinely carry a letterhead, stamp, reference number or "Page 1 of 4" footer rendered as genuine text, trivially clearing 50 characters. Those pages were routed to the fast path, and extraction returned **the caption where the document body should have been**.
  - **This is the silent-failure mode the package exists to surface, and it outranked the documented remedy.** The known fix for empty extractions is installing `pdfmux[ocr]` — but that does nothing here, because the page never reaches the OCR stage to begin with. A user with OCR correctly installed still got the caption.
  - **`is_graphical` did not rescue it.** That rule needs `image_count >= 1 and text_len < 100`, so it covered only the 50-100 character band and gave up above it.
  - **The discriminator is text-*area* coverage, not character count** — and it has to be, because character count cannot separate the two cases that matter. A scan with a 1000-character letterhead and an OCR'd "searchable PDF" with a 1000-character text layer are identical by length; they differ in whether the text *spans the page*. Measured on the fixtures in `tests/test_detect_captioned_scan.py`: captioned scans 0.003-0.083, searchable PDFs 0.120, native text 0.179. A page is now called a captioned scan when images cover ≥75% of it and its text blocks span <10%.
  - **The cliff was hard and exact.** A parametrized sweep over caption length classifies correctly at 0/20/40/50 characters and failed at 60/80/120/300/600/1200 before this change — all six now pass, and the searchable-PDF, native-text, blank-scan and small-logo cases are pinned in both directions so the fix cannot over-correct branded invoices into the OCR path.
  - **Cost is ~1% on classification** (71.69 → 72.43 ms/doc, median of 7 passes over a 24-document corpus): the geometry work runs only for pages that already have >50 characters *and* at least one image, so ordinary digital pages are untouched. Note the module docstring already claimed it inspected "embedded images (count + **coverage area**)" — the coverage half had never been implemented.

## 1.8.8 (2026-11-19) — `pdfmux convert -v` reports page progress on long documents

### Fixed

- **A multi-hour convert printed nothing, even with `-v`.** Reported in `NameetP/pdfmux#15`: a ~5000-page manual ran for 8 hours with no sign of whether it was progressing or stuck. `-v` only enabled INFO logs, and none of the three long-running stages logged per page.
  - **Fix:** the extract, audit, and OCR stages now emit throttled INFO lines through the `pdfmux` logger — `Extracting: 1500/5000 pages`, `Auditing: 1500/5000 pages`, `OCR: 37/412 pages`. Every page is reported on documents of 20 pages or fewer (100 for OCR, where each page costs seconds); above that, roughly every 2% (never more often than every 5 pages), and the last page always closes a stage with an unambiguous `N/N`. A 5000-page document produces about 50 lines per stage, not 5000. New module `pdfmux/progress.py` holds the cadence rule.
  - **The fast extractor is now windowed (50 pages per `pymupdf4llm.to_markdown` call), the same window `audit_document` has always used.** Previously it made one monolithic call for the whole file, so on a 5000-page document nothing at all could be reported until that call returned, and the whole file's chunks sat in memory at once. Pages are yielded in the same order with the same per-page text; a `pages=` subset is honoured as before (now sorted and de-duplicated). If `pymupdf4llm` ever returns fewer chunks than requested for a window, the shortfall is logged as a WARNING and the affected pages fall through to the existing raw-fitz fallback — a page is never silently dropped.
  - **Why logging and not a callback:** on Linux the extraction runs inside a forkserver child under the hard timeout (`_timeout.py`). A progress callback handed across that boundary would never update the parent process; a log record written to the inherited stderr does.
  - `--verbose` help text now says it includes per-page progress. Default (non-`-v`) output is unchanged: progress is INFO, and the default level is WARNING.

### Added — tests

- **`tests/test_progress.py`** (15 cases): cadence rule (small docs every page, large docs ~2% with a floor of 5, last page always reports, zero/negative never report, per-stage override); fast-extractor windowing on a generated 120-page PDF (every page yielded once, in order, carrying only its own marker text; seamless at the 49/50 and 99/100 boundaries; `pages=` subset honoured; three progress lines at 50/100/120; a monkeypatched short chunk list recovers every page through the raw fallback and logs the WARNING; a 5-page document still makes one call and reports once); audit progress on the same 120-page PDF; OCR progress (every page up to 100, failures still counted as done, 250 pages throttled to 50 lines).

## 1.8.8 (2026-11-19) — `pdfmux verify` can opt in to catching a numeric literal that silently vanished from a page

### Added

- **New opt-in flag: `pdfmux verify --check-numeric-literals`** (default off, zero effect unless passed). Raised as a scope question in `NameetP/pdfmux#41`: a careful synthetic repro showed `verify --strict` return `PASS` with no page flags after a 13-digit revenue figure (`"1,348,243,150"`) was deleted from an otherwise page-aligned JSON extraction — that page's alignment (`0.85`) and coverage (`0.7864`) were both comfortably above the existing `LOW_ALIGNMENT_THRESHOLD`/`LOW_COVERAGE_THRESHOLD` gates, which score lexical token overlap, not "did this specific number survive."
  - When passed, each page gets a conservative, format-normalizing comparison: numeric literals (thousands-grouped integers, decimals, or bare runs of 4+ digits) are counted in the source page text and in the extracted page text for that **same page**, independently. If a literal's source-page count exceeds its extracted-page count, the page gets a new `numeric_literal_review` flag and a `REVIEW` verdict (never `FAIL` on its own), with a structured `numeric_literal_findings` entry per page naming the literal (raw + normalized form), source count, and extracted count — presence/count only, no claim about which row/column/period the value belongs to.
  - **Format-normalized by design**, per the issue's own request: `"1,348,243,150"`, `"1348243150"`, and `"1,348,243,150.00"` all normalize to the same comparison value, so reformatting alone never raises a finding. Counting is **per page**, so a value repeated across pages (e.g. a running total on p.1 and p.2) with only one page's occurrence dropped flags only that page.
  - **Strictly opt-in and backward-compatible — default `verify`/`verify --strict` behavior is byte-identical to before this change** for any caller that does not pass the new flag. `verify_extraction()`, `verify_batch()`, and `verify_with_engine()` all gained a `check_numeric_literals: bool = False` keyword for library callers.
  - Published to PyPI in 1.8.8 (2026-11-19). (This line said "not yet published" until 2026-11-24; the flag has been on PyPI since 1.8.8.)

### Added — tests

- **`tests/test_verifier.py`** gained 24 cases across `TestNumericLiteralNormalization`, `TestNumericLiteralReviewPerPage`, `TestNumericLiteralReviewRepro`, and `TestNumericLiteralReviewCLI`. `TestNumericLiteralReviewRepro` rebuilds the reporter's own repro shape (a one-page financial PDF, 5 then 8 `label: value` rows) with pymupdf's own text insertion — this file's existing PDF-fixture convention — instead of the reportlab generator in the issue body, so no new test-only dependency is introduced. Covers: intact extraction (no finding either way), one literal deleted (REVIEW only with the flag on, unchanged `PASS` with it off), a whole row deleted (every dropped literal flagged, not just the first), a value repeated across two pages with only one page's occurrence dropped (no false positive on the untouched page), and a pure formatting difference (never flagged).

## 1.8.8 (2026-11-19) — `pdfmux-mcp` (npm) no longer silently serves a stale pdfmux

### Fixed

- **The `npx -y pdfmux-mcp` wrapper accepted any already-importable `pdfmux`, even one below its own declared `PDFMUX_MIN_VERSION`.** Reported as "MCP server mode produces garbled Korean text while the CLI works correctly on the same PDF" (`NameetP/pdfmux#10`): the wrapper's `python3`/`python` can resolve to a different environment than the one backing the user's own `pdfmux` CLI binary, and the old check (`isPdfmuxInstalled`) only asked "does `import pdfmux` succeed," never "is it new enough." A stale install on that other environment runs silently instead of the version the wrapper advertises installing.
  - **Fix:** `npm-wrapper/index.js`'s `getInstalledVersion()` + `versionAtLeast()` compare the resolved environment's actual `pdfmux.__version__` against `PDFMUX_MIN_VERSION` and reinstall/upgrade when it falls short, same as the already-correct "not installed at all" path.
  - Not yet published to npm — `npm view pdfmux-mcp version` still serves `1.4.0` with this fix unreleased; publishing is a Tier-2 founder action, same gate as a PyPI release.

## 1.8.8 (2026-11-19) — table cells no longer depend on what pymupdf4llm did to PyMuPDF

### Fixed

- **`find_tables().extract()` could read "37.50" as `3750`: a silent 100x on every amount, decided by import order.** Importing `pymupdf4llm`, which `import pdfmux` does, calls `pymupdf.TOOLS.unset_quad_corrections(True)` process-wide. From then on, until something calls `pymupdf4llm.to_markdown()` (which happens to reset `pymupdf.table.FLAGS`), `extract()` on a ruled table returns `"3750\n."` for `37.50` and `"Card0"` for `Card 0`. After whitespace cleanup that is the number 3750. A running-balance check cannot catch it, because the error is uniform. Verified on PyMuPDF 1.27.1 / pymupdf4llm 0.3.4.
  - **Who was exposed:**
    - `extractors/fast.py` (`--quality fast` with tables) was correct only because `to_markdown()` runs first on that path, an accident of ordering.
    - `segment.py`'s `_detect_table_regions` was broken whenever pymupdf4llm had been imported. Its text only fed a log line inside the pipeline, but `detect_segments` is importable library code.
    - No user-facing `pdfmux convert` output was found to be wrong; this removes the trap before something calls these paths in a different order.
  - **Fix:** new `pdfmux/table_cells.py` `table_cell_texts(page, table)` reads each cell through `page.get_textbox(cell_rect)`, which returns the laid-out text in every global state. `fast.py` and `segment.py` use it instead of `extract()`.

### Added

- **`tests/test_table_cells.py`** (4 cases). It puts PyMuPDF into the exact post-import state (quad corrections off, no `to_markdown()` yet) and asserts the helper, the fast extractor's structured tables and segment text are exact.
  - A sentinel test records that upstream `extract()` is corrupted in that state, and skips itself if PyMuPDF ever fixes it.
  - Both call-site tests **fail on the previous code**: checked by reverting the fix.

## 1.8.8 (2026-11-19) — JSON output no longer collapses a multi-page document to one page

### Fixed

- **`--format json` silently returned the whole document as a single page.** The output advertised `page_count: 88` but `pages` was a list of **length 1** holding the entire document as one blob — so the per-page `text` + `ocr` structure, the whole reason the JSON format exists, was lost for every multi-page document. Root cause: `formatters/json_fmt.py` rebuilt the per-page array by splitting the already-joined `content` string on a `"\n\n---\n\n"` separator, but the pipeline joins pages with `"\n\n"` (`pipeline.py:326`) and drops empty pages while doing so — the separator is never present, so the split always fell through to `pages = [text]`. Silent, plausible-looking, and wrong: exactly the failure mode this package exists to surface.
  - **Fix: the pipeline now threads the real `PageResult` list to the formatter** (`format_json(..., page_entries=...)`) instead of asking it to reverse-engineer page boundaries from a lossy joined string. `pages` now has one entry per source page — `{"page": <1-indexed>, "text": ..., "ocr": <bool>}` — including empty pages (a consumer can now see that pages 6/14/28/54 were blank), with `len(pages) == page_count`.
  - The separator-split path is **kept as a fallback** for standalone callers that only have a joined string, so importing `format_json` directly still works.
  - No schema change (`schema_version` stays `1.1.0`) — this restores the per-page contract the schema already documented. Confidence scoring is untouched: `eval/run_eval.py` scores are byte-identical and `eval/calibrate.py` still reports precision **1.00** / recall **0.82**.

### Added

- **`tests/test_json_formatter.py`** (5 cases) — pins that supplied `page_entries` are authoritative, that a `"\n\n"`-joined `content` is never re-split into one page, that the separator fallback and single-blob fallback still work, and that control characters are stripped from per-page text.
- **`test_process_json_per_page_not_collapsed`** in `tests/test_pipeline.py` — end-to-end regression asserting `len(pages) == page_count` on the 5-page fixture.

## 1.8.8 (2026-11-19) — stop the heading detector from shredding display-type pages

### Fixed

- **Font-size heading detection turned magazine/report layouts into a wall of H1s — the exact silent-garbage failure pdfmux exists to catch, pointed at itself.** On a real 88-page document (Knight Frank *Wealth Report 2025*) `pdfmux convert` promoted **655** lines to `#` headings and still reported **97% confidence**. The masthead rendered as ~16 stacked H1s (a single email became three: `# CONTACTS firstname.` / `# familyname@` / `# knightfrank.com`), and display-type standfirsts were split one-heading-per-wrapped-line (`# affecting how you live, work,` / `# invest and give back`). Root cause: `_assign_levels` promotes any line `>= body_size * 1.2`, but on a sparse cover/masthead the most-common font by character count is a small caption/legal font, so `body_size` is under-estimated and nearly every display line clears the bar — with no page-level sanity check that the heuristic had failed.
  - **Three high-precision, generalizable guards, applied in `_clean_false_headings` so both the injection path and the extractor-provided (early-exit) path are covered — none tuned to specific strings:**
    - **Lowercase-start / mid-phrase demotion** (`_looks_like_heading`): a real title never begins with a lowercase letter, nor ends on a dangling `,` `;` `:` `–` `&` or function word (`and`, `to`, `of`, `the`, …). Kills the wrapped-prose lines (`their exposure to real estate, a sector they`, `Retrofitting and`).
    - **Page-saturation guard** (`_desaturate_headings`): when ≥6 lines *and* ≥50% of a page's content lines are headings, the census is unreliable for that page — emit no headings rather than confident garbage. Clears the masthead entirely.
    - **Heading-run collapse** (`_collapse_heading_runs`): a run of ≥5 back-to-back headings with no intervening body prose is a list/table/menu, not an outline — demoted to text. Country/asset tables stop rendering one-H1-per-row.
  - **Net effect on the report: 655 → 379 headings**, with the masthead, split email, and shredded standfirsts gone. Legitimate sub-headings that head real paragraphs (country names over their visa write-ups) are *kept* — the run-collapse only fires on prose-free runs.
  - **Zero eval regression:** `eval/run_eval.py` scores are byte-identical to the committed baseline; `eval/calibrate.py` still reports precision **1.00** / recall **0.82**. Full suite green (759 passed).

### Added

- **`TestOverInjectionGuards` in `tests/test_headings.py`** — 8 cases pinning the three guards, with real-heading survivors (`Introduction`, `Our contributors`, `ESG top picks`) asserted alongside the demoted false positives, drawn from the Wealth Report fixtures.

## 1.8.8 (2026-11-19) — port the MCP server to mcp 2.x; retract "Gemma 4"; drop the phantom `pdfmux[arabic]` extra; de-flake the CLI tests

### Changed — **breaking for the `[serve]` extra**

- **`pdfmux[serve]` now requires `mcp>=2.0.0`, and drops support for mcp 1.x.** mcp 2.0.0 deleted the `mcp.server.fastmcp` submodule that `mcp_server.py` and `mcp_extract.py` imported, so every fresh install of the extra broke with `ModuleNotFoundError: No module named 'mcp.server.fastmcp'`. The previous "fix" (commit `6a4f78a`) was an upper-bound pin — `mcp>=1.0.0,<2.0.0` — which does not fix anything, it defers: the port still has to happen, and until it does, every dependabot bump re-reds CI and gets closed again. This ports the code instead. `FastMCP` → `mcp.server.mcpserver.MCPServer`, which is a near drop-in: same `.tool()` decorator, same `.run(transport=…)`, same `name` / `instructions` constructor kwargs, same `_tool_manager` registry. Nothing in pdfmux's own API changed — `run_server()`, `run_http_server()` and the module-level `mcp` object all keep their names and signatures. Users pinned to mcp 1.x must upgrade; that is the deliberate trade for ending the loop.
- **HTTP bind address now travels as a `run()` kwarg, not through `mcp.settings`.** This is the part the pin hid, and it is a real runtime break rather than an import error: mcp 2.x's `Settings` model no longer carries `host`/`port`, so `mcp.settings.host = host` raises `ValueError: "Settings" object has no field "host"`. A pure import-path swap would have imported cleanly, passed the existing tests (which only assert `run_http_server` is callable) and then crashed on the first `pdfmux serve --http`. Both servers now call `mcp.run(transport="streamable-http", host=host, port=port)`. Verified end-to-end, not just by assertion: the HTTP server binds and answers a real `initialize` handshake on `/mcp`, and both stdio entry points (`pdfmux serve`, `pdfmux-extract`) complete one over stdin.

### Added

- **`test_server_uses_the_mcp_2x_import_surface`** — asserts both server instances are `mcp.server.mcpserver.MCPServer`. Fails with a message naming the dependency when the installed `mcp` is <2.0.0, so a re-pin surfaces as a test failure that says why, rather than as a collection-time `ModuleNotFoundError` that reads like an environment problem. A comment on a pin is not a guard.
- **`test_run_http_server_passes_host_and_port_to_run` / `test_run_http_server_defaults_to_loopback`** — assert the bind address reaches `run()`, deterministically, without binding a socket. Both were confirmed to **fail** against the old `mcp.settings.host` form before being kept — a guard verified only in the passing direction is not a guard. The loopback default (`127.0.0.1`, overridable via `PDFMUX_HTTP_HOST`) is now covered too, so the safer-bind behaviour cannot silently regress to `0.0.0.0`.

### Fixed

- **`pdfmux/arabic.py` told users to run `pip install pdfmux[arabic]`. That extra has never existed.** Both the module docstring and `fix_bidi_order`'s docstring carried the hint, and it is worse than a typo in two compounding ways: pip accepts unknown extras **silently**, so the command succeeds and installs nothing; and `python-bidi` is already a **core** dependency, so RTL reordering was working the whole time. A reader hunting a BiDi problem would run the command, see success, see no change, and conclude BiDi was broken.
- **A missing `python-bidi` no longer fails silently.** `fix_bidi_order` caught `ImportError` and returned the text unchanged with no signal. Because `python-bidi` is core, that branch means the install is broken — and its output is Arabic in storage order: reversed, but entirely plausible-looking to anyone who does not read Arabic. Silent, plausible, wrong output is the failure mode this package exists to surface, so it should not be the one path that ships it. It now logs a warning naming the real cause (broken install, not a missing extra) and still returns the text rather than raising, so a degraded environment does not become a hard failure on documents that may contain no Arabic at all. Cached so it warns once per process, not once per page.

- **The test suite was implicitly a performance test, and flaked because of it.** `pipeline.EXTRACTION_TIMEOUT_S` is read from `PDFMUX_TIMEOUT` **at import time** (default 300s), so every test driving the CLI inherited a wall-clock dependency on whatever machine ran it. `pdfmux analyze` calls `process(quality="standard")` — the full BALANCED chain, loading Docling / Marker / opendataloader — so a one-page synthetic fixture takes 30-40s idle, and on a contended machine it crept past the deadline. Two full-suite runs of byte-identical code disagreed: 762 passed vs 2 failed.
  - **Measured blast radius, not just the file that flaked:** running each CLI test file under `PDFMUX_TIMEOUT=1` shows the latent dependency in **four** files — `test_analyze` (3), `test_cli` (4 of 9), `test_diff` (5 of 6), `test_watch` (2 of 3). `test_audit_cli`, `test_estimate`, `test_manifest_verify`, `test_profiles`, `test_streaming` and `test_verifier` are clean. The fix therefore lives in `conftest.py`, not in the one file that happened to surface it.
  - An autouse fixture now pins `EXTRACTION_TIMEOUT_S` to 1800s. It patches the **module attribute**, not the environment variable — setting `PDFMUX_TIMEOUT` from inside a test does nothing, because the constant is already computed by then. `test_timeout_isolation.py` still overrides it locally with a sub-second value, so the wedged-extractor path stays covered.
- **A timed-out CLI test now says so.** These tests asserted `result.exit_code == 0`, which reports `assert 1 == 0` and cannot distinguish "the command is broken" from "extraction timed out on a busy machine" — that ambiguity is what made the flake expensive to diagnose. The new `assert_cli_ok` helper surfaces the exit code, the underlying exception, and the captured CLI output, and names the timeout explicitly (reporting the value **in force**, not the pinned constant, since a test may have overridden it).

- **Every user-facing surface called the Gemma backend "Gemma 4". It serves Gemma 3.** `providers/gemma.py` has always set `default_model = "gemma-3-27b-it"` and advertised exactly two models, `gemma-3-27b-it` and `gemma-3-12b-it` — but the README, `docs/ARCHITECTURE.md`, the `pdfmux doctor` recommendation in `cli.py`, the `ROUTING_MATRIX` comments, two test docstrings, and the 1.8.7 changelog entry all said Gemma 4. The docs were renamed ahead of the code and nothing caught it.
  - **The tell was internal, not external:** the README's provider table read `| Gemma 4 | 27B IT, 12B IT |`. Gemma 4 has no 27B size (its sizes are E2B, E4B, 12B, 26B A4B, 31B) — 27B is a Gemma 3 size. The row named one generation and listed the other's sizes.
  - Not cosmetic. The README told Arabic users their pages route through a model pdfmux never requests, and the claim had propagated to the public blog, which repeated "Gemma 4 27B" — a model that exists in neither generation's lineup.
- **Corrected the Gemma per-page cost in the README: `~$0.005/page` → `~$0.0002/page`.** The figure was ~27x the provider's own estimator. `GemmaProvider.estimate_cost()` computes $0.000185/page from its declared rates (460 input + 500 output tokens at $0.075/$0.30 per Mtok); the README asserted a number nothing in the code produces.
- **Fixed a broken install command in the README's Arabic section.** It read `pip install "pdfmux[arabic,llm-gemma]"`. Neither extra exists — `pip install` accepts unknown extras silently, so a reader following the Arabic quickstart installed *nothing* and believed they had enabled Gemma vision OCR. The Gemma provider imports the `openai` SDK, so the correct extra is `llm-openai` (also included in `llm-all`).

### Added

- **`test_no_install_instruction_names_a_nonexistent_extra`** — every `pip install pdfmux[...]` across `src/`, the README, and `docs/` must resolve to a real extra in `pyproject.toml`. This defect class has now shipped three times (`pdfmux[arabic]`, `pdfmux[arabic,llm-gemma]`, and `pdfmux[local]` on the blog) precisely because it fails silently at every layer. The check matches install *instructions* only, so prose that names a bad extra in order to rule it out still passes — a blunt scan would have been switched off, which is how the original hint survived.
- **`assert_cli_ok` in `tests/conftest.py`** — shared helper for CLI-driving tests, plus an autouse fixture pinning the extraction timeout (both described above).

### Notes

- **Gemma 4 is real and is on the Gemini API** — `gemma-4-31b-it` and `gemma-4-26b-a4b-it` ([Google's docs](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api)). Adopting it here was deliberately *not* bundled into this fix: the OpenAI-compat path this provider uses is undocumented for those IDs, and the pricing constants and `max_input_tokens` would both need re-verification against a live key. Doing the rename without that verification is the same defect in the other direction. The requirements are recorded in the `providers/gemma.py` module docstring.
- `scripts/release-gate.sh` now fails when a shipped artifact claims "Gemma 4" while the provider's model IDs say `gemma-3-`, so this specific drift cannot ship again.

## 1.8.7 (2026-07-27) — Arabic routing actually routes; table truncation is detected

### Fixed

- **Arabic documents were never routed to an Arabic-capable backend.** `_classify_to_page_type` has always returned `"arabic"` for them, but `ROUTING_MATRIX` had no `"arabic"` rows, so every Arabic document fell through to `DEFAULT_CHAIN` — whose BALANCED arm is `("opendataloader", "pymupdf")` and never reaches an LLM. **The route was computed and then thrown away.** That contradicted the comment at `pipeline.py:527` ("PyMuPDF/RapidOCR are unsuitable on Arabic-heavy docs") *and* the README's documented behaviour ("route Arabic pages through Gemma 4 instead of PyMuPDF") — which was therefore untrue. Added `("arabic", …)` rows: ECONOMY stays free (`pymupdf`, with BiDi applied post-extraction as before); BALANCED and PREMIUM lead with `llm`, which resolves to the best available provider — the Gemma provider is the only backend advertising an `arabic` capability — and fall through to `pymupdf` when none is configured, so nothing breaks without an API key.

### Added

- **`table_truncated` — a new verifier flag for tables that survive but lose most of their rows.** GT-0 measured this blind spot: `_has_table` tests *presence*, so a table cut from 40 rows to 3 still has ≥2 pipe rows and passes. The new check compares cardinality both document-wide and for the largest contiguous table block — the block test is what catches truncation of one table among several, where the document-wide total barely moves.
  - **⚠️ RETRACTED 2026-07-27, same day.** The "7 of 7" figure first published here was measured the wrong way and is **false for the product's actual path**. It applied the seeding rule to the hand-written ground-truth Markdown and tested the flag directly. But `verify_extraction` compares an extraction against the source **re-derived from the PDF** — and that re-derived text usually contains *no Markdown pipe-table markup at all* (measured: **0 pipe rows** for both `bls-empsit` and `irish-census-1926`, versus 11 and 7 in their hand-written GT). With zero source rows the `>= 4` guard never passes, so the check cannot fire.
  - **The honest number, measured end-to-end with `validate_verifier.py` on pdfmux 1.8.7:** of **4 applicable seeded truncations, 1 is detected** — a **75% false-negative rate**, against 80% before the flag existed. Still missed: `arxiv-2203.02155-instructgpt`, `bls-empsit`, `irish-census-1926`. **Table completeness should be treated as unsolved.** The flag only helps when the source itself is Markdown (e.g. `--extracted` Markdown-vs-Markdown), not when the source is a PDF.
  - Run over 23 of the 24 corpus documents; `gao-24-106214` could not be fetched (gao.gov returns 403 to automated fetch regardless of User-Agent, and it has no Wayback capture). `bls-empsit` was recovered from a Wayback snapshot whose sha256 matches the pin exactly.
  - **Purely additive.** `_has_table`, `table_integrity`, and all five pre-registered GT-0 thresholds are byte-identical, so the published FP/FN figures remain valid for every signal they measured. A page that would have passed now surfaces as `review`, never as a new hard failure.

## 1.8.6 (2026-07-27) — retract "#1 free": the engine ahead of us is also free

### Fixed

- **Retracted a false benchmark claim.** Every pdfmux surface described `opendataloader-hybrid` (0.909, the one engine scoring above pdfmux) as "the paid hybrid engine" and claimed pdfmux was **"#1 free"**. Both are wrong. `opendataloader-pdf` is **Apache-2.0** (~28k stars) and the benchmark's hybrid mode is `hybrid="docling-fast"` — no API key, no token, no network call in the adapter. The top-scoring engine is free and open source, so "#1 free" was not imprecise, it was false. The README table also labelled it `Commercial | API`; corrected to `Apache-2.0 | No`.
- The defensible claim, used everywhere now: **0.903 overall — #2 of the 8 engines measured.** Docs-only; no code changes.
- `scripts/release-gate.sh` now fails on `#1 free`, `#1 among free` and `paid hybrid engine`, so this specific claim cannot ship again.

## 1.8.5 (2026-07-27) — correct the benchmark score in the PyPI summary

### Fixed

- **The PyPI Summary cited a superseded benchmark score (0.905).** The reproduced result for the current engine is **0.903** (#2 of all tools, #1 free on opendataloader-bench). The long description already said 0.903, so the package page contradicted itself on the line most developers read first. Docs-only — no code changes.
- Added `scripts/release-gate.sh`, which runs against the **built wheel** before upload and fails on: banned claims and dead links in the metadata *or* the shipped code, a superseded benchmark score presented as pdfmux's, a Summary whose score disagrees with the canonical one, and a hardcoded `__version__`. Each of those checks exists because that exact defect shipped: 1.8.1 (unverified benchmark claim), 1.8.3 (version drift into signed manifests), 1.8.4 (this).

## 1.8.4 (2026-07-27) — report the right version

### Fixed

- **`pdfmux.__version__` was hardcoded and had drifted.** 1.8.3 shipped to PyPI reporting itself as `1.8.2`: `pyproject.toml` was bumped, the literal in `__init__.py` was not. It is now derived from the installed package metadata (`importlib.metadata.version`), so the two can never disagree again.
- Not cosmetic: `verifier.py` stamps this string into every certification manifest as the `tool` field, so a stale literal made a signed artifact misstate which engine produced it. `pdfmux --version` and `pdfmux doctor` were wrong for the same reason.

## 1.8.3 (2026-07-27) — verify-manifest + honest cloud pointers

### Added

- **`pdfmux verify-manifest <file>`** — verify a pdfmux Cloud Ed25519-signed manifest **offline**, with no pdfmux account and no network call. Verification is free and open (MIT) forever; only *generation* is paid. You should never need our permission to check our work.

### Fixed

- **Removed a dead link shipped in the CLI.** `pdfmux convert` and `pdfmux audit` pointed at `verifiedextraction.org`, which does not resolve (NXDOMAIN) — every interactive user was handed a broken URL. Both lines now point at real, live surfaces.
- The cloud pointer sold "a free dashboard", which is not a reason to leave your terminal. It now names the actual difference: a third-party-verifiable signed attestation a local install definitionally cannot produce.

### Fixed (previously unreleased)

- **Extraction timeout now hard-terminates a wedged extractor.** `PDFMUX_TIMEOUT` (default 300s) previously raised on schedule but could still hang the caller: a `ThreadPoolExecutor` cannot cancel a thread that is already running, and its context-exit blocks on `shutdown(wait=True)` until the native call returns — which, for a wedged PyMuPDF / OCR / Docling page, may be never. Extraction now runs under `pdfmux._timeout.run_with_timeout`: on Linux it forks a child and escalates `SIGTERM`→`SIGKILL` at the deadline (the wedged extractor is actually killed and its memory reclaimed — the path the cloud worker runs); on macOS / Windows, where forking after native libraries load is unsafe or unavailable, it falls back to a daemon thread so the caller is freed immediately and process exit is never blocked. Override with `PDFMUX_TIMEOUT_ISOLATION` (`auto` | `process` | `thread` | `off`). Still surfaces as the existing `OCRTimeoutError`. Resolves the portfolio-audit P1 finding.

## 1.8.2 (2026-07-16) — docs: honest positioning

Docs-only release (no code changes). Corrects the README / PyPI description: removes an unverified "#2 on opendataloader-bench" benchmark claim; replaces it with the real, git-dated 433-document customer batch (naive v1: 16 silently dropped, 11 with no log line → rebuilt: 433/433, 0 silent); aligns the patent-pending method description with `LICENSING.md` (drops the not-built "runtime calibration"; "ships in" → "reserved for"); and seeds the expanded proposition — Certify Anything: audit **any** extractor's output for silently-dropped pages.

## 1.8.1 (2026-07-16) — Certify Anything: audit any engine's extraction

Additive release. No breaking changes, no defaults change. Builds on 1.8.0.

### Added

- **`pdfmux verify` — Certify Anything.** Audit ANY extraction engine's output against the source PDF, not just pdfmux's own. Point it at a source PDF plus an external extraction (Reducto, Mistral OCR, LlamaParse, Docling, an in-house parser — anything) and it re-derives the source text with pdfmux's own audit pass, aligns the extraction to it, and scores every page for coverage, confidence, alignment, hallucination risk, table/heading integrity, and **silent drops** — the failure where the source page has real text but the engine returned nothing while reporting success.
  - **Public API** (`src/pdfmux/verifier.py`): `verify_extraction()` returns a single-document `CertificationManifest`; `verify_batch()` returns a `BatchCertification` — the "M pages silently dropped across N docs" report. Both re-exported from the top-level package.
  - **CLI** (`pdfmux verify`): single-doc and batch, table/json/markdown output, `--strict` CI gate (exits non-zero unless PASS), manifest + report file output.
  - **MCP tool** (`verify_extraction`, 7th tool in `pdfmux serve`): given a document path and an engine's extracted text, returns the per-page usable / silently-empty / recovered audit plus the "N of M pages silently dropped" summary.
  - Each manifest carries a tamper-evident SHA-256 content signature over its canonical body and an embedded, honest LIMITATIONS list (the certifier is lexical, not linguistic — it does not detect faithful paraphrase or translation).

### Fixed (honesty / hygiene, from the pre-launch pass)

- **`eval/build_fixtures.py` silently shipped a garbage Arabic fixture** — PyMuPDF's default font substituted notdef glyphs (middle-dots) instead of raising, so the "Arabic" fixture held zero Arabic codepoints and the eval reported success anyway (the exact failure pdfmux exists to catch). The generator now renders with a real Arabic font and self-verifies the glyphs survive extraction, raising rather than shipping garbage. The 3 regenerated Arabic PDFs are committed so CI needs no Arabic font.
- **`eval/README.md` + CHANGELOG published stale eval numbers** beside the broken harness. Corrected to the real current table, with an explicit caveat that the internal eval set is a small regression guard, **not** a benchmark — the sanctioned proof is the ARK 433-document batch.
- **`LICENSING.md` overclaimed.** It said the patent-pending decision-trace method "ships in pdfmux Cloud / Pro" (it ships nowhere yet) — corrected to "reserved for" — and listed a "runtime calibration loop" that exists in no product — removed. The MIT / patent boundary is unchanged.

### Licensing

This release remains **MIT in full**, consistent with `LICENSING.md`. Certify Anything reuses only pdfmux's shipped MIT audit layer (`score_page`, `audit_document`). The patent-pending decision-trace method — the persisted per-page decision trace, the monotonic repair guard, and the runtime calibration loop — is **deliberately not included** in this repository and is reserved for a separate commercial license.

## 1.8.0 (unreleased) — one-tool MCP extraction + CLI accuracy fixes

Additive release. No breaking changes, no defaults change.

### Added

- **`extract_pdf` MCP server** (`pdfmux-extract`, `src/pdfmux/mcp_extract.py`) — a single-tool MCP surface that takes a PDF path and returns extracted text, so MCP hosts can call one tool instead of composing several. Documented in `integrations/mcp-extract-pdf/README.md`.
- **Model cost × quality A/B harness** (`eval/ab_models.py`, `eval/build_ab_dataset.py`, `eval/ab_datasets/`) — compares extraction models on a fixed 20-document ground-truth set and reports accuracy against cost per MTok, so model selection is measured rather than assumed.
- **`use_cache` parameter on `extract_json()`** — set `use_cache=False` to force a real re-extraction and bypass the smart result cache.

### Fixed

- **`eval/run_eval.py --no-cache` was a dead flag.** It silently returned cached results, so an "uncached" eval run could complete in ~0.1s and report stale numbers. `use_cache` is now threaded through `extract_json()` into `process()`, and `--no-cache` forces a genuine re-run.
- **CLI advertised a free tier 10× larger than the real one.** The `audit` summary and the post-convert upsell both printed "Free 1,000 pages/mo"; the actual free-tier quota is **100 pages/month** (enforced in the Cloud API). Corrected to 100 in both places.
- **CLI pointed at a dead URL.** Both lines linked to `https://pdfmux.com/cloud`, which returns 404. Now `https://app.pdfmux.com`.

### Licensing

This release remains **MIT in full**, consistent with `LICENSING.md`. The patent-pending decision-trace method — the persisted per-page decision trace (including retained rejected candidates), the monotonic repair guard, and the runtime calibration loop — is **deliberately not included** in this repository and ships only in pdfmux Cloud / Pro under a separate commercial license.

## 1.7.0 (2026-05-22) — BREAKING: strict is now default

**This release changes default behaviour on `pdfmux convert`.** Existing pipelines that relied on warn-only confidence handling need one of: (a) pass `--no-strict` to restore 1.6.x behaviour, (b) raise extraction quality so all documents score ≥ 0.75 confidence, or (c) lower `--min-confidence` below the documents your real corpus produces.

### Breaking

- **`--strict` is now ON by default.** Pass `--no-strict` to opt out. `pdfmux convert ./docs/` now exits 3 if any document's confidence falls below `--min-confidence`. Previously this only happened with explicit `--strict`.
- **`--min-confidence` default is now `0.75` (was `0.0`).** Combined with default `--strict`, this means: `pdfmux convert ./docs/` flips from "warn only, exit 0" to "fail the run if any document is below 0.75 confidence." Calibrated against the 50-fixture eval set at precision 1.00 (see release 1.6.3 notes).

### Migration

| Your 1.6.x command | 1.7.x equivalent |
|---|---|
| `pdfmux convert ./docs/` (warn-only) | `pdfmux convert ./docs/ --no-strict --min-confidence 0.0` |
| `pdfmux convert ./docs/ --strict --min-confidence 0.75` | `pdfmux convert ./docs/` (now the default) |
| CI: `pdfmux convert ./docs/ ; echo "exit=$?"` (always 0) | Same command now exits 3 on low-quality batches — fix at intake or pass `--no-strict` |

### Why now

The 433-PDF customer batch silent-failure incident (April 2026) that drove 1.6.1's `--strict` flag taught us that opt-in quality gates aren't enough — the failure mode is *forgetting to pass the flag*. 1.7 makes safe-by-default the actual default. Power users who want to ingest noisy corpora and triage downstream can still do that with one extra flag.

The VEM (Verified Extraction Manifest) spec also assumes strict default behaviour as the reference implementation. Cloud-side enforcement in pdfmux-cloud's worker depends on it.

### Unchanged

- All other CLI flags and behaviours.
- Library/programmatic API (`from pdfmux import convert`) — defaults match the CLI but can still be overridden per call.
- `pdfmux audit`, `pdfmux mcp`, `pdfmux watch`, `pdfmux diff` — no changes.

## 1.6.4 (2026-05-05)

Additive release. Two new things, no breaking changes, no defaults change. This is the OSS half of the **Verified Extraction Manifest (VEM)** standard — the `audit` command produces the comparison artifact that VEM 1.0 standardizes.

### Added

- **`pdfmux audit --against <other.csv|other.json> --on <pdf-dir>`** — diff your current extractor's output against pdfmux on the same PDFs.
  - Reads `--against` as either CSV (columns `filename,text` or aliases `file,content`) or JSON (`{filename: text}`).
  - Runs pdfmux on every PDF named in `--against` that exists in `--on`.
  - Computes per-document **word-set Jaccard overlap** between the two extractors.
  - Flags documents with `overlap < --overlap-threshold` (default `0.70`) **OR** `pdfmux_confidence < --confidence-threshold` (default `0.50`).
  - Writes a 7-column CSV: `filename, my_extractor_chars, pdfmux_chars, jaccard_overlap, pdfmux_confidence, recommendation, error`.
  - Exit codes: `0` everything clean, `2` usage error, `3` anything flagged (matches `--strict` convention).

  Use case: "diff our output against your current extractor on 100 of your own PDFs — if we agree on every document, you don't need us. If we disagree on more than 2%, those are the silent failures already in your pipeline." This is the public artifact behind the [VEM 1.0 spec](https://verifiedextraction.org/spec/v1).

- **OSS → cloud funnel-upsell line** on `convert` completion. A single `[dim]`-styled line prints to stdout after a successful conversion, pointing to the free tier and the open VEM spec. Suppress with `PDFMUX_NO_UPSELL=1`. Skipped automatically when stdout isn't a TTY (so it never pollutes piped output) and when writing to stdout via `--output -`.

### Tests

- `tests/test_audit_cli.py` — 8 tests covering CSV/JSON inputs, alternate column names, unsupported extensions, no-filename-overlap, empty directory, exit-code contracts, and the documented column set.

Test count: 678 passing (up from 670).

## 1.6.3 (2026-05-02)

Correctness patch — the bug behind the silent-failure incident that prompted 1.6.1. **No defaults change.** Every existing flag and CLI invocation behaves identically. Confidence numbers are now correct on documents where they were previously inflated.

### Fixed

- **`audit.compute_document_confidence` was returning 1.0 on documents with empty extractions.** The function did a content-weighted average of the per-page `confidence` value the extractor wrote at yield time — always `1.0` with the comment "audit will reassess". The reassessment never happened, so blank pages, HTML files renamed to `.pdf`, single-character bodies, and image-only pages with no OCR all returned document confidence `1.0`.

  Fix in `src/pdfmux/audit.py`: re-score every page with `score_page(p.text, p.image_count)` before averaging, and stop flooring the per-page weight at `1` (which let blank pages register full weight in the denominator).

  This is the bug behind the silent failures in [the 433-PDF batch retro](https://pdfmux.com/blog/when-our-own-pdf-extractor-failed-silently/). `--strict --min-confidence 0.20` (shipped in 1.6.1) could not catch the eleven silent failures because the audit didn't know the pages were empty.

### Added

- **`eval/` directory at the project root** — a self-contained confidence calibration harness:
  - `eval/build_fixtures.py` generates 50 labeled PDFs from a fixed seed (clean digital, multi-page, table-heavy, Arabic, 0-byte, HTML-as-PDF, heavily/lightly truncated, blank pages, micro-text, image-only-no-OCR).
  - `eval/run_eval.py` runs pdfmux on each fixture and writes `outputs/raw_scores.csv`.
  - `eval/calibrate.py` computes ROC and recommends thresholds at fixed precision targets (P >= 0.95 for the strict gate, P >= 0.80 for the warning gate).
  - `eval/README.md` documents the workflow and the May 2026 calibration result that drives the 1.7 default.

  The eval set was the instrument that surfaced the audit bug — without it, the bug was invisible. The first calibration run produced precision flat at 0.683 across every threshold, which is the smoking gun.

### Calibration headline (informational, not yet a default)

After the audit fix, on the 50-fixture eval set:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.50 | 0.849 | 1.000 | 0.918 |
| **0.75** | **1.000** | **1.000** | **1.000** |

`0.75` is the recommended default for `--min-confidence` when 1.7 ships breaking-default-strict on `pdfmux convert <dir>`. Not enabled by default in this release.

> Corrected 2026-07-16: the recall originally reported here (0.71) was an artifact of a broken Arabic test fixture whose generator silently emitted middle-dots instead of Arabic; `build_fixtures.py` now renders real Arabic and self-verifies. Numbers above are the corrected values. This is a small internal regression set, not a benchmark — see `eval/README.md`.

## 1.6.2 (2026-05-01)

Regression-guard release. No code behavior changes. Adds 11 contract tests for the real-world failure modes seen in the 433-PDF batch run that prompted 1.6.1.

### Added
- `tests/test_real_world_failures.py` — 11 behavioral-contract tests covering:
  - **Truncated PDFs** (the four `pypdf: Stream has ended unexpectedly` cases from the v1 batch). Pdfmux must either recover or raise — never silently return empty Markdown.
  - **Non-ASCII filenames** (CJK + full-width punctuation, e.g. `（原版）`). `extract_text` and `batch_extract` must accept these without shell-quoting issues.
  - **Arabic-only PDFs.** The BiDi pipeline must not crash on RTL text.
  - **0-byte files.** Must raise a named `PdfmuxError`, never silently return empty.
  - **HTML files renamed to `.pdf`.** Must error cleanly OR return text without HTML markup — never pass through `<html>...</html>` as if it were content.
  - **Missing files.** Must raise `FileError`, not bare `FileNotFoundError`.
  - **Batch isolation.** A bad file in `batch_extract` must yield an exception for that file without poisoning the rest of the batch.

Test count: 670 passing (up from 659).

## 1.6.1 (2026-05-01)

Field-driven patch release. Triggered by a real-world 433-PDF batch run where the first invocation silently dropped 16 documents — the exact failure mode pdfmux's brand promises to prevent. All changes are additive; no breaking defaults. The retro and full plan are at <https://github.com/NameetP/pdfmux/blob/main/CHANGELOG.md> and the corresponding [blog post](https://pdfmux.com/blog/).

### Added — surface signals that already exist
- **`pdfmux convert --strict --min-confidence FLOAT`** — exits with code `3` if any document confidence falls below the threshold. Exit codes are now documented: `0` ok, `1` runtime error, `2` usage error, `3` strict gate failed.
- **stderr WARNING line** for every document with confidence < 0.50, regardless of `--strict`. Makes silent low-quality batches visible in CI logs.
- **`manifest.json`** written to the output directory at the end of every batch `convert <dir>` run. Includes per-document confidence, extractor used, OCR pages, cost, warnings, and a confidence breakdown (high ≥0.80 / medium 0.50–0.80 / low <0.50). Schema v1.0.
- **`pdfmux.batch_extract(paths, **kwargs)`** — public Python API over `process_batch`. Use this instead of shelling out to `pdfmux convert` in a loop.
- **`pdfmux doctor --check <dir>`** — samples PDFs from a directory, classifies them, and recommends missing extras. Catches "23% of your batch is scanned, install `pdfmux[ocr]`" before you waste a batch run.
- **RapidOCR warnings translated** into pdfmux-namespaced INFO messages with file + page context. The bare `[RapidOCR] main.py:132: The text detection result is empty` lines are gone.

### Removed
- **`pdfmux.ml_headings` and `models/heading_classifier.pkl`.** The ML heading classifier required `sklearn` (not a base dep), printed `Failed to load ML heading model` 24+ times per batch, and produced no measurable lift over the heuristic font-size fallback. Net: -250 LOC, no behavior change on real-world PDFs.

### Fixed
- `pdfmux.__version__` was stale at `1.5.1`; now matches `pyproject.toml`.

### Docs
- README leads Python users with `batch_extract` for batch use cases.
- `pdfmux[ocr]` promoted from "optional extra" to recommended-default for any real batch.
- Note added: don't wrap pdfmux with your own pypdf/pdfplumber fallback — PyMuPDF tolerates malformed PDFs that pypdf rejects.

## 1.6.0 (2026-04-30)

### Added — Extraction backends
- **Mistral OCR** as a paid extraction backend ($0.002/page, 96.6% table accuracy on internal benches). Optional dep: `pdfmux[llm-mistral]`.
- **Marker** neural extractor (`pdfmux[marker]`) — strong on academic papers and dense layouts. Models cached as module-level singletons to amortize warm-up.
- **Gemma 3 27B IT** as a vision LLM provider via the GeminiAPI OpenAI-compat endpoint. Reuses `GEMINI_API_KEY`. Native Arabic OCR. (Published as "Gemma 4 27B IT" at the time; corrected 2026-07-27 — see the Unreleased entry. Gemma 4 has no 27B size.)

### Added — Arabic / RTL support
- **BiDi post-processing** for Arabic and Hebrew using `python-bidi`. Markdown-aware: preserves heading prefixes, list markers, and code fences while reordering RTL text.
- **Arabic detection** in the document classifier (samples first 20 pages). New `arabic` page type wired into the routing matrix → Gemma fallback chain.
- `has_arabic` flag on `DocumentResult`.

### Added — Caching & streaming
- **Smart result cache** keyed by `(file_hash, quality, format, schema)` at `~/.cache/pdfmux/results/`. 30-day TTL, 1 GB max, LRU eviction. New `--no-cache` and `--clear-cache` flags.
- **Streaming extraction** as NDJSON events (`classified` → `page` → `warning` → `complete`). New `pdfmux stream` CLI command and `extract_streaming` MCP tool.

### Added — Developer experience
- **Configuration profiles** at `~/.config/pdfmux/profiles.yaml`. Built-ins: `invoices`, `receipts`, `papers`, `contracts`, `bulk-rag`. New `pdfmux profiles list/show/save/delete` sub-commands and `--profile` flag on `convert`.
- **Watch mode**: `pdfmux watch <dir>` auto-converts new and changed PDFs (via `watchdog`).
- **Cost estimation**: `pdfmux estimate <pdf>` predicts cost before running.
- **Diff command**: `pdfmux diff a.pdf b.pdf` produces a Levenshtein-style comparison of two extractions.
- **Better error messages** — every `PDFMuxError` carries `.user_message`, `.suggestion`, and a copy-pasteable `.reproduce_cmd`.
- **Retry with backoff** — `@with_retry(max_attempts=3, backoff_base=2.0)` decorator applied to every LLM provider's `extract_page()`. Honors `Retry-After` headers.

### Tests
- 9 new test modules. **659 tests passing** (3 skipped) — up from 481.

## 1.5.2 (2026-04-26)

GEO metadata refresh: keywords, description, README opener tuned for AI-engine surfacing. No code changes.

## 1.5.1 (2026-04-17)

### Added
- MCP Registry ownership marker (`mcp-name: io.github.NameetP/pdfmux`) in README so the package can be claimed on registry.modelcontextprotocol.io. Unblocks aggregator ingest across PulseMCP and other downstream MCP directories.

### Notes
- Metadata-only release. No runtime, API, or benchmark changes vs. 1.5.0.

## 1.5.0 (2026-04-05)

### Changed
- **Benchmark score: 0.900 -> 0.905** (+0.5%) on opendataloader-bench. Now within 0.4% of the paid #1.
- **Table score (TEDS): 0.887 -> 0.911** (+2.7%) — image table OCR extracts tables embedded as images using RapidOCR with spatial clustering for row/column reconstruction.
- **Heading score (MHS): 0.844 -> 0.852** (+0.9%) — ML heading classifier (sklearn GradientBoosting, 212KB) as fallback when font-size heuristics find nothing. Consecutive heading merge ("# III." + "# Regulatory..." → "# III. Regulatory..."). Digit page-number filter using y-position.
- **Reading order (NID): 0.918 -> 0.920** — minor improvements from heading cleanup.
- 98 docs improved, 3 regressed across the 200-doc benchmark.

### Added
- `src/pdfmux/image_table_ocr.py` — OCR-based table extraction from image regions. Renders image at 300 DPI, runs RapidOCR, clusters text boxes into rows/columns, outputs markdown pipe table. Safety filters: 50%+ fill rate, 50%+ numeric density.
- `src/pdfmux/ml_headings.py` — ML heading classifier using sklearn GradientBoosting on 12 font features. Used as fallback when heuristic detection finds zero headings.
- `src/pdfmux/models/heading_classifier.pkl` — trained model (212KB, doc-level cross-validated).

## 1.4.0 (2026-03-23)

### Added
- **OpenDataLoader extractor** — integrate OpenDataLoader-PDF (by Hancom) as a backend extractor. Best-in-class reading order (0.94 NID) and table accuracy (0.93 TEDS). Auto-selected in standard mode when installed. Install with `pip install pdfmux[opendataloader]`. Requires Java 11+.
- New `pdfmux doctor` check for OpenDataLoader availability.
- New `pdfmux bench` row for OpenDataLoader comparison.
- pdfmux now acts as an **orchestrator** — automatically routes to the best available extractor per document type rather than being a single extraction engine.

## 1.3.0 (2026-03-21)

### Changed
- **Benchmark score: 0.867 -> 0.900** (+3.7%) on opendataloader-bench (200 real-world PDFs). Now #2 overall, beating docling (0.877) and every other open-source extractor.
- **Heading detection overhaul** — TOC page cleanup strips false headings from Contents pages. Sentence-ending filter prevents body text promotion. Soft heading fallback for docs with subtle font-size signals. Equation and running-header filters. Page-number filter.
- **Heading score (MHS): 0.739 -> 0.844** (+14.2%) — beats all extractors including paid tiers.
- **Reading order (NID): 0.910 -> 0.918** — smart quote normalization, italic/link stripping, accent normalization, Unicode cleanup.
- **Table score (TEDS): 0.884 -> 0.887** — relaxed table block threshold.
- **Postprocess hardening** — normalize smart quotes/dashes to ASCII, strip markdown links and footnote markers, strip italic underscores, remove zero-width chars, normalize heading levels to H1.
- Bold-line promotion now validates candidates (rejects sentences, figure captions).
- 95 docs improved, 2 regressed across the 200-doc benchmark.

## 1.2.0 (2026-03-15)

_Structured extraction, parallel OCR, Docling table overlay._

## 1.0.0 (2026-03-05)

### Added
- **LangChain loader** (`integrations/langchain.py`) — `PDFMuxLoader(path, quality)` wraps `load_llm_context()`, returns `list[Document]` with metadata. Lazy import of langchain-core.
- **LlamaIndex reader** (`integrations/llamaindex.py`) — `PDFMuxReader(quality)` wraps `load_llm_context()`, returns `list[Document]`. Lazy import of llama-index-core.
- **Security hardening** — file size limit (500MB), page count limit (10,000), configurable via `PDFMUX_MAX_FILE_SIZE_MB` and `PDFMUX_MAX_PAGES` env vars.
- **API stability tests** — signature-level tests lock function parameters, JSON schema fields, and `__all__` exports for the 1.x series.
- **New optional extras**: `pdfmux[langchain]`, `pdfmux[llamaindex]`, updated `pdfmux[all]`.
- 19 new tests: API stability (10 tests), integrations (6 tests), security (3 tests).

### Changed
- **Interface locked** — public API signatures frozen for 1.x (additive-only keyword args allowed). JSON schema frozen at 1.0.0.
- Classifier upgraded to "Production/Stable".
- JSON schema version bumped to `1.0.0`.
- Total test count: 151.

## 0.9.0 (2026-03-05)

### Added
- **Region OCR** (`regions.py`) — surgical OCR of image regions within pages. `detect_weak_regions()` finds images without overlapping text. `ocr_region()` clips and OCRs just the image area. `merge_region_text()` inserts results at correct y-position. "Bad" pages now preserve good text while recovering image content.
- **Enhanced MCP server** — 2 new tools: `analyze_pdf` (quick triage — classify + audit without extraction) and `batch_convert` (process entire directories). Error responses now include structured error codes.
- **`WeakRegion` type** (`types.py`) — frozen dataclass with `page_num`, `bbox`, `reason`. Exported from `pdfmux`.
- **Example scripts** (`examples/`) — `basic_usage.py`, `batch_processing.py`, `mcp_agent.py` with self-contained usage examples.
- 14 new tests: region OCR (8 tests) and enhanced MCP (6 tests).

### Changed
- Multi-pass pipeline now tries region OCR on "bad" pages before falling back to full-page OCR.
- JSON schema version bumped to `0.9.0`.
- Total test count: 132.

## 0.8.0 (2026-03-05)

### Added
- **Column detection** (`detect.py`) — `detect_layout(page)` detects multi-column PDFs by clustering text block x-positions with gap detection. Returns `PageLayout` with column count, boundaries, and reading order.
- **Layout-aware extraction** (`fast.py`) — `_needs_reorder()` samples first 5 pages; if multi-column detected, `_extract_with_layout()` reorders blocks column-by-column. Single-column PDFs take existing fast path with zero overhead.
- **Block-level scoring** (`audit.py`) — `score_block(text)` applies 3 lightweight quality checks (alphabetic ratio, word structure, encoding quality) at individual text block granularity.
- **`PageLayout` type** (`types.py`) — frozen dataclass with `columns`, `column_boundaries`, `reading_order`. Exported from `pdfmux`.
- 8 new tests: layout detection (5 tests) and block scoring (3 tests).

### Changed
- JSON schema version bumped to `0.8.0`.
- Total test count: 118.

## 0.7.0 (2026-03-05)

### Added
- **Structured error codes** — every exception now has a `.code` class attribute (`PDF_NOT_FOUND`, `PDF_CORRUPTED`, `EXTRACTION_ERROR`, `PARTIAL_EXTRACTION`, `NO_EXTRACTOR`, `FORMAT_ERROR`, `AUDIT_ERROR`, `OCR_TIMEOUT`). Backward-compatible: existing catch blocks still work.
- **`OCRTimeoutError`** — new exception for OCR timeout scenarios. Exported from `pdfmux`.
- **Provenance on chunks** — `Chunk` dataclass now carries `extractor` and `ocr_applied` fields. Propagated through `chunk_by_sections()` and `format_llm()` output.
- **JSON `error_code` field** — JSON output includes `error_code` (null on success). Per-page `ocr` boolean flag in pages array.
- **CLI logging** — `--verbose` (INFO), `--debug` (DEBUG), `--quiet` (ERROR only) flags on `pdfmux convert`.
- 17 new tests: error codes (13 tests) and provenance (4 tests).

### Changed
- `FileError` and `ExtractionError` accept optional `code=` keyword for specific error codes.
- LLM format output now includes `extractor` and `ocr_applied` per chunk.
- JSON schema version bumped to `0.7.0`.
- Total test count: 110.

## 0.6.0 (2026-03-05)

### Added
- **Parallel OCR dispatch** (`parallel.py`) — OCR re-extraction now runs across 4 threads via `ThreadPoolExecutor`. ONNX runtime releases the GIL during inference, giving real parallelism. Per-page timing and error isolation via `PageOCRResult` frozen dataclass.
- **OCR budget control** — Standard mode caps OCR at 30% of document pages. Prioritizes "bad" pages (some text) over "empty" pages. `quality=high` ignores the budget. Override with `PDFMUX_OCR_BUDGET` env var.
- **Windowed audit** — `audit_document()` now processes pages in windows of 50 instead of loading the entire document at once. Bounds memory on 500+ page PDFs.
- 7 new tests: parallel OCR dispatch (4 tests) and budget control logic (3 tests).

### Changed
- Multi-pass pipeline uses parallel OCR dispatch instead of serial page-by-page loop.
- JSON schema version bumped to `0.6.0`.
- Total test count: 93.

## 0.5.0 (2026-03-05)

### Added
- **Typed architecture** — 6 frozen dataclasses and enums in `types.py` (`Quality`, `OutputFormat`, `PageQuality`, `PageResult`, `DocumentResult`, `Chunk`). Every data flow in the pipeline now passes through typed, immutable objects.
- **Error hierarchy** — flat exception tree in `errors.py`: `PdfmuxError` base with `FileError`, `ExtractionError`, `ExtractorNotAvailable`, `FormatError`, `AuditError`. All exported from `import pdfmux`.
- **Streaming extractors** — all 5 extractors yield `Iterator[PageResult]`, one page at a time. Memory stays bounded even on 500-page PDFs (~135MB peak vs unbounded before).
- **Extractor protocol + registry** — `Extractor` Protocol class + `@register(name, priority)` decorator for auto-registration. Programmatic access via `get_extractor()`, `available_extractors()`, `extractor_names()`.
- **5-check confidence scoring** — per-page confidence computed from character density, alphabetic ratio, word structure, whitespace sanity, and encoding quality (mojibake detection). Content-weighted document average replaces the old heuristic scorer.
- **Concurrent batch processing** — `process_batch()` with `ThreadPoolExecutor`. Error isolation per file — one failure doesn't stop the batch. Used by CLI batch conversion.

### Changed
- JSON schema version bumped to `0.5.0`.
- All public types and errors exported from the top-level `pdfmux` package (`pdfmux.PageResult`, `pdfmux.FileError`, etc.).
- Extractors conform to a common `Extractor` protocol and register via decorator instead of hardcoded lookup.
- Confidence scoring is now deterministic and auditable — 5 named checks with individual scores, content-weighted aggregation.
- Extractor names simplified: `"pymupdf4llm (fast)"` → `"pymupdf4llm"`, `"docling (tables)"` → `"docling"`, etc.
- `detect.py` now raises `FileError` instead of `FileNotFoundError`/`ValueError` for consistency with the error hierarchy.

### Fixed
- Memory usage no longer scales linearly with page count during extraction (streaming architecture).

## 0.4.0 (2026-03-04)

### Added
- **Public Python API** — three importable functions: `extract_text()`, `extract_json()`, `load_llm_context()`. No more CLI-only usage.
- **Section-aware chunking** (`chunking.py`) — splits Markdown at heading boundaries with per-chunk page tracking and token estimates (chars/4). Powers `load_llm_context()` and `--format llm`.
- **LLM output format** — `pdfmux report.pdf -f llm` outputs chunked JSON with `{title, text, page_start, page_end, tokens, confidence}` per section. Designed for RAG pipelines and context windows.
- **`pdfmux analyze`** — per-page extraction breakdown showing page type (digital/graphical/scanned), quality (good/bad/empty), char count, confidence, and extractor used.
- **Locked JSON schema** — JSON output now includes `schema_version: "0.4.0"` and `ocr_pages` field for downstream stability.

### Changed
- **JSON output** now includes `schema_version` and `ocr_pages` fields in every response.
- **`--format` option** accepts `llm` in addition to `markdown`, `json`, `csv`.

## 0.3.0 (2026-03-04)

### Added
- **Multi-pass extraction** — fast extract → per-page audit → selective OCR → merge. All standard-mode PDFs now go through this pipeline. Zero overhead when all pages are good.
- **RapidOCR extractor** — lightweight OCR using PaddleOCR v4 models via ONNX runtime. ~200MB install, CPU-only, Apache 2.0 license. Replaces Surya as default `pdfmux[ocr]`.
- **Per-page quality auditing** (`audit.py`) — classifies each page as "good", "bad", or "empty" based on text density and image presence. Drives selective re-extraction.
- **Smart OCR comparison** — for "bad" pages (some text), only uses OCR if it extracts MORE text than fast extraction. For "empty" pages, any OCR text >10 chars is accepted.
- **OCR fallback chain** — RapidOCR → Surya → Gemini Flash LLM. Each step only processes pages the previous step couldn't recover.
- **`ocr_pages` tracking** — `ConversionResult` now reports which pages were re-extracted with OCR.
- **Multi-pass in bench** — `pdfmux bench` now includes a "Multi-pass" row showing the full pipeline result.
- **RapidOCR in doctor** — `pdfmux doctor` now checks for RapidOCR installation.

### Changed
- **`pdfmux[ocr]`** now installs RapidOCR + onnxruntime (~200MB) instead of Surya (~5GB). Surya moved to `pdfmux[ocr-heavy]`.
- **Routing simplified** — removed `_handle_graphical_pdf()` and `_handle_mixed_pdf()`. Multi-pass handles all PDF types uniformly.
- **Graphical + tables routing** — graphical PDFs no longer route to Docling even if table heuristics trigger. Multi-pass OCR is more valuable than table formatting for image-heavy content.
- **Confidence scoring** — OCR-recovered pages get a small penalty for OCR noise (max 15%) instead of the large "extraction_limited" penalty.

### Fixed
- Pitch decks and slide exports now get 70-85% confidence with OCR installed (was 30-55%)
- Digital PDFs maintain identical confidence and zero overhead through multi-pass fast path
- RapidOCR logging noise suppressed (model paths, engine info no longer pollute output)

## 0.2.2 (2026-03-04)

### Added
- **Graphical PDF detection** — detects image-heavy PDFs (pitch decks, infographics) and routes to OCR/LLM instead of fast extraction
- **Honest confidence scoring** — confidence now reflects actual extraction quality, not just text presence. Graphical PDFs with missing image content score lower.
- **Actionable warnings** — clear messages when extraction is limited, with specific `pip install pdfmux[ocr]` or `pdfmux[llm]` suggestions
- **MCP server quality metadata** — AI agents now receive confidence score and warnings alongside extracted text
- **Spaced-text cleanup** — fixes common PDF artifact where text renders as "W i t h  o v e r" → "With over"

### Fixed
- Detection no longer classifies image-heavy "digital" PDFs as fully extractable
- Confidence no longer reports 100% on graphical PDFs where image content was missed
- FastExtractor now falls back to raw fitz when pymupdf4llm returns empty (fixes certain PDF encodings)
- bench command now shows honest confidence that matches pipeline routing

## 0.2.1 (2026-03-04)

### Added
- **`pdfmux doctor`** — check installed extractors, versions, and API keys
- **`pdfmux bench`** — benchmark all available extractors on a PDF side by side

### Fixed
- Suppressed upstream pymupdf4llm "Consider using pymupdf_layout" noise from all commands

## 0.2.0 (2026-03-03)

First public release.

### Added
- **Smart routing** — auto-detect PDF type and pick the best extractor
- **PyMuPDF extractor** — digital PDFs at 0.01s/page
- **Docling extractor** — 97.9% table accuracy (optional: `pdfmux[tables]`)
- **Surya OCR extractor** — scanned PDF support (optional: `pdfmux[ocr]`)
- **Gemini Flash extractor** — complex layout fallback (optional: `pdfmux[llm]`)
- **Mixed PDF handling** — digital pages + scanned pages merged automatically
- **Output formats** — Markdown, JSON, CSV
- **Quality presets** — fast, standard, high
- **Batch conversion** — convert entire directories
- **MCP server** — built-in stdio server for AI agents
- **Confidence scoring** — text completeness, encoding quality, structure checks
- **Graceful fallback** — missing extractors fall back silently to next best
