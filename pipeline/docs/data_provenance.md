# Data provenance

Every external source the pipeline uses, how it was retrieved, how to check it, and the terms attached to it. Facts are marked **verified** (checked from a file or response on the date given) or **[UNVERIFIED]**. Last updated 2026-11-18 (after the Phase 5 fetch, extraction and sample draw; reproducibility-audit fixes at commit 808218a).

## 1. Charlotin AI Hallucination Cases Database (the sampling frame)

| Item | Value |
|---|---|
| Page | https://www.damiencharlotin.com/hallucinations/ |
| CSV URL | https://www.damiencharlotin.com/hallucinations/hallucinations/download.csv (verified: HTTP 200, `Content-Type: text/csv`, `content-disposition: attachment; filename="Charlotin-hallucination_cases.csv"`) |
| Snapshot | `data/raw/charlotin/2026-11-17/download.csv` + `meta.json` (snapshot date 2026-11-17, D-007; retrieved 2026-11-18T00:28:22Z UTC, which is the evening of 2026-11-17 Pacific) |
| Size / rows | 2,215,807 bytes; 2,306 rows; 19 columns (header in `config/config.yaml` → `charlotin.columns`) |
| SHA-256 | `bc3829f8a3f5ff9f0c6cb0d8bd208e798976116e9772e59cdab42d5024989e67` (verified by re-hashing the file on 2026-11-18) |
| Licence | CC BY 4.0. Verified two ways: the site states it, and the CSV response carried `link: <https://creativecommons.org/licenses/by/4.0/>; rel="license"` |
| Attribution (use this text) | "AI Hallucination Cases Database, Damien Charlotin, https://www.damiencharlotin.com/hallucinations/" (licensed under CC BY 4.0) |

The snapshot files are read-only (`chmod 444`) and are never overwritten. Git does not store that mode, so a fresh clone gets writable copies; `scripts/02_build_frame.py` makes the snapshot files read-only again (and `scripts/04_extract_text.py` does the same for the raw decision files it reads), printing a warning when it had to. `scripts/01_snapshot_charlotin.py` refuses to write into an existing snapshot directory (if either `download.csv` or `meta.json` is already there, it stops before any request; tested). `meta.json` stores the HTTP response headers with sensitive ones removed (`Set-Cookie`, `Cookie`, `Authorization`, `WWW-Authenticate` and similar; `http.safe_headers`). The existing 2026-11-17 `meta.json` was checked read-only on 2026-11-18 and contains none of these headers, so it was left untouched. Every later step reads the snapshot pinned in `config.charlotin.snapshot_date`.

**Derived files**: `data/interim/all_rows_parsed.parquet`, `data/interim/frame.parquet` and `results/attrition.csv` are regenerable with `scripts/02_build_frame.py`, which does not read decision texts. `results/court_level_unmatched.csv` (the 28 frame decisions whose court level is still unknown, with court-header hints from the extracted text for 21 of them) is written by `scripts/04_extract_text.py` after extraction, so it no longer depends on run order. Re-running script 02 on 2026-11-18 left `frame.parquet` byte-identical to commit 808218a.

**Attrition rows** in `results/attrition.csv`: `1_us`, `2_lawyer`, `3_court_scope` (script 02), `4_text_retrievable` (text fetched and extracted with a readable quality flag; script 04 refreshes it), `4b_english_text` (removes low-quality texts whose rules include `likely_non_english`, possibly together with other rules; D-029c). While texts are still pending, the 4b reason also starts with PROVISIONAL, and the `5_states_duty` note (applied at analysis time). The step-4 reason lists each removal reason with its count. Texts flagged `low` by the chars/page rule alone get their own label, "extraction quality_flag=low (chars/page rule only; D-029d)", so their number can be reviewed at the next checkpoint (D-029d).

## 2. Decision texts

### 2.1 Charlotin-hosted PDFs (primary source, D-015)
- The `Source` column links to `/documents/<n>/<file>.pdf` on www.damiencharlotin.com (relative paths are resolved against `https://www.damiencharlotin.com`). Note that the `Pointer` column names whoever reported the case. It is not a link.
- Frame counts (snapshot 2026-11-17, after the US, lawyer and court-scope filters; 604 rows): 544 Charlotin PDFs, 4 external PDFs, 41 web pages/blogs, 15 with no link (verified from `frame.parquet` 2026-11-18). (Before the court-scope filter, among the 621 US-lawyer rows: 559 / 5 / 41 / 16.)
- Fetched by `scripts/03_fetch_texts.py` through `src/mismatch/http.py` only (at least 5 s between requests, robots.txt checked, User-Agent `cs283-mismatch-research/0.1 (Stanford CS283 student project; contact: <CONTACT_EMAIL from .env>)`, on-disk cache in `data/cache/http/`).
- How `http.py` behaves (config `http`):
  - **robots.txt** is re-fetched when the cached copy is older than `robots_ttl_hours` (24).
  - **Redirects** are followed hop by hop (`allow_redirects=False`, at most `max_redirects` = 5). Each hop is checked against that host's robots.txt and throttle. Auth headers are never forwarded to another host, and an https→http downgrade counts as another host.
  - **Corrupt cache entries** (unreadable `.json` metadata) are treated as a cache miss with a warning naming the file, so the URL is fetched again.
  - **Never cached:** responses with status 401, 403, 407 or 408, and the retryable 429/5xx, so a fixed token or a later retry works (D-029e). Older cache entries with those statuses are ignored.
  - **Budget:** `--max-requests N` is a global budget of live requests (all hosts, including robots.txt, retries and redirect hops), enforced inside `HttpClient`.
  - **Throttle state** (`data/cache/http/_throttle/<host>.json`) is written atomically. If it cannot be parsed, the run stops with an explanation rather than silently resetting the rate-limit history. Script 03 checks every state file before the batch and stops before writing any manifest row.
- For a CourtListener text already on disk, the manifest row that script 03 records keeps the source, URL and match score of that decision's last `ok` row (not the Charlotin link).
- `scripts/03_fetch_texts.py --refresh-failed` fetches again, bypassing the cache, every decision whose current manifest status is `http_error` or `not_pdf`.
- Saved as `data/raw/decisions/<decision_id>.pdf`, read-only and never overwritten.
- **Manifest:** `data/raw/decisions/manifest.csv` is an append-only log with columns `decision_id, source, url, status, bytes, sha256, retrieved_at, error, file, match_score`. A decision's current status is its last row. Each PDF's SHA-256 and retrieval time are recorded there, so this document does not repeat them.
- **Status after the Phase 5 fetch** (manifest current rows, verified 2026-11-18). Retrievals ran from 2026-11-18T00:34Z to 18:19Z UTC.
  - 604 frame decisions in total.
  - 548 `ok`: 544 Charlotin-hosted PDFs and 4 external PDFs (§2.2). This includes the 4 docketing-prefix PDFs recovered from the cache (D-035).
  - 56 `not_retrievable`: 41 web page/blog sources and 15 with no link (the CourtListener API fallback was not run; there is no token).
  - 0 `not_pdf`. The 4 earlier `not_pdf` rows (2728, 1956, 1881, 1601) were recovered (see below; D-035).
  - The probe also downloaded `1610.pdf`, an ASBCA decision outside the frame, so `data/raw/decisions/` holds 545 decision files.
- **The 4 `not_pdf` rows are real PDFs.** Inspected offline from the HTTP cache: each body is HTTP 200, `Content-Type: application/pdf`, 196–330 kB, ending in `%%EOF`. Each starts with a one-line docketing prefix of 131–145 bytes (e.g. `Cas:25-2021:Typ:bkbk:Dat:07/16/2026:Jud:…:Doc:FinalOpinion:…:Cap:<caption>`) before `%PDF-1.6`. PyMuPDF opens all four (14–32 pages, 21k–53k characters).
  - The old check required `%PDF-` at byte 0, and its error message wrongly reported only the Content-Type header.
  - `fetch.py` now accepts the header anywhere in the first 1024 bytes, as PDF readers do. Its error message now says what was actually received (empty body, HTML page, JSON, text or binary, with the size and first bytes).
  - The bodies are in the cache, so a re-run of script 03 with `--max-requests 0` records them as ok with no network request. `--refresh-failed` would only download the same bytes again. Done on 2026-11-18 (D-035): 0 network requests, and all 4 extracted as `ok`.
- **Extraction** (`scripts/04_extract_text.py`, extractor v2, 2026-11-18): 548 texts extracted. 546 have `quality_flag` ok and 2 low; none failed. OCR was used on 14 texts (Tesseract 5.5.4), and the word list for all 548. No text was flagged low by the chars/page rule alone.
  - The 2 low texts are 572 and 1783. Both are Spanish-language Puerto Rico decisions, flagged `likely_non_english` plus a high non-dictionary share, and excluded at attrition step 4b (D-029c).
  - **Readable: 546**, above the 300 minimum (`sampling.min_readable_frame`).

### 2.2 External PDFs
Five US-lawyer rows link to a PDF on another site, and four of them survive the court-scope filter. All four were fetched on 2026-11-18 the same way as Charlotin PDFs, with the default 5 s per-host throttle and that host's robots.txt:

| Decision | Host | What it is |
|---|---|---|
| 1, 4, 371 | `storage.courtlistener.com` | RECAP archive: PACER docket documents that Free Law Project stores on its own storage host (`/recap/gov.uscourts.<court>.<case>/…pdf`) |
| 3 | `masslawyersweekly.com` | a PDF under `/wp-content/blogs.dir/…` |

These are plain HTTPS downloads of public files. They did not use the CourtListener API, so they needed no token and no API quota.
- **`storage.courtlistener.com`**: its robots.txt returned HTTP 404 (an S3-style `NoSuchKey` error, cached 2026-11-18), which is treated as "no restrictions". The documents are federal court filings, which are not copyrighted as government edicts. Free Law Project's terms for RECAP storage downloads are **[UNVERIFIED offline; check https://www.courtlistener.com/terms/]**.
- **`masslawyersweekly.com`**: its robots.txt (cached 2026-11-18) allows `/` for `User-agent: *` and does not disallow `/wp-content/blogs.dir/`. It carries `Content-Signal: search=yes, ai-train=no, use=reference` and blocks named AI crawlers (ClaudeBot, GPTBot, …). Our User-Agent matches only the `*` groups, and the text is used for classification, not training (D-019). The site's terms of use for that PDF are **[UNVERIFIED offline]**. The decision itself is a court record, but the hosting publisher may claim rights in its own formatting or headnotes **[UNVERIFIED]**.

### 2.3 CourtListener API (fallback; not used so far)

The API fallback has not been run, because no `COURTLISTENER_TOKEN` exists. CourtListener's RECAP *storage* host was used only as an external PDF host (§2.2).
- API: `https://www.courtlistener.com/api/rest/v4/` (Free Law Project). Token auth: `Authorization: Token <token>`. The token is read only from the environment variable `COURTLISTENER_TOKEN` and is never written to the cache, logs or files.
- Limits (verified from the CourtListener API overview, 2026-11-18): "By default, authenticated users may make up to 5 requests per minute, 50 requests per hour, and 125 requests per day." These limits are enforced in `http.py` via `config.http.hosts.www.courtlistener.com`.
- **Quota checks.** Before any batch, and again after every `fetch.courtlistener.usage_check_every` (10) lookups, the pipeline calls `GET /api/rest/v4/api-usage/` (fields `current_usage[].remaining`, `limit`, `window_seconds`, `blocked`, per the API-usage help page; field names **[UNVERIFIED] against a live response**). If no usage row has `window_seconds`, the CourtListener part stops with an error listing the keys actually received. It stops the CourtListener part of the run when a window is `blocked`, or when the smallest `remaining` among windows of one hour or longer is ≤ `fetch.courtlistener.min_remaining_quota` (5). The per-minute window is left out because it never has more than 5 left; the client-side throttle already respects it. A 429 from CourtListener means the server-side quota is used up: it stops the CourtListener part at once, with no retries.
- **Maintenance blackout** (D-029f): `http.hosts.www.courtlistener.com.blackout` = Thursday 21:00–23:59 America/Los_Angeles. Inside that window `http.py` makes no live request to CourtListener and raises `QuotaExceeded`. Script 03 then stops only the CourtListener lookups; Charlotin PDF fetches continue, and cached responses are still served.
- **Failures** (robots.txt refusal, connection errors, non-JSON or malformed JSON) become manifest rows with status `robots_disallowed` or `http_error` instead of crashing script 03.
- Matching: v4 search (`type=o`) using `caseName:(…)` and a `dateFiled:[a TO b]` window of ±30 days. Each result gets a confidence score: 0.6 × case-name similarity (rapidfuzz token-set ratio), plus 0.25 × date proximity, plus 0.15 × state appearing in the court name. Only matches scoring ≥ 0.85 are used. Lower scores go to `results/courtlistener_review.csv` for a human to check. The query operator syntax is taken from the search help page and is **[UNVERIFIED] against a live response**, because there is no token yet (D-008).
- Licence: CourtListener's case-law data is generally described as public domain / free to use **[UNVERIFIED for any specific opinion; check the terms at https://www.courtlistener.com/terms/ before first use]**.

### 2.4 Copyright note on the decision files
US court opinions themselves are not protected by copyright (government edicts doctrine). However, 20 of the first 25 texts (checked in Phase 3; not re-counted for all 544) are Westlaw or Lexis printouts that carry "© Thomson Reuters" or LexisNexis notices and may include publisher editorial matter, such as headnotes or synopses. This is one more reason the raw PDFs stay out of git (D-003), and why only extracted text for the sample decisions is planned to be committed. **[UNVERIFIED legal conclusion; not legal advice.]**

## 3. robots.txt findings (www.damiencharlotin.com, fetched 2026-11-18T00:27:50Z; cached body SHA-256 `a8ac89cb2f9cda53c9671b28b626cd4219a2000284da04abda84f6530e4f9a37`)

- `User-agent: *` → `Allow: /`, with a second `*` group disallowing only `/admin/` and `/django-admin/`. `/hallucinations/` and `/documents/` are allowed for our User-Agent. No `Crawl-delay` is set, so our own 5 s minimum applies.
- **Content-Signal** (Cloudflare managed): `search=yes, ai-train=no, use=reference`. **`ai-input` is not specified.** Under the file's own definitions, an unspecified signal "neither grants nor restricts permission". The file presents these signals as reservations of rights under Article 4 of EU Directive 2019/790.
- The file disallows named AI-training crawlers, including `ClaudeBot`, `anthropic-ai`, `Claude-Web`, `GPTBot`, `CCBot` and `Google-Extended`. Our crawler is a student research script with its own User-Agent, so it matches only the `*` groups. We never train models on the content.
- **Project decision D-019:** decision text, which consists of public court records hosted by Charlotin, is sent to the Anthropic API for classification only and never for training. This is recorded here and in the proposal's limitations.

## 4. Other inputs
- `/usr/share/dict/words` (macOS system word list) is used only for the `nondict_token_share` quality metric.
  - Its SHA-256 is part of the per-decision `extract_settings_sha256` in `data/interim/text_quality.csv`, so a different word list forces re-extraction. It is also written to `results/run_log.jsonl`.
  - If the file is missing, script 04 **stops**. The vowel heuristic is used only with `--allow-heuristic-wordlist` or `extract.allow_heuristic_wordlist: true`, and the run log records it.
- Tesseract OCR (system binary; 5.5.4 with `eng` data on the build machine, verified 2026-11-18) is used for pages without a usable text layer.
  - Its version is part of `extract_settings_sha256` and the run log.
  - If it is missing, those decisions are flagged rather than silently skipped.
- **Non-English check** (D-029c; config `extract.non_english`):
  - Only texts with at least 200 word tokens are checked. A text is flagged `low`, with `quality_reason` starting `likely_non_english`, when its share of Spanish stopwords is larger than its share of English stopwords. The two stopword lists share no words.
  - Full run on 544 texts (2026-11-18): 2 flagged, both Spanish-language Puerto Rico decisions:
    - 572: Tribunal de Primera Instancia (Spanish stopword share 0.40, English 0.005);
    - 1783: Tribunal Supremo de Puerto Rico attorney-discipline decision, 43 pages (Spanish 0.35, English 0.04).
  - In the earlier 25-text check, every other text had an English share of 0.29–0.44 and a Spanish share of at most 0.009.
- `text_quality.csv` has these extra columns: `quality_rules` (the rule codes that fired: `chars_per_page`, `nondict_share`, `likely_non_english`, `unread_pages`, `no_text`, `error`), `en_stopword_share` and `es_stopword_share`. All 544 texts were extracted with `EXTRACTOR_VERSION` 2. The quality CSV is built with explicit column types (pandas 3 safe). Script 04 saves it every 10 extractions and again in a `finally` block, so a crash keeps the finished rows.

## 4a. Sample files and strata files (D-029a, D-029b)

**Drawn 2026-11-18T19:06:27Z** with seed **20261118**, from the 546-decision readable frame (redrawn after D-035; the earlier 542-frame draw is superseded):
- set sizes: practice 3, pilot20 20, validation50 50;
- frame hash `98c81bd3acb48cd9…` (full value in `data/samples/manifest.json`);
- snapshot date 2026-11-17.

Paths in manifests and run records are repo-relative from now on (`config.rel`). The existing `manifest.json` had one absolute `frame_path`, rewritten in place to `data/interim/frame.parquet`. Nothing else in it changed, and script 06 still verifies the sample files as byte-identical, because it compares only the CSVs, never the manifest.

`scripts/06_draw_samples.py` writes two files per set into `data/samples/`:

| File | Columns | Who reads it |
|---|---|---|
| `<set>.csv` | `decision_id, set, order` (`schemas.SAMPLE_COLUMNS`) | the coding app and the coders |
| `<set>_strata.csv` | `decision_id, set, stratum, year_bucket, court_system, error_profile, sampling_weight` (`schemas.STRATA_COLUMNS`) | the pipeline only |

**Coders must not open any `*_strata.csv` file** (nor `*_allocation.csv` or the manifests) before they have finished blind Step 1. The strata files contain `error_profile`, which comes from Charlotin's labels. The coding app refuses to read them.

Both files are deterministic for a given seed and frame, and both are write-or-verify. A re-run leaves an existing manifest byte-identical. A manifest that is missing for already-drawn files is rewritten with `manifest_rewritten_at_utc` instead of `drawn_at_utc`. A re-run recomputes the draw and checks that every existing file is byte-identical. If any file differs, the script stops before writing anything.

Top-ups use `--top-up N --batch K`:
- K must be given, and batches 1..K-1 must already exist.
- Batch K excludes practice, pilot20, validation50 and batches 1..K-1, so later batches never change it.
- Re-running the same command verifies the existing files instead of drawing a new batch. The top-up manifest is written only when the batch is first drawn.

The old test draw in `data/samples/_small_frame_test/` uses the old column layout. Move it to an archive folder before any new `--allow-small` test draw, or that draw will refuse to overwrite it.

## 4b. Passage files

`scripts/05_extract_passages.py` writes to `app.passages_dir` under `app.data_root`, which is the same folder the coding app reads. Passage files for decisions that are no longer in the frame are moved (not deleted) to `<passages_dir>/_orphaned/<UTC timestamp>/` and listed in the run output and run record. The script refuses to move anything, unless `--force-prune` is given, when the frame is empty, when more than 20% of the passage files would move, or when an orphan decision is listed in any `data/samples/*.csv`. Each run record also stores `passages_aggregate_sha256`: the SHA-256 over the sorted lines `<file name> <file sha256>` for every passage file.

## 5. How to re-create the raw data

Raw PDFs and the HTTP cache are gitignored (D-003). To rebuild them on a fresh clone:

```bash
.venv/bin/python scripts/02_build_frame.py                  # frame from the committed snapshot
.venv/bin/python scripts/03_fetch_texts.py --dry-run        # shows how many requests are needed
.venv/bin/python scripts/03_fetch_texts.py --ids-from data/samples/validation50.csv   # samples first
.venv/bin/python scripts/03_fetch_texts.py --yes            # the rest (about 45 min at 5 s/request)
.venv/bin/python scripts/04_extract_text.py
```

Then compare each file's SHA-256 with the committed `data/raw/decisions/manifest.csv`. If Charlotin has replaced a document, the hash will differ. In that case, keep the new file under a different name, record the change in `docs/design_decisions.md`, and do not overwrite the original manifest row.

A new Charlotin snapshot must go into a new dated directory (`--snapshot-date YYYY-MM-DD`). The current one is never replaced.
