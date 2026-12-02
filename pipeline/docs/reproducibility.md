# Appendix D. Reproducibility map

> All paths and commands below are relative to `pipeline/` in the repository; run them from there.


**Repository:** https://github.com/benji-bb/cs283-mismatch-public. Its `pipeline/README.md` gives the project summary, the layout, setup steps and the pipeline table.

**Environment.** Python 3.11, installed by `make setup`, which creates `.venv` from the pinned `requirements.lock` (pip itself pinned to 26.3) and copies `.env.example` to `.env`. System tools: Tesseract 5.5.4 and Poppler. The extraction settings hash includes the Tesseract version and the macOS word list `/usr/share/dict/words`; with a different version the quality flags can change, and the sample draw then refuses to run. `make test` runs the offline test suite; network access is mocked.

**API keys.** Only the paid LLM targets (`llm-validate`, `llm-extra`, `llm-topup`, `llm-full`, and `llm-evidence` when it re-asks) need `ANTHROPIC_API_KEY` in `.env`. `COURTLISTENER_TOKEN` is optional and was not used. Every other step runs without a key.

**Settings and seeds.** All settings are in `config/config.yaml`. Seeds:
- sampling: `sampling.seed` = 20261118 (`validation30` on the RNG stream [seed, 3]);
- bootstrap: `agreement.bootstrap_seed` = 20261117, 2,000 resamples;
- Phase-1 probe: `probe.seed` = 20261117.

## Technical details moved from the main text


**Terms used in the repository.** The main text uses plain names for objects that the code and the rulebook (Appendix C) name differently: the *pilot* is `pilot20`; the *validation set* is `validation30`; the *agreed labels* are the gold set (`gold_validation30`, `gold_flagged_review`); the four decisions hand-coded because the model's error evidence could not be confirmed are the *flagged-review* set (`flagged_review`); the model *test* or *threshold* is the agreement gate. In the rulebook (part 0), S1 is the scope exclusion and S2 the derivative flag; A1–A3 are the three error types (Variable A in the code and in pipeline/docs/design_decisions.md); B1–B3 give the duty level (Variable B: B1 = check, B2 = read, B3 = quote).

**Error mapping.** Charlotin's error items about authorities (cases, legal norms, doctrinal works) were mapped to our three error types by prefix; items about exhibits or the factual record, "Other" subtypes and outdated law went to "other" (D-013, D-022).

**Sampling.** All draws use seed 20261118 and are disjoint (D-026b). The validation set is a proportional stratified sample by year × court system × Charlotin error profile with at least one decision per stratum (D-017, D-038): a subsample of an earlier 50-decision sample (one decision per stratum, 18, plus 12 by largest remainder). The hand-coded samples are compared with the frame in `results/sample_vs_frame.md`.

**Model request settings and evidence check.** Model `claude-sonnet-5-5`, prompt version `label_v3`; temperature omitted (the model rejects non-default values); `thinking: {type: between_tools}`, the documented way to turn extended thinking off on this model; effort `high`; at most 1,500 output tokens; prompt caching on. The full run used the Batch API; the gate and pilot20 runs used ordinary calls. Output must match a JSON schema of the rulebook's answers (one retry on invalid JSON) and is converted to a record by the same function the coding app uses. Everything above the rulebook's `END OF SHARED INSTRUMENT` marker goes word for word into the system prompt. `scripts/11_check_evidence.py` checks each quoted sentence against the normalised text (NFKC, straightened quotes, de-hyphenation, collapsed whitespace): a quote passes on an exact match or token-level similarity ≥ 0.95, and fails if under four tokens or containing an ellipsis. No paid step runs without an `APPROVE=<usd>` matching a printed estimate; a guard caps spend at $30 and logs every call, and the full run required a passing gate file from identical settings.

**Agreed labels (gold) construction.** Coder submissions were exported only after both coders had finished (D-010). Gold error labels are the coders' blind answers where they agreed and, for the 12 error-type disagreements, the jointly agreed resolution under the agreed rules (D-049). Both coders rejected Charlotin's value in 10 of 90 decision–category pairs (11.1%; `results/override_summary_validation30.md`). A decision is excluded only if both coders answered S1 = Yes (one, 202). Decision 1389, excluded by both coders blind, is in scope under the rulebook (footnotes count) and kept by an explicit override (D-045, D-046). A decision is derivative if either coder tagged it (D-036). Text extraction used Tesseract OCR 5.5.4 for scanned pages (14 texts); court strings the level rules cannot classify are listed in `results/court_level_unmatched.csv` (22 decisions at "unknown" level).

**Agreement statistics.** Each error type is tested on Cohen's κ, replaced by the prevalence- and bias-adjusted kappa (PABAK; Byrt et al., 1993) when the minority category's prevalence is below 10%, because κ behaves poorly for rare categories (Feinstein & Cicchetti, 1990). The duty level is tested on unweighted κ over none / check / read-or-quote. Each statistic must reach 0.7 on its point estimate (D-016, D-021a, D-021e, D-041). The model is tested against gold on the same statistics, with a valid label required for every gold decision (D-028e, D-024d). κ intervals are 95% percentile bootstrap intervals from 2,000 decision resamples (seed above); rates carry 95% Wilson score intervals. In Table 1, raw counts are the reported raw-agreement percentages × n.

**Deviation 1 in detail.** The model's second run scored κ = 0.667 on misrepresented holdings against Charlotin-anchored gold; in four of its five disagreements the model matched both coders' blind reading (D-048, D-049).

**Trend specification.** Quarters with fewer than 20 duty-stating decisions are merged into half-years (D-028b); the logistic regression is of mismatch on quarters since January 2023 with a court-level control (D-028c, D-031e).

**Strict-versus-lenient variant.** The planned strict (explicit duties only) robustness variant needs an explicitness field the simplified rulebook does not record, so it is undefined and is not shown in Figure 3 (D-041).

## Run records, nondeterminism and runs

Every script appends a run record (commit, config hash, inputs and outputs with their hashes) to `results/run_log.jsonl`, which is per-machine and not committed.

**Sources of nondeterminism.**
1. *The LLM.* Sonnet 5.5 rejects non-default temperature, so sampling is not deterministic. Each run directory `llm_runs/<run_id>/` stores every request and response (`calls.jsonl`, `outputs.jsonl`, `final.jsonl`), the frozen prompt files (`frozen/`) and `run.json` with the model ID, request settings and hashes. Re-labelling may give different labels; the analysis reads stored labels only.
2. *Human coding.* The blind submissions are committed with checksums in `coding/submissions/<coder>_<set>.jsonl(.sha256)`; the agreed resolutions are in `results/agreement/<set>/disagreements.csv`.
3. *The source data.* The Charlotin database changes daily. We use only the 2026-11-17 snapshot (SHA-256 `bc3829f8…e67`, full value in `docs/data_provenance.md`).

Raw PDFs are not in git (D-003); `docs/data_provenance.md` §5 explains how to re-fetch them and check them against the manifest hashes. A slim copy of `llm_runs/` is published: for each run, the final labels (`final.jsonl`), the label table (`llm_labels.parquet`), the run settings (`run.json`), the exact prompt and rulebook used (`frozen/`) and the evidence reports. Raw API call logs are not published, because they repeat the full decision texts. With this copy a fresh clone can re-run the gate, the flagging step and the analysis; re-running the labelling or the evidence check needs the decision texts and an API key.

**LLM runs and measured cost** (from `results/llm_spend.csv`; cost computed from logged token counts at the prices in `config.yaml`, not from Anthropic invoices [UNVERIFIED against billing]):

| Run ID | Purpose | Mode | Cost (USD) |
|---|---|---|---|
| `validation30_claude-sonnet-5-5_20261202T040531Z` | first gate (failed; D-047) | standard calls | 1.26 |
| `validation30_claude-sonnet-5-5_20261202T041552Z` | re-gate after rulebook revision (passes against D-049 gold) | standard calls | 1.34 |
| `full_claude-sonnet-5-5_20261202T043348Z` | full run, 495 decisions (D-050) | Batch API | 8.10 |
| `pilot20_claude-sonnet-5-5_20261202T050047Z` | pilot20 labels (D-051) | standard calls | 0.65 |
| **Total** | | | **11.35** (cap $30) |

Rulebook SHA-256: `8ac394c3…` for the first gate run; `5b9d8792…7e756` for the other three, identical to the committed `docs/rulebook.md`. Prompt SHA-256 `93102887…4879c` and request-config SHA-256 `9c1b6da2…b9c4` for all four (full values in each `run.json`).

**Runtime and storage.** Everything runs on a laptop without a GPU. Re-fetching all PDFs takes about 45 minutes, because requests are spaced at least 5 seconds apart. The full batch run took about 15 minutes from submission to the end of the re-asks (`llm_runs/full_…/events.jsonl`: 04:33:48 to 04:48:20 UTC). On our machine `data/` takes 430 MB (188 MB of it PDFs) and `llm_runs/` 36 MB. [TBD: measured wall-clock time of `make reproduce` and `make analysis`.]

## Minimal commands

**A. Main findings from a fresh clone** (no API key, no network): recomputes the §4.1 and §4.3–4.7 results and Figures 1–4 from the committed analysis table.

```bash
make setup && make test
make analysis                     # scripts/14_analysis.py --stretch; writes results/analysis/
make figures                      # scripts/15_figures.py; writes ../paper/figures/fig1..fig5 (.png, .pdf) and figure_numbers.json
```

`make analysis` rebuilds the analysis table from the committed gold sets and the published label table, then writes every result; `--stretch` adds the none-as-mismatch, catch-matrix, strict/lenient and mixed-party rows of `results/analysis/robustness.csv` (Figure 3 shows the main rate and the subset checks). Verified from a fresh clone on December 1, 2026: `make analysis` and `make figures` reproduce the committed outputs exactly.

**B. Full chain, in the order we ran it** (paid steps marked $; each needs `APPROVE=<usd>` and a key):

```bash
make snapshot                     # once; refuses to overwrite (the 2026-11-17 copy is committed)
make frame && make fetch-all && make extract && make passages
make samples && make samples-validation30     # or `make reproduce` for frame→samples, offline, byte-identical check
make code CODER=aj SET=validation30           # human coding (both coders); submissions are committed
make agreement SET=pilot20 && make agreement SET=validation30
make reconcile SET=validation30                # agreed-reading gold (D-049)
make llm-estimate SET=validation30
make llm-validate SET=validation30 APPROVE=1.50          # $; then make llm-evidence RUN=<id>
make llm-gate RUN=validation30_claude-sonnet-5-5_20261202T041552Z
make llm-estimate SET=full && make llm-full APPROVE=15.00 # $; then make llm-evidence RUN=<full id> APPROVE=...
make llm-extra SET=pilot20 APPROVE=1.00                  # $; then make llm-evidence RUN=<pilot20 id>
make flag-review RUN="full_claude-sonnet-5-5_20261202T043348Z pilot20_claude-sonnet-5-5_20261202T050047Z"
make code CODER=aj SET=flagged_review && make agreement SET=flagged_review
make reconcile SET=flagged_review              # agreed-reading gold (D-052)
make analysis                                 # runs scripts/14_analysis.py --stretch (D-053)
make figures
```

Two notes. (1) `make reconcile SET=…` runs `scripts/09_reconcile.py --a-by-discussion --a-by-discussion-decision D-049` for every set, the agreed-reading mode used to build the committed validation30 (D-049) and flagged-review (D-052) gold, and reproduces those gold files byte for byte (D-053). `make analysis` runs `scripts/14_analysis.py --stretch` and keeps only decisions whose text passed attrition steps 4 and 4b (D-053). (2) `make llm-gate` scores a run against the *current* gold and rewrites `results/llm_vs_gold/gate_latest.json`. Re-running it on the first gate run would score it against D-049 gold, not the gold it originally failed against. The original results are kept in `results/llm_vs_gold/validation30_claude-sonnet-5-5_20261202T040531Z/`.

## Claim → command → output

| # | Paper item | Command | Script | Output file(s) | Key / paid |
|---|---|---|---|---|---|
| 1 | Snapshot facts (2,306 rows, date, hash, licence) | `make snapshot` (one time; refuses to overwrite) | `scripts/01_snapshot_charlotin.py` | `data/raw/charlotin/2026-11-17/download.csv`, `meta.json` | network |
| 2 | Figure 1, steps 1–3 | `make frame` | `scripts/02_build_frame.py` | `results/attrition.csv`, `data/interim/frame.parquet` | no |
| 3 | Figure 1, text retrieval and language steps; OCR count; unknown court level | `make fetch-all`, `make extract` | `scripts/03_fetch_texts.py`, `scripts/04_extract_text.py` | `data/raw/decisions/manifest.csv`, `data/interim/text_quality.csv`, `results/attrition.csv`, `results/court_level_unmatched.csv` | network (fetch) |
| 4 | Passages (highlighting in the coding app) | `make passages` | `scripts/05_extract_passages.py` | `data/interim/passages/<id>.json` | no |
| 5 | §3.1 samples; sample-vs-frame comparison | `make samples`, `make samples-validation30` (or `make reproduce`) | `scripts/06_draw_samples.py` | `data/samples/*.csv`, `manifest*.json`, `results/sample_vs_frame.md` | no |
| 6 | Coding instrument (§3.1; Appendix C) | `make code CODER=<id> SET=<set>` | `app/coding_app.py` | `docs/rulebook.md`; `coding/submissions/<coder>_<set>.jsonl` + `.sha256` + `.export.json` | no |
| 7 | Table 1, pilot20 column (calibration) | `make agreement SET=pilot20` | `scripts/08_agreement.py` | `results/agreement/pilot20/report.md`, `metrics.json`, `gate_table.csv` | no |
| 8 | Table 1, validation30 column; human gate FAIL (B 0.507, fabricated 0.603) | `make agreement SET=validation30` | `scripts/08_agreement.py` | `results/agreement/validation30/report.md`, `gate_table.csv`, `disagreements.csv` (with agreed resolutions) | no |
| 9 | Gold set; Charlotin overrule rate 11.1% | `make reconcile SET=validation30` | `scripts/09_reconcile.py` | `data/processed/gold_validation30.parquet`, `results/override_log.csv`, `results/override_summary_validation30.md` | no |
| 10 | LLM cost (§3.1; table above) | `make llm-estimate SET=…`; paid steps with `APPROVE=<usd>` | `scripts/10_llm_label.py` | `results/cost/estimate_*.md`, `results/llm_spend.csv` | estimate: no |
| 11 | LLM labels on validation30 (both gate runs) | `make llm-validate SET=validation30 APPROVE=…` | `scripts/10_llm_label.py` | `llm_runs/validation30_…/outputs.jsonl`, `calls.jsonl`, `run.json` | key, $ |
| 12 | Table 1, model columns; first gate FAIL, re-gate PASS | `make llm-gate RUN=<run id>` | `scripts/12_llm_vs_gold.py` | `results/llm_vs_gold/<run id>/gate.json`, `report.md`; `gate_latest.json` | no |
| 13 | Evidence-check counts (§4.2) | `make llm-evidence RUN=<id>` | `scripts/11_check_evidence.py` | `llm_runs/<id>/evidence_report.md`, `evidence_report.json` | key, $ if re-asks |
| 14 | Full-frame and pilot20 LLM labels | `make llm-full APPROVE=…`; `make llm-extra SET=pilot20 APPROVE=…` | `scripts/10_llm_label.py` | `llm_runs/full_…/`, `llm_runs/pilot20_…/` | key, $ |
| 15 | Label table (515 decisions); flagged review (4) | `make flag-review RUN="<full id> <pilot20 id>"` | `scripts/13_flag_for_review.py` | `llm_runs/full_…/llm_labels.parquet`, `data/samples/flagged_review.csv` | no |
| 16 | Flagged-review agreement and gold | `make code SET=flagged_review`; `make agreement SET=flagged_review`; `make reconcile SET=flagged_review` | `scripts/08_agreement.py`, `scripts/09_reconcile.py` | `results/agreement/flagged_review/report.md`, `data/processed/gold_flagged_review.parquet` | no |
| 17 | Figure 1, coding steps; n by source (§4.1) | `make analysis` | `scripts/14_analysis.py` | `results/analysis/attrition.csv`, `results.json` (`n_by_source`), `data/processed/analysis_table.parquet` | no |
| 18 | Figure 2 and §4.3 (error × duty distribution; Figure 2 shows the check-only share by error type) | same | same | `results/analysis/crosstab.csv`, `figures/crosstab.png` | no |
| 19 | §4.4 (main and restricted rates) | same | same | `results/analysis/results.json`, `summary.md`, `figures/rates.png` | no |
| 20 | §4.6 and Figure 4 (trend shares and logit) | same | same | `results/analysis/trend.csv`, `trend_courts_present.csv`, `regression.csv`, `figures/trend.png` | no |
| 21 | §4.5 and Figure 3 (robustness) | same (`--stretch` needed for the stretch rows) | same | `results/analysis/robustness.csv` | no |
| 22 | `[duty_implied_only]` and `[derivative_decision]` counts | same | same | `results/analysis/summary.md`, `results.json` | no |
| 23 | Figures 1–5 (flow, check-only share by error type, robustness, trend, agreement) | `make figures` | `scripts/15_figures.py` (reads `results/analysis/*.csv`, `results.json` and the agreement gate tables) | `../paper/figures/fig1_flow`, `fig2_crosstab`, `fig3_rates`, `fig4_trend`, `fig5_agreement` (`.png` 300 dpi and `.pdf`); `figure_numbers.json` | no |
| 24 | Pilot diagnosis; design decisions and deviations | – (documented, non-code source) | – | `docs/design_decisions.md` (D-001 to D-053) | – |
