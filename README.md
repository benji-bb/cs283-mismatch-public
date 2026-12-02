# Prescribed duties vs. identified errors in AI-hallucination court decisions

CS283 AI Governance (Stanford), AJ Lim and Benji Bhattacharya; instructor Anka Reuel.

**Summary.** When a US court sanctions a lawyer for AI-generated errors in a filing, does the check it prescribes match the error it found? We take the US lawyer decisions in Damien Charlotin's AI Hallucination Cases database (snapshot of 2026-11-17, 2,306 rows) and code each decision on two variables. Variable A is the error the court describes: a fabricated authority, a misrepresented holding, or a false quotation. Variable B is the most demanding check the court prescribes: none, confirming the case exists, reading it, or checking the quotes. A decision is a **mismatch** when its errors include a misrepresentation or a false quote but the strongest check it prescribes is only existence or citation, a check that would not have caught those errors. Two authors hand-coded a 30-decision validation set blind. The Claude Sonnet model (`claude-sonnet-5-5`, Anthropic API) then labelled the remaining decisions with the same rulebook, after passing an agreement gate (Cohen's κ ≥ 0.7) against the hand-coded gold set. Among the 268 decisions that state a verification duty, 79 (29.5%) are mismatches. Among the 198 duty-stating decisions with a misrepresented holding or false quote, 79 (39.9%) are mismatches. We find no trend over time (odds ratio per quarter 1.005, p = 0.940).

## Repository structure

| Path | Contents |
|---|---|
| [`pipeline/`](pipeline/) | The reproducible pipeline. **Run every command from this folder.** Details: [`pipeline/README.md`](pipeline/README.md). |
| `pipeline/src/mismatch/` | Library code: data access, text extraction, sampling, agreement statistics, LLM labelling, analysis, figures. |
| `pipeline/scripts/` | One thin command-line script per pipeline step (`01_…` to `15_…`). Each is wrapped by a `make` target. |
| `pipeline/config/config.yaml` | Every setting: seeds, rate limits, model, gate thresholds, paths. |
| `pipeline/data/` | Charlotin snapshot, decision manifest (IDs, URLs, SHA-256), frame, samples, gold sets. |
| `pipeline/coding/submissions/` | The two coders' blind hand-coding exports, with checksums. |
| `pipeline/llm_runs/` | Per LLM run: final labels, label table, run settings, frozen prompts, evidence reports. |
| `pipeline/results/` | Agreement reports, LLM gate results, analysis outputs, LLM spend ledger. |
| `pipeline/app/` | Streamlit app used for hand-coding. |
| `pipeline/tests/` | Offline test suite (`make test`). |
| `pipeline/docs/` | [`rulebook.md`](pipeline/docs/rulebook.md) (the coding instrument), [`design_decisions.md`](pipeline/docs/design_decisions.md) (decision IDs `D-…` cited in code and config), [`data_provenance.md`](pipeline/docs/data_provenance.md) (sources, terms, hashes). |
| [`paper/`](paper/) | The figures (`paper/figures/`, rebuilt by `make figures`) and, after submission, the final paper PDF. The claim-to-command map is [`pipeline/docs/reproducibility.md`](pipeline/docs/reproducibility.md). |

## Setup

Requirements: Python 3.11 and `make`. Dependencies are pinned in `pipeline/requirements.lock`. `pipeline/requirements.txt` points to the same file.

```bash
cd pipeline
make setup        # creates .venv with Python 3.11, pins pip, installs requirements.lock, copies .env.example to .env
make test         # offline test suite (731 tests, about 100 s on a laptop CPU)
make help         # lists every pipeline step
```

The analysis, figures, agreement and reconciliation steps need no API key, no network access and no system tools. Re-extracting text from PDFs (`make extract`) also needs Tesseract and Poppler (the paper used Tesseract 5.5.4).

## Reproduce the primary findings

From a fresh checkout, with no key and no network:

```bash
cd pipeline
make setup
make analysis     # about 10 s; writes results/analysis/ (rates, crosstab, trend, regression, robustness)
make figures      # writes paper/figures/fig1_flow … fig5_agreement (.png 300 dpi, .pdf) and figure_numbers.json
```

These steps reproduce `pipeline/results/analysis/*` and `paper/figures/*` byte for byte from committed inputs. Agreement and gold sets can be recomputed the same way with `make agreement SET=validation30`, `make reconcile SET=validation30` and `make reconcile SET=flagged_review`. The upstream steps (snapshot, fetching texts, hand-coding, paid LLM labelling) are listed in [`pipeline/README.md`](pipeline/README.md).

## Result map

| Paper item | Command (from `pipeline/`) | Output |
|---|---|---|
| Main mismatch rate 79/268 = 29.5%; restricted rate 79/198 = 39.9% | `make analysis` | `results/analysis/results.json`, `summary.md` |
| Trend: OR per quarter 1.005, p = 0.940 | `make analysis` | `results/analysis/regression.csv`, `trend.csv` |
| Robustness checks | `make analysis` | `results/analysis/robustness.csv` |
| Table 1, human columns (pilot20 calibration; validation30 κ: B 0.51, fabricated 0.60, misrepresented 0.73, false quote 0.80) | `make agreement SET=pilot20`, `make agreement SET=validation30` | `results/agreement/<set>/gate_table.csv`, `report.md` |
| Table 1, model columns (re-gate κ: B 0.75, fabricated 0.77, misrepresented 0.86, false quote 0.73; PASS) | `make llm-gate RUN=<run id>` | `results/llm_vs_gold/<run id>/gate.csv`, `gate.json` |
| Figure 1 (sample flow) | `make figures` | `paper/figures/fig1_flow.{png,pdf}` (from `results/analysis/attrition.csv`) |
| Figure 2 (share of duty-stating decisions whose duty would miss the error found) | `make figures` | `paper/figures/fig2_crosstab.{png,pdf}` (from `results/analysis/crosstab.csv`) |
| Figure 3 (main mismatch rate and subset robustness checks) | `make figures` | `paper/figures/fig3_rates.{png,pdf}` (from `results/analysis/robustness.csv`) |
| Figure 4 (trend) | `make figures` | `paper/figures/fig4_trend.{png,pdf}` (from `results/analysis/trend.csv`) |
| Figure 5 (agreement by round) | `make figures` | `paper/figures/fig5_agreement.{png,pdf}` (from the four gate tables above) |
| LLM cost, $11.35 in total | logged by the paid steps | `results/llm_spend.csv` |

The full claim-by-claim map, including upstream steps, is in [`pipeline/docs/reproducibility.md`](pipeline/docs/reproducibility.md).

## Data and licences

- **Charlotin AI Hallucination Cases database** (https://www.damiencharlotin.com/hallucinations/). Licensed **CC BY 4.0**. Attribution: "AI Hallucination Cases Database, Damien Charlotin, https://www.damiencharlotin.com/hallucinations/". The 2026-11-17 snapshot is committed at `pipeline/data/raw/charlotin/2026-11-17/` with its SHA-256 in `pipeline/docs/data_provenance.md`.
- **Court decision texts.** US court opinions are public records and are not protected by copyright. Many of the copies linked from the database are Westlaw or Lexis printouts, which carry publisher notices and may contain editorial matter. We therefore do **not** redistribute the PDFs, the extracted texts or the passages. The repository includes each decision's ID, source URL and SHA-256 (`pipeline/data/raw/decisions/manifest.csv`) and the scripts to re-fetch them (see [`pipeline/README.md`](pipeline/README.md#re-fetching-decision-texts)).
- **CourtListener / RECAP.** A few PDFs came from `storage.courtlistener.com` (Free Law Project's RECAP storage) as plain downloads. The optional CourtListener API fallback was not used. `data_provenance.md` describes CourtListener's case-law data as generally public domain but leaves its terms unchecked: **[UNVERIFIED; see https://www.courtlistener.com/terms/]**.
- **Our own data** (hand-coded labels, LLM labels, results, figures, rulebook) is licensed **CC BY 4.0** ([`LICENSE-DATA`](LICENSE-DATA)); the code is **MIT** ([`LICENSE`](LICENSE)).

## Runtime, hardware and storage

- Laptop CPU only; no GPU. `make analysis` takes about 10 s, `make test` about 100 s.
- The public repository is about 12 MB.
- Re-fetching all decision PDFs takes about 45 minutes (requests are spaced at least 5 s apart) and needs network access. With the PDFs, extracted texts and caches, `pipeline/data/` took 430 MB on our machine (188 MB of it PDFs).
- The paid LLM steps need `ANTHROPIC_API_KEY` and cost $11.35 in total across four runs. The full batch run took about 15 minutes.

## Reproducibility notes

- **Seeds** (in `pipeline/config/config.yaml`): sampling `sampling.seed = 20261118` (also used to draw the flagged-review set); bootstrap `agreement.bootstrap_seed = 20261117` (2,000 resamples); early probe `probe.seed = 20261117`.
- **Nondeterminism.** (1) LLM outputs can differ between calls. The model rejects non-default temperature, so the analysis reads only the stored labels in `pipeline/llm_runs/`. (2) The Charlotin database and the hosted decision files change over time. We use the fixed snapshot, and re-fetched files can be checked against the hashes in `manifest.csv`. (3) Hand-coding is a human step. The blind submissions are committed with checksums.
- All design choices and deviations from the pre-registered plan are in [`pipeline/docs/design_decisions.md`](pipeline/docs/design_decisions.md).
