# Pipeline: prescribed duties vs. identified errors

This folder holds the whole pipeline, from the Charlotin snapshot to the paper figures. For the project summary, the result map and data licences, see the [root README](../README.md).

**Run every command from this `pipeline/` folder.** Each step is one `make` target. Each target calls one script in `scripts/`, and each script reads `config/config.yaml` and appends a run record (commit, config hash, input and output hashes) to `results/run_log.jsonl`. That log is per machine and is not committed.

## What is measured

- **Variable A**: the errors the court describes: `fabricated`, `misrepresented`, `false_quote` (several can apply).
- **Variable B**: the most demanding check the court prescribes. Fine scale: none stated < existence < citation < support (read) < quotation. Gated 3-level scale: none / check / read_or_quote.
- **Mismatch**: Variable A includes `misrepresented` or `false_quote`, while the highest prescribed check is only existence or citation.

The coding instrument is [`docs/rulebook.md`](docs/rulebook.md). The human coders and the LLM labeller use the same text: everything above its `END OF SHARED INSTRUMENT` marker is placed word for word in the LLM's system prompt. Decision IDs such as `D-042` in code and config refer to [`docs/design_decisions.md`](docs/design_decisions.md).

## Setup

```bash
make setup              # python3.11 -m venv .venv; pip==26.3; pip install -r requirements.lock; copies .env.example to .env
make test               # offline test suite: 731 tests, about 100 s on a laptop CPU; network calls are mocked
make help               # every target
```

- **Requirements.** `requirements.in` lists the direct dependencies. `requirements.lock` is the fully pinned set (pip-compile, Python 3.11; regenerate with `make lock`). `requirements.txt` just includes `requirements.lock`.
- **System tools.** Tesseract and Poppler, needed only for `make extract` (OCR of scanned pages). The paper used Tesseract 5.5.4. The extraction settings hash includes the Tesseract version and the SHA-256 of the word list `/usr/share/dict/words`. A different version or word list can change the text quality flags, and the sample draw then refuses to run.
- **`.env`** (gitignored; `.env.example` lists the names). Only these steps need it:
  - `CONTACT_EMAIL`: inserted into the HTTP User-Agent for the network steps (`snapshot`, `fetch-*`).
  - `ANTHROPIC_API_KEY`: the paid LLM steps.
  - `COURTLISTENER_TOKEN`: optional CourtListener API fallback. It was not used for the paper.

## Code layout

The stages are kept separate:

| Stage | Scripts | Library modules (`src/mismatch/`) |
|---|---|---|
| Preprocessing: snapshot, frame, fetching, text extraction, passages, sampling | `01`–`06` | `charlotin.py`, `courts.py`, `http.py`, `fetch.py`, `text_extract.py`, `passages.py`, `sampling.py` |
| Measurement ("experiments"): hand-coding, agreement, gold, LLM labelling, evidence check, LLM gate, flagged review | `app/coding_app.py`, `08`–`13` | `coding_store.py`, `agreement.py`, `reconcile.py`, `llm_client.py`, `llm_label.py`, `evidence_check.py`, `prompts/label_v3/` |
| Analysis | `14_analysis.py` | `analysis.py` |
| Visualisation | `15_figures.py` | `figures.py` |
| Shared | – | `config.py` (config, hashing, run records), `schemas.py` (data contracts) |

Other folders: `config/` (settings), `data/` (inputs and derived data), `coding/submissions/` (blind hand-coding exports), `llm_runs/` (LLM runs), `results/` (all outputs except the paper figures, which go to `../paper/figures/`), `tests/`.

## Pipeline steps

| Step | Command | Script | Output | Needs |
|---|---|---|---|---|
| Snapshot the Charlotin database | `make snapshot` | 01 | `data/raw/charlotin/<date>/` (refuses to overwrite) | network |
| Frame and attrition | `make frame` | 02 | `data/interim/frame.parquet`, `results/attrition.csv` | – |
| Fetch decision texts (throttled, cached) | `make fetch-all` | 03 | `data/raw/decisions/`, `manifest.csv` | network |
| Extract text, OCR, quality flags | `make extract` | 04 | `data/interim/text/`, `text_quality.csv`, `text_status.csv` | PDFs, Tesseract |
| Keyword passages (highlighting in the app) | `make passages` | 05 | `data/interim/passages/` | texts |
| Draw samples | `make samples`, `make samples-validation30` | 06 | `data/samples/<set>.csv` | texts |
| Hand-code | `make code CODER=<id> SET=<set>` | `app/` | `coding/submissions/<coder>_<set>.jsonl` (+ `.sha256`) | texts |
| Human agreement | `make agreement SET=<set>` | 08 | `results/agreement/<set>/` | – |
| Reconcile into gold | `make reconcile SET=<set>` | 09 | `data/processed/gold_<set>.parquet`, `results/override_log.csv` | – |
| Cost estimate | `make llm-estimate SET=<set>` | 10 | `results/cost/estimate_*.md` | – |
| LLM labelling (paid) | `make llm-validate SET=validation30 APPROVE=<usd>`; `make llm-full APPROVE=<usd>`; `make llm-extra SET=pilot20 APPROVE=<usd>` | 10 | `llm_runs/<run_id>/` | key, texts |
| Evidence check (quotes verified against the text) | `make llm-evidence RUN=<id>` | 11 | `llm_runs/<id>/evidence_report.*`, `final.jsonl` | texts; key if quotes are re-asked |
| LLM vs gold gate (κ ≥ 0.7) | `make llm-gate RUN=<id>` | 12 | `results/llm_vs_gold/<id>/`, `gate_latest.json` | – |
| Flagged review set and label table | `make flag-review RUN="<ids>"` | 13 | `data/samples/flagged_review.csv`, `llm_runs/<id>/llm_labels.parquet` | – |
| Analysis | `make analysis` | 14 | `results/analysis/` | – |
| Figures | `make figures` | 15 | `../paper/figures/fig1…fig5` (`.png`, `.pdf`), `figure_numbers.json` | – |

`make reproduce` reruns the steps from frame to samples offline from the cached PDFs, so the sample files can be compared with the committed ones. It needs the re-fetched PDFs.

The full chain in the order we ran it, with the run IDs used, is in [`../pipeline/docs/reproducibility.md`](../pipeline/docs/reproducibility.md).

## Reproducing from a fresh checkout

These run with no key and no network. They reproduce the committed outputs byte for byte from the committed inputs: the gold parquet files, `llm_runs/<run_id>/llm_labels.parquet`, `data/interim/frame.parquet` and `data/interim/text_status.csv`.

```bash
make setup
make analysis                       # ~10 s -> results/analysis/*
make figures                        # -> ../paper/figures/*
make agreement SET=validation30     # -> results/agreement/validation30/*
make reconcile SET=validation30     # -> data/processed/gold_validation30.parquet
make reconcile SET=flagged_review   # -> data/processed/gold_flagged_review.parquet
```

`make agreement SET=pilot20`, `make agreement SET=flagged_review` and `make llm-gate RUN=<id>` read only committed files too, but they were not re-run in the fresh-checkout check **[UNVERIFIED in a fresh checkout]**. `make llm-gate` scores a run against the *current* gold and rewrites `results/llm_vs_gold/gate_latest.json`. The first gate run (`validation30_claude-sonnet-5-5_20261202T040531Z`) was scored against the earlier gold. Its original result is kept in `results/llm_vs_gold/<that run id>/`, and re-running the gate on it gives a different score.

Steps that need decision texts (`make code`, `make llm-*` labelling, `make llm-evidence`, `make reproduce`) work only after the texts are re-fetched.

## Re-fetching decision texts

Decision PDFs, extracted texts and passages are not distributed (copyright in third-party reproductions; see the [root README](../README.md#data-and-licences)). To rebuild them:

```bash
# set CONTACT_EMAIL in .env first (used in the User-Agent)
make frame
make fetch-all          # about 45 min; compare each file's SHA-256 with data/raw/decisions/manifest.csv
make extract
make passages
```

`make snapshot` is needed only for a new snapshot. It writes a new dated directory and never replaces the committed 2026-11-17 copy. If Charlotin has since replaced a document, its hash will differ from the manifest. `docs/data_provenance.md` §5 explains what to do then.

All network requests go through `src/mismatch/http.py`, which honours robots.txt, caches every response (`data/cache/http/`), retries with backoff, and enforces per-host limits from `config.yaml`:
- `www.damiencharlotin.com` and any other host: at least 5 s between requests;
- `www.courtlistener.com` (API fallback only): 5/min, 50/h, 125/day, and no requests on Thursdays 21:00–23:59 Pacific (maintenance window).

## LLM labelling

- Model `claude-sonnet-5-5` (Anthropic API). Prompt version `label_v3`. Temperature is omitted because the model rejects non-default values. Thinking is off (`between_tools`), effort is `high`, output is capped at 1,500 tokens, and prompt caching is on. The full run used the Batch API. All settings are under `llm:` in `config/config.yaml`.
- **Input.** The full decision text (`input_mode: fulltext`). The output must match a JSON schema of the rulebook answers, with one retry on invalid JSON.
- **Evidence check** (`scripts/11`). Every quoted sentence must match the normalised text exactly or with token similarity ≥ 0.95. Quotes under 4 tokens or containing an ellipsis fail and are re-asked.
- **Spending safeguards.** Every paid target refuses to run without `APPROVE=<usd>`. A guard caps total spend at $30 (`llm.approved_budget_usd`). Every call is recorded in `results/llm_spend.csv`; total spend was $11.35 across four runs. The full run required a passing gate file produced with identical settings.
- **Stored runs.** `llm_runs/<run_id>/` keeps, for each run, the final labels (`final.jsonl`), the label table (full run), the run settings and hashes (`run.json`), the frozen prompts (`frozen/`) and the evidence reports. Raw API call logs are not included.

## Seeds and nondeterminism

| Stochastic step | Seed (`config/config.yaml`) | Notes |
|---|---|---|
| Sample draws (`06`) | `sampling.seed: 20261118` | `numpy.random.default_rng([seed, set_index])` on the frame sorted by decision ID |
| Flagged-review draw (`13`) | `sampling.seed` | same seed |
| Bootstrap CIs for κ (`08`, `12`) | `agreement.bootstrap_seed: 20261117` | `agreement.bootstrap_reps: 2000` |
| Phase-1 probe | `probe.seed: 20261117` | early data check only |

Sources of nondeterminism that a seed cannot fix:
- **LLM outputs** can vary between calls. Re-labelling may give different labels, so the analysis reads only the stored labels.
- **Source data** changes. The Charlotin database is updated often, and hosted files can be replaced. Use the committed snapshot and check re-fetched files against `manifest.csv`.
- **OCR and text quality flags** depend on the Tesseract version and the word list (see Setup).
- **Hand-coding** is a human step. Its outputs are committed with checksums in `coding/submissions/`.

## Example usage

The library can be imported directly. For example, to reload a gate table and compute a κ with the same function the agreement step uses:

```bash
PYTHONPATH=src .venv/bin/python -c "
import pandas as pd
from mismatch.config import load_config
from mismatch.agreement import cohen_kappa
print(load_config()['sampling']['seed'])                                    # 20261118
print(pd.read_csv('results/agreement/validation30/gate_table.csv')[['statistic','value','result']])
print(cohen_kappa(['check','read','check','none'], ['check','read','read','none']))
"
```

To run one step with other options, call its script directly, for example `.venv/bin/python scripts/14_analysis.py --help`.

## Safeguards built into the code

- **Blinding.** The coding app reads only the current coder's own files. It never shows the other coder's labels or any LLM output.
- **Raw data is read-only.** The snapshot and downloaded decisions are never overwritten. Everything derived can be regenerated.
- **Secrets** are read only from the environment (`.env`) and are never logged.

## Runtime and storage

| Task | Time | Storage |
|---|---|---|
| `make setup` | depends on network (package download) **[not timed]** | virtual environment |
| `make test` | about 100 s | – |
| `make analysis` + `make figures` | about 10 s for analysis **[figures not timed separately]** | a few MB |
| `make fetch-all` | about 45 min (throttled) | 188 MB of PDFs |
| Everything under `data/` after re-fetching and extraction | – | 430 MB on our machine |
| Full LLM batch run | about 15 min | – |

Laptop CPU only; no GPU.
