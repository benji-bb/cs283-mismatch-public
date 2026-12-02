#!/usr/bin/env python
"""Step 15: publication figures for the paper.

Usage:
    .venv/bin/python scripts/15_figures.py [--out DIR] [--config PATH]

Reads only stored results (nothing is re-estimated):
    results/analysis/attrition.csv      -> fig1_flow
    results/analysis/crosstab.csv       -> fig3_missed_errors
    results/analysis/robustness.csv     -> fig4_robustness
    results/analysis/trend.csv          -> fig5_trend (pooled rate from results.json)
    agreement gate tables (figures.agreement_rounds in config, or the defaults below) -> fig2_agreement
Writes <name>.png (300 dpi) and <name>.pdf for each figure to figures.output_dir
(default ../paper/figures), plus figure_numbers.json with every number drawn, and appends a
run record to results/run_log.jsonl. Idempotent: rerunning overwrites the same files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mismatch import figures as FG  # noqa: E402
from mismatch.config import load_config, resolve, write_run_record  # noqa: E402

# Chronological agreement rounds (D-042, D-046, D-047, D-049). The first LLM run's stored gate was
# scored against the earlier Charlotin-anchored gold (D-046/D-047); the re-gate directory was
# re-scored against the final gold (D-049).
DEFAULT_ROUNDS = [
    {"label": "Two coders, pilot (n = 20)\nfirst codebook, calibration only",
     "path": "results/agreement/pilot20/gate_table.csv", "kind": "human"},
    {"label": "Two coders, validation set (n = 30)",
     "path": "results/agreement/validation30/gate_table.csv", "kind": "human"},
    {"label": "Model, first run (n = 30)\nvs earlier agreed labels",
     "path": "results/llm_vs_gold/validation30_claude-sonnet-5-5_20261202T040531Z/gate.csv", "kind": "llm"},
    {"label": "Model, re-test (n = 30)\nrulebook revised on these same 30",
     "path": "results/llm_vs_gold/validation30_claude-sonnet-5-5_20261202T041552Z/gate.csv", "kind": "llm"},
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output directory (default: figures.output_dir or ../paper/figures)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    fcfg = cfg.get("figures", {}) or {}
    an_dir = resolve(cfg.get("analysis", {}).get("output_dir", "results/analysis"))
    out_dir = Path(args.out) if args.out else resolve(fcfg.get("output_dir", "../paper/figures"))
    rounds = [dict(r, path=resolve(r["path"])) for r in fcfg.get("agreement_rounds", DEFAULT_ROUNDS)]

    inputs = {n: an_dir / f"{n}.csv" for n in ("attrition", "crosstab", "robustness", "trend")}
    results_json = an_dir / "results.json"
    missing = [p for p in [*inputs.values(), results_json, *(r["path"] for r in rounds)] if not Path(p).exists()]
    if missing:
        for p in missing:
            print(f"ERROR: input {p} not found (run `make analysis` / the agreement steps first).", file=sys.stderr)
        return 1
    main_rate = json.loads(results_json.read_text()).get("main", {}).get("rate")

    paths: list[Path] = []
    numbers: dict[str, object] = {}
    for name, (fn, a) in {
        "fig1_flow": (FG.fig1_flow, (inputs["attrition"], out_dir)),
        "fig3_missed_errors": (FG.fig3_missed_errors, (inputs["crosstab"], out_dir)),
        "fig4_robustness": (FG.fig4_robustness, (inputs["robustness"], out_dir)),
        "fig5_trend": (FG.fig5_trend, (inputs["trend"], out_dir, main_rate)),
        "fig2_agreement": (FG.fig2_agreement, (rounds, out_dir)),
    }.items():
        p, nums = fn(*a)
        paths += p
        numbers[name] = nums
        print(f"{name}: " + ", ".join(str(x.name) for x in p))
    np_path = out_dir / "figure_numbers.json"
    np_path.write_text(json.dumps(numbers, indent=2, default=str) + "\n")
    paths.append(np_path)
    write_run_record("scripts/15_figures.py", inputs=[*inputs.values(), results_json, *(r["path"] for r in rounds)],
                     outputs=paths, counts={"n_figures": len(FG.FIGURE_NAMES)})
    print(f"Figures written to {out_dir} (numbers drawn: {np_path.name}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
