#!/usr/bin/env python
"""Step 14: final analysis (spec 8).

Usage:
    .venv/bin/python scripts/14_analysis.py [--stretch] [--table PATH]

Without --table, the analysis table is assembled from:
    data/interim/frame.parquet                       court, date, party metadata
    data/processed/gold_<set>.parquet                for each set matching analysis.gold_sets (source 'gold');
                                                     glob patterns allowed, default [validation30, "validation_topup*"] (D-042)
                                                     so top-up gold counts as 'gold' (D-028a)
    data/processed/gold_flagged_review.parquet       optional; Variable A for flagged decisions
    analysis.llm_labels_path                         optional; LLM label table from scripts/13 (source 'llm'),
                                                     llm_runs/<full_run_id>/llm_labels.parquet; null/empty = none yet
and saved to analysis.table_path (derived; regenerated every run).

Outputs to results/analysis/: attrition.csv, crosstab.csv, trend.csv,
trend_courts_present.csv, regression.csv, robustness.csv, results.json, summary.md,
figures/*.png with the data behind each figure as figures/*.csv.
--stretch adds the peer-review robustness checks (none_stated as mismatch, overall and
restricted to misrepresented/false_quote; strict vs lenient; catch-matrix; mixed-party rows
excluded). The "Charlotin 'Alleged' rows excluded" check always runs when frame.parquet has
the `alleged` column (otherwise a "not available" row is written).
The regression's reference court level is analysis.reference_court_level (default trial,
D-028c); if the court-level control is dropped, summary.md says so at the top.
A '5_states_duty' placeholder row in results/attrition.csv (empty counts) is replaced by
the states-duty step computed here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import analysis as AN  # noqa: E402
from mismatch.config import load_config, resolve, write_run_record  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=None, help="use this analysis table (parquet/csv) instead of assembling one")
    ap.add_argument("--stretch", action="store_true", help="also run the stretch robustness checks")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    an = cfg.get("analysis", {})
    settings = AN.AnalysisSettings.from_config(cfg)
    inputs: list[Path] = []

    if args.table:
        tp = Path(args.table)
        if not tp.exists():
            print(f"ERROR: analysis table {tp} not found", file=sys.stderr)
            return 1
        table = pd.read_parquet(tp) if tp.suffix == ".parquet" else pd.read_csv(tp, dtype={"decision_id": str})
        inputs.append(tp)
    else:
        frame_path = resolve(cfg["frame"]["path"])
        if not frame_path.exists():
            print(f"ERROR: {frame_path} not found; run scripts/02_build_frame.py first.", file=sys.stderr)
            return 1
        frame = pd.read_parquet(frame_path)
        inputs.append(frame_path)
        gold_dir = resolve(cfg.get("agreement", {}).get("gold_dir", "data/processed"))
        golds = []
        found, gnotes = AN.resolve_gold_sets(gold_dir, an.get("gold_sets", list(AN.DEFAULT_GOLD_SETS)))
        for n in gnotes:
            print(f"NOTE: {n}", file=sys.stderr)
        for sname, p in found:
            golds.append(pd.read_parquet(p))
            inputs.append(p)
            print(f"Gold set {sname}: {p}", file=sys.stderr)
        flagged = None
        fp = gold_dir / f"gold_{an.get('flagged_set', 'flagged_review')}.parquet"
        if fp.exists():
            flagged = pd.read_parquet(fp)
            inputs.append(fp)
        llm = None
        lp_cfg = an.get("llm_labels_path")
        if lp_cfg is None or not str(lp_cfg).strip():
            print("NOTE: analysis.llm_labels_path is not set: no LLM labels yet, so the analysis uses hand-coded gold "
                  "only. After scripts/13, set it to llm_runs/<full_run_id>/llm_labels.parquet.", file=sys.stderr)
        else:
            lp = resolve(str(lp_cfg))
            if lp.exists():
                llm = pd.read_parquet(lp)
                inputs.append(lp)
            else:
                print(f"NOTE: analysis.llm_labels_path = {lp} does not exist; continuing without LLM labels.", file=sys.stderr)
        if not golds and llm is None:
            print("ERROR: no gold sets and no LLM labels found; nothing to analyse. "
                  "Run scripts/09_reconcile.py (and/or the LLM pipeline) first.", file=sys.stderr)
            return 1
        try:
            table = AN.assemble_analysis_table(frame, golds, llm=llm, flagged=flagged,
                                               a_source=str(an.get("a_source", "llm")))
        except ValueError as exc:
            print(f"ERROR assembling the analysis table: {exc}", file=sys.stderr)
            return 1
        # D-053: keep only decisions whose text passed attrition steps 4 and 4b (text_status
        # readable), so the analysed set matches the sample flow. The full LLM run also labels
        # texts later removed as likely non-English.
        ts_path = resolve(cfg.get("extract", {}).get("text_status_path", "data/interim/text_status.csv"))
        if ts_path.exists():
            ts = pd.read_csv(ts_path, dtype={"decision_id": str})
            table, dropped = AN.keep_readable(table, ts)
            inputs.append(ts_path)
            if dropped:
                print(f"NOTE: dropped {len(dropped)} labelled decision(s) whose text is not readable "
                      f"(attrition steps 4/4b): {', '.join(dropped)}", file=sys.stderr)
        tpath = resolve(an.get("table_path", "data/processed/analysis_table.parquet"))
        tpath.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(tpath, index=False)

    prior_path = resolve(cfg["frame"].get("attrition_path", "results/attrition.csv"))
    prior = pd.read_csv(prior_path) if prior_path.exists() else None
    if prior is not None:
        inputs.append(prior_path)
    try:
        res = AN.run_analysis(table, settings, prior_attrition=prior, stretch=args.stretch)
    except ValueError as exc:
        print(f"ERROR: invalid analysis table: {exc}", file=sys.stderr)
        return 1
    out_dir = resolve(an.get("output_dir", "results/analysis"))
    paths = AN.write_outputs(res, out_dir, settings, args.stretch)
    write_run_record("scripts/14_analysis.py", inputs=inputs, outputs=paths,
                     counts={"n_table": len(table), "n_by_source": res.n_by_source, "n_duty": res.main["n"],
                             "mismatch_k": res.main["k"], "stretch": args.stretch})
    print(f"Analysis written to {out_dir}. Main mismatch rate: {res.main['k']}/{res.main['n']} duty-stating decisions"
          + (f" = {res.main['rate']:.1%} (95% Wilson CI {res.main['ci_low']:.1%} to {res.main['ci_high']:.1%})." if res.main['n'] else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
