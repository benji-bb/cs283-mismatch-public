#!/usr/bin/env python
"""Step 12: compare the LLM's labels with the reconciled gold set and write the gate (spec 7.4).

Usage:
    # the gate set (default llm.gate_set = validation30: validation30 + every
    # validation_topup<k>; D-042). Give one --run per labelled set:
    .venv/bin/python scripts/12_llm_vs_gold.py --run <validation30_run> [--run <topup1_run> ...]
    # one top-up batch alone (reported, never unlocks the full run):
    .venv/bin/python scripts/12_llm_vs_gold.py --run <topup1_run> --set validation_topup1

Uses the same metrics and gate rule as scripts/08 (``agreement.compare_labels``; D-016):
unweighted kappa on Variable B max level >= 0.7, and per core Variable A category kappa
>= 0.7 (PABAK >= 0.7 for a rare category). One extra gate row checks coverage: the share of
gold decisions with a valid LLM label must reach llm.gate_min_coverage (default 1.0).
``overall`` is PASS only if every row is PASS. If no gold decision has a valid LLM label,
the gate is written as FAIL with coverage 0.

Several runs (validation30 and top-ups) must share model, prompt, rulebook and request
settings (request_config_sha256).

Primary comparison: final LLM labels as produced (labels with unresolved evidence are kept
and counted). Secondary (reported, not gated): the same metrics excluding decisions with
any unresolved quote.

Inputs:  llm_runs/<run_id>/final.jsonl (scripts/11), data/processed/gold_<set>.parquet (scripts/09)
         for every member set.
Outputs: results/llm_vs_gold/<gate_id>/{report.md, metrics.json, metrics_excl_unresolved.json,
         gate.csv, gate.json}; results/llm_vs_gold/gate_latest.json only when the compared sets
         are the configured gate set and the runs are real (checked by scripts/10 before a full run).
Exit codes: 0 gate PASS, 1 gate FAIL, 2 refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import analysis as AN  # noqa: E402
from mismatch import llm_label as L  # noqa: E402
from mismatch.config import PROJECT_ROOT, load_config, write_run_record  # noqa: E402


def coverage_row(n_gold: int, n_llm: int, threshold: float) -> dict[str, Any]:
    cov = n_llm / n_gold if n_gold else 0.0
    return {"statistic": "LLM coverage of gold set", "measure": "share with valid LLM label", "value": cov,
            "ci_low": None, "ci_high": None, "threshold": threshold, "n": n_gold, "prevalence": None,
            "result": "PASS" if n_gold and cov >= threshold - 1e-12 else "FAIL",
            "note": f"{n_llm} of {n_gold} gold decisions have a valid LLM label"}


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
                                     for v in r.values) + " |")
    return "\n".join(out)


def _fail_gate_rows(n_gold: int, threshold: float, reason: str) -> pd.DataFrame:
    row = coverage_row(n_gold, 0, threshold)
    row["note"] = f"0 of {n_gold} gold decisions have a valid LLM label ({reason})"
    return pd.DataFrame([row])


def main(argv: Sequence[str] | None = None, *, cfg: Mapping[str, Any] | None = None, root: Path | None = None,
         echo: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, action="append", help="final LLM run id (repeatable: one per member set)")
    ap.add_argument("--set", default=None, help="set to compare (default llm.gate_set = validation30: validation30 + every top-up)")
    ap.add_argument("--allow-mock", action="store_true", help="tests only: compare a mock run (never updates gate_latest)")
    args = ap.parse_args(argv)
    cfg = cfg or load_config()
    paths = L.Paths(Path(root) if root else PROJECT_ROOT, cfg)
    llm = cfg.get("llm", {})
    agr = cfg.get("agreement", {})
    set_name = args.set or llm.get("gate_set", L.DEFAULT_GATE_SET)
    members = L.gate_member_sets(paths, set_name)
    try:
        runs, finals_by_id = [], {}
        for rid in args.run:
            run, recs = L.read_final(paths, rid)
            if run.meta.get("mock") and not args.allow_mock:
                raise L.GuardError(f"{rid} is a mock run; its labels are fake. Use --allow-mock only in tests.")
            if run.meta.get("set") not in members:
                raise L.GuardError(f"Run {rid} labelled set {run.meta.get('set')!r}, which is not part of "
                                   f"{set_name!r} = {members}.")
            runs.append(run)
            for r in recs:
                finals_by_id[str(r["decision_id"])] = r
        run_sets = [r.meta.get("set") for r in runs]
        if sorted(run_sets) != sorted(members):
            raise L.GuardError(f"{set_name!r} needs exactly one --run per member set {members}; the runs given "
                               f"labelled {run_sets}.")
        diff = L.same_fingerprint(runs)
        if diff:
            raise L.GuardError("The runs differ and cannot be pooled: " + "; ".join(diff))
        # Each member set has its own gold_<set>.parquet; the gold files are never merged on disk (D-030a).
        found, _notes = AN.resolve_gold_sets(paths.processed_dir, members)
        found_map = dict(found)
        missing = [str(paths.processed_dir / f"gold_{m}.parquet") for m in members if m not in found_map]
        if missing:
            raise L.GuardError(f"{', '.join(missing)} not found: reconcile the human labels first (scripts/09).")
        gold_paths = [Path(found_map[m]) for m in members]  # only sets that have a sample file
    except L.GuardError as exc:
        echo(f"REFUSED: {exc}")
        return 2

    mcd = A.mentioned_counts_as_duty_from_config(cfg)
    gold = A.normalize_label_table(pd.concat([pd.read_parquet(g) for g in gold_paths], ignore_index=True), mcd)
    finals = list(finals_by_id.values())
    valid = [r for r in finals if r.get("status") == "ok" and r.get("labels")]
    gold_ids = set(gold["decision_id"])
    threshold = float(llm.get("gate_min_coverage", 1.0))
    valid_gold = [r for r in valid if str(r["decision_id"]) in gold_ids]
    res = None
    ids: set[str] = set()
    if not valid_gold:
        gate = _fail_gate_rows(len(gold_ids), threshold, "no valid LLM labels for the gold decisions")
        llm_tab = gold_sub = None
    else:
        llm_tab = A.llm_outputs_to_table(valid_gold)
        llm_tab = llm_tab[llm_tab["decision_id"].isin(gold_ids)].reset_index(drop=True)
        ids = set(llm_tab["decision_id"])
        gold_sub = gold[gold["decision_id"].isin(ids)].reset_index(drop=True)
        gc = A.GateConfig.from_config(cfg)
        kw = dict(name_1="llm", name_2="gold", gate_config=gc, n_boot=int(agr.get("bootstrap_reps", 2000)),
                  seed=int(agr.get("bootstrap_seed", 20261117)), ci_level=float(agr.get("ci_level", 0.95)),
                  prevalence_from="reference",  # gold is table_2: rarity rule uses gold prevalence (D-028e)
                  mentioned_counts_as_duty=mcd)
        res = A.compare_labels(llm_tab, gold_sub, **kw)
        gate = pd.concat([res.gate.copy(), pd.DataFrame([coverage_row(len(gold_ids), len(ids), threshold)])],
                         ignore_index=True)

    unresolved = {str(r["decision_id"]) for r in valid_gold if r.get("unresolved_paths")}
    secondary = None
    keep = sorted(ids - unresolved)
    if res is not None and unresolved and len(keep) >= 2:
        r2 = A.compare_labels(llm_tab[llm_tab["decision_id"].isin(keep)].reset_index(drop=True),
                              gold_sub[gold_sub["decision_id"].isin(keep)].reset_index(drop=True), **kw)
        secondary = {"n": len(keep), "gate": r2.gate.to_dict(orient="records"), "metrics": r2.metrics}

    rows = json.loads(gate.to_json(orient="records"))
    g = L.write_gate_file(paths, runs, set_name, rows, gate_members=members, extra={
        "n_gold": len(gold_ids), "n_compared": len(ids), "n_with_unresolved_evidence": len(unresolved),
        "gold_paths": [str(x) for x in gold_paths]})
    out = paths.gate_dir / g["run_id"]
    gate.to_csv(out / "gate.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res.metrics if res else {}, indent=2, default=str) + "\n")
    if secondary:
        (out / "metrics_excl_unresolved.json").write_text(json.dumps(secondary, indent=2, default=str) + "\n")
    if res is not None:
        for name, cm in res.confusion.items():
            cm.to_csv(out / f"confusion_{name}.csv")
    r0 = runs[0]
    report = [f"# LLM vs gold: run(s) {', '.join(f'`{r.run_id}`' for r in runs)} on `{set_name}` ({' + '.join(members)})",
              "",
              f"Model {r0.meta['model']}; prompt {r0.meta.get('prompt_version')} sha256 {r0.meta['prompt_sha256'][:12]}...; "
              f"rulebook sha256 {r0.meta['rulebook_sha256'][:12]}...; request settings sha256 "
              f"{str(r0.meta.get('request_config_sha256'))[:12]}..."
              f"{' (MOCK RUN: labels are fake)' if g['mock'] else ''}",
              f"Gold decisions: {len(gold_ids)}; compared (valid LLM label): {len(ids)}; with an unresolved quote: "
              f"{len(unresolved)} (kept in the primary comparison).", "",
              "## Gate (D-016 thresholds plus coverage)", "", _md_table(gate), "",
              f"**Overall: {g['overall']}** (PASS only if every row passes; UNDEFINED counts as not passed).",
              ("This is the configured gate set; gate_latest.json " + ("was updated." if not g["mock"] else
               "was NOT updated (mock run).")) if g["is_gate_set"] else
              f"This is not the configured gate set ({L.gate_member_sets(paths)}); gate_latest.json was not updated.",
              ""]
    if res is not None and res.warnings:
        report += ["## Warnings", ""] + [f"- {w}" for w in res.warnings] + [""]
    if secondary:
        report += ["## Secondary: excluding decisions with unresolved quotes (not gated)", "",
                   _md_table(pd.DataFrame(secondary["gate"])), ""]
    report += ["Full metrics: metrics.json. This report describes agreement; the gate file is what "
               "scripts/10 checks before the full run."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    echo("\n".join(report))
    write_run_record("scripts/12_llm_vs_gold.py", inputs=[str(r.final_path) for r in runs] + [str(x) for x in gold_paths],
                     outputs=[str(out / "gate.json")], counts={"n_gold": len(gold_ids), "n_compared": len(ids)},
                     extra={"run_ids": [r.run_id for r in runs], "overall": g["overall"], "mock": g["mock"],
                            "set": set_name, "is_gate_set": g["is_gate_set"]},
                     log_path=paths.root / "results" / "run_log.jsonl")
    return 0 if g["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
