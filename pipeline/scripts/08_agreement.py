#!/usr/bin/env python
"""Step 08: inter-annotator agreement between the two coders (spec 6.1).

Usage:
    .venv/bin/python scripts/08_agreement.py --set pilot20          # calibration report (failed pilot; not gold)
    .venv/bin/python scripts/08_agreement.py --set validation30     # the gate set: validation30 + every top-up
    .venv/bin/python scripts/08_agreement.py --set validation_topup1

--set accepts practice, pilot20, validation30, validation50, flagged_review or validation_topup<k>.

D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only. --set
validation30 computes the instructor's inter-annotator agreement and the kappa gate on
validation30 plus every validation_topup<k> found (sample file
data/samples/validation_topup<k>.csv or a submission file), pooled into
results/agreement/validation30/ (one disagreements.csv, with a `set` column).
Each set is checked on its own, then the label tables are concatenated. Resolutions
already written in results/agreement/validation_topup<k>/disagreements.csv are carried
over; the script refuses if the same decision and field has different resolutions in
two files. The report adds the D-011c top-up rule (fewer than 25 decisions where both
coders state a duty) and the D-011a overrule rate, both on validation30 + top-ups.
--set pilot20 writes the same report for pilot20 alone (calibration only, reported in
the paper as a failed pilot).

Reads ONLY coding/submissions/<coder>_<set>.jsonl for both coders in config (verifying
each .sha256); never coding/local/ or llm_runs/. Checks that both submissions are
complete and cover the same decisions, and writes to results/agreement/<set>/:
    report.md                 human-readable report with the gate table
    metrics.json              every statistic (Step-1 blind labels; Step-2 Charlotin judgments)
    gate_table.csv            value, 95% bootstrap CI, threshold, PASS/FAIL per gated statistic,
                              and the number of resamples where the statistic was undefined
    confusion_<field>.csv     confusion matrices (Variable B max level, each Variable A option, states_duty)
    disagreements.csv         decision x field rows to discuss; fill `resolution` + `resolution_rationale`

states_duty and mismatch use the effective max B (a mentioned-only duty counts as
none_stated unless analysis.mentioned_counts_as_duty; D-028d).
Re-running keeps any resolutions already written in disagreements.csv.
This script reports; it does not decide what happens next.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import schemas as S  # noqa: E402
from mismatch.config import load_config, resolve, write_run_record  # noqa: E402


def set_name_arg(value: str) -> str:
    """argparse type: a sample set or validation_topup<k>."""
    if not S.is_known_set(value):
        raise argparse.ArgumentTypeError(
            f"unknown set {value!r}: use practice, pilot20, validation30, validation50, flagged_review or "
            "validation_topup<k>")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, type=set_name_arg)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    gate_run = args.set == A.GATE_BASE_SET   # validation30 + every top-up (D-042)
    cfg = load_config(args.config)
    acfg = cfg.get("agreement", {})
    coders = cfg["project"]["coders"]
    sub_dir = resolve(acfg.get("submissions_dir", "coding/submissions"))
    samples_dir = resolve(acfg.get("samples_dir", "data/samples"))
    set_names = A.member_sets(args.set, samples_dir, sub_dir, coders)
    name = args.set
    try:
        ls, _per = A.load_pooled_sets(sub_dir, coders, set_names, samples_dir)
    except A.SubmissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    c1, c2 = ls.coders
    out = resolve(acfg.get("output_dir", "results/agreement")) / name
    out.mkdir(parents=True, exist_ok=True)

    gc = A.GateConfig.from_config(cfg)
    mcd = A.mentioned_counts_as_duty_from_config(cfg)
    reps, seed, lvl = int(acfg.get("bootstrap_reps", 2000)), int(acfg.get("bootstrap_seed", 20261117)), float(acfg.get("ci_level", 0.95))
    res = A.compare_labels(ls.blind[c1], ls.blind[c2], name_1=c1, name_2=c2, gate_config=gc, n_boot=reps, seed=seed,
                           ci_level=lvl, mentioned_counts_as_duty=mcd, prevalence_from="pooled")
    charl = A.compare_charlotin(ls.charlotin[c1], ls.charlotin[c2], name_1=c1, name_2=c2, n_boot=reps, seed=seed, ci_level=lvl)

    dis = A.build_disagreements(ls.blind[c1], ls.blind[c2], name_1=c1, name_2=c2, amend_1=ls.amend[c1], amend_2=ls.amend[c2])
    dis.insert(1, "set", dis["decision_id"].map(ls.set_of).fillna(args.set))
    dis_path = out / "disagreements.csv"
    agr_dir = resolve(acfg.get("output_dir", "results/agreement"))
    sources = {str(dis_path): pd.read_csv(dis_path, dtype=str, keep_default_na=False) if dis_path.exists() else None}
    if len(set_names) > 1:
        # seed from the per-set files, so resolutions written for a top-up alone carry over (and vice versa)
        for sname in set_names[1:]:
            pp = agr_dir / sname / "disagreements.csv"
            if pp.exists():
                sources[str(pp)] = pd.read_csv(pp, dtype=str, keep_default_na=False)
    try:
        existing = A.combine_resolution_sources(sources)
    except A.ResolutionConflict as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    dis, orphans = A.merge_existing_resolutions(dis, existing)

    notes = [f"Sets included: {', '.join(set_names)} (n = {res.n} decisions)."] if len(set_names) > 1 else []
    notes.append(f"Amended Step-1 records: {c1} {len(ls.amend[c1])}, {c2} {len(ls.amend[c2])} (agreement uses blind records only).")
    for sname in set_names:
        if A.expected_ids_for_set(samples_dir, sname) is None:
            notes.append(f"No data/samples/{sname}.csv found: completeness was checked against the two coders' ID sets only.")
    if gate_run:
        notes.append("D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.")
        notes.append(A.topup_rule_note(res.metrics["n_both_state_duty"], res.n))
        notes.append("D-011a overrule rate: decided on validation30 + top-ups; see the Charlotin section.")
    elif args.set == "pilot20":
        notes.append("D-042: pilot20 is calibration only (not gold, not part of the gate); this report is reported "
                     "as the failed pilot.")
    if orphans:
        notes.append(f"{len(orphans)} earlier resolution(s) no longer match a current disagreement and were not carried over: "
                     + "; ".join(orphans))
        print("WARNING: " + notes[-1], file=sys.stderr)

    written = []
    dis.to_csv(dis_path, index=False)
    written.append(dis_path)
    res.gate.to_csv(out / "gate_table.csv", index=False)
    written.append(out / "gate_table.csv")
    for cname, cm in res.confusion.items():
        p = out / f"confusion_{cname}.csv"
        cm.to_csv(p)
        written.append(p)
    metrics = {"set": name, "sets_pooled": set_names, "coders": [c1, c2], "step1": res.metrics, "step2_charlotin": charl,
               "gate": res.gate.to_dict("records"), "warnings": res.warnings,
               "gate_config": gc.__dict__, "mentioned_counts_as_duty": mcd, "n_disagreement_rows": int(len(dis)),
               "n_resolution_required": int(dis["resolution_required"].astype(str).isin(["True", "true"]).sum())}
    if gate_run:
        metrics["n_both_state_duty"] = res.metrics["n_both_state_duty"]
        metrics["topup_indicated"] = bool(res.metrics["n_both_state_duty"] < A.TOPUP_MIN_DUTY_STATED)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    written.append(out / "metrics.json")
    report = A.render_report(name, res, charl, len(dis), metrics["n_resolution_required"], notes)
    (out / "report.md").write_text(report)
    written.append(out / "report.md")

    write_run_record("scripts/08_agreement.py", inputs=ls.paths, outputs=written,
                     counts={"set": name, "sets_pooled": set_names, "n_decisions": res.n, "n_disagreement_rows": len(dis),
                             "n_resolution_required": metrics["n_resolution_required"],
                             "gate": {r["statistic"]: r["result"] for r in metrics["gate"]}})
    print(f"Agreement for {name}: n = {res.n} decisions. Outputs in {out}")
    print(res.gate[["statistic", "measure", "value", "ci_low", "ci_high", "threshold", "n_boot_undefined", "result"]].to_string(index=False))
    print(f"{metrics['n_resolution_required']} disagreement(s) need a resolution in {dis_path} before scripts/09.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
