#!/usr/bin/env python
"""Step 09: build the gold set for a double-coded set (spec 6.2; D-010).

Usage:
    .venv/bin/python scripts/09_reconcile.py --set validation30     # gold set: validation30 + every top-up
    .venv/bin/python scripts/09_reconcile.py --set validation_topup1
    .venv/bin/python scripts/09_reconcile.py --set flagged_review --a-only
    .venv/bin/python scripts/09_reconcile.py --set validation30 --a-by-discussion   (D-011a fallback only)

--set accepts practice, pilot20, validation30, validation50, flagged_review or validation_topup<k>.
Reads ONLY coding/submissions/ (never coding/local/ or llm_runs/).

D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only (it is not
reconciled into the gold set; analysis.gold_sets does not list it).

* Core Variable A (fabricated / misrepresented / false_quote) is set ONLY by the
  Charlotin overrule rule: final = Charlotin's value unless BOTH coders reject it.
* Every other field: the coders' agreed Step-1 value, or the resolution written into
  results/agreement/<set>/disagreements.csv (`resolution` + `resolution_rationale`).
  The script refuses to run while any required resolution is missing or invalid.
* Resolutions written on core Variable A rows are ignored (D-010) and listed in the
  override summary. Decisions with cannot_determine plus a core category are listed too.
* --a-only (flagged_review): reconcile Variable A only; other gold columns stay empty.
* --set validation30 reconciles validation30 and every validation_topup<k> (D-011c), each
  into its own gold_<set>.parquet, using results/agreement/validation30/disagreements.csv
  from scripts/08 --set validation30, plus any resolutions in the per-top-up files
  results/agreement/validation_topup<k>/disagreements.csv (refused if two files disagree).
  The D-011a trigger is decided on validation30 + top-ups together
  (results/override_summary_validation30.md/.json covers all of them).
* --a-by-discussion-decision D-049: allows --a-by-discussion by the coders' decision even
  when the trigger is not exceeded (gold Variable A = the coders' jointly agreed reading).
* --a-by-discussion: the D-011a fallback ("code Variable A ourselves"). Allowed only when
  the overrule rate on validation30 + top-ups exceeds the trigger (D-011a). Every core
  Variable A disagreement in disagreements.csv must then be resolved; gold Variable A
  comes from the agreed/resolved Step-1 labels instead of the overrule rule. Applying the
  fallback is a user decision: do not use this flag without it.

Outputs:
    data/processed/gold_<set>.parquet        schemas.GOLD_COLUMNS (one per set)
    results/override_log.csv                 rows for each set replaced (other sets kept)
    results/override_summary_<set>.md/.json  both-accept / one-reject / both-reject; overrule rate vs 20% (D-011a);
                                             for validation30 with top-ups, one per member set plus the pooled
                                             override_summary_validation30 (which decides the trigger)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import reconcile as R  # noqa: E402
from mismatch import schemas as S  # noqa: E402
from mismatch.config import load_config, resolve, write_run_record  # noqa: E402
from mismatch.schemas import CORE_CATEGORIES  # noqa: E402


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
    ap.add_argument("--resolutions", default=None,
                    help="filled disagreements file (default results/agreement/<set>/disagreements.csv)")
    ap.add_argument("--a-only", action="store_true", help="reconcile Variable A only (flagged_review)")
    ap.add_argument("--a-by-discussion", action="store_true",
                    help="D-011a fallback: gold Variable A by discussion; allowed only when the overrule trigger is exceeded")
    ap.add_argument("--a-by-discussion-decision", default=None, metavar="DECISION",
                    help="D-049: use --a-by-discussion by the coders' decision even though the overrule trigger "
                         "is not exceeded; give the decision-log entry (recorded in the run record)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    if args.a_by_discussion_decision and not args.a_by_discussion:
        ap.error("--a-by-discussion-decision needs --a-by-discussion")
    if args.a_only and args.a_by_discussion:
        ap.error("--a-only and --a-by-discussion cannot be combined")
    if args.a_by_discussion and args.set.startswith(A.TOPUP_PREFIX):
        ap.error(f"--a-by-discussion for a top-up set: run it with --set {A.GATE_BASE_SET} "
                 "(the D-011a trigger is defined on validation30 + top-ups, D-042)")
    cfg = load_config(args.config)
    acfg = cfg.get("agreement", {})
    coders = cfg["project"]["coders"]
    sub_dir = resolve(acfg.get("submissions_dir", "coding/submissions"))
    samples_dir = resolve(acfg.get("samples_dir", "data/samples"))
    set_names = A.member_sets(args.set, samples_dir, sub_dir, coders)
    name = args.set
    try:
        _pooled, per = A.load_pooled_sets(sub_dir, coders, set_names, samples_dir)
    except A.SubmissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    res_path = Path(args.resolutions) if args.resolutions else resolve(acfg.get("output_dir", "results/agreement")) / name / "disagreements.csv"
    resolutions = None
    inputs = [p for ls in per.values() for p in ls.paths]
    sources = {str(res_path): pd.read_csv(res_path, dtype=str, keep_default_na=False) if res_path.exists() else None}
    if len(set_names) > 1 and not args.resolutions:
        agr_dir = resolve(acfg.get("output_dir", "results/agreement"))
        for sname in set_names[1:]:
            pp = agr_dir / sname / "disagreements.csv"
            if pp.exists():
                sources[str(pp)] = pd.read_csv(pp, dtype=str, keep_default_na=False)
    try:
        resolutions = A.combine_resolution_sources(sources)
    except A.ResolutionConflict as exc:
        print(f"REFUSING to build the gold set for {name}.\n{exc}", file=sys.stderr)
        return 2
    inputs += [Path(k) for k, v in sources.items() if v is not None]
    if not res_path.exists() and not args.a_only:
        print(f"NOTE: {res_path} not found; continuing only if the coders agree on every resolvable field.", file=sys.stderr)

    frame_path = resolve(cfg.get("frame", {}).get("path", "data/interim/frame.parquet"))
    frame_ch = None
    if frame_path.exists():
        fr = pd.read_parquet(frame_path)
        frame_ch = fr[["decision_id"] + [f"charlotin_{c}" for c in CORE_CATEGORIES]]
        inputs.append(frame_path)
    mcd = A.mentioned_counts_as_duty_from_config(cfg)
    trigger = float(acfg.get("overrule_rate_trigger", 0.20))
    common = dict(frame_charlotin=frame_ch, overrule_trigger=trigger, a_only=args.a_only, mentioned_counts_as_duty=mcd)

    # pass 1: overrule rule for every set (also decides the D-011a trigger on validation30 + top-ups)
    outs: dict[str, R.ReconcileResult] = {}
    try:
        for sname, ls in per.items():
            c1, c2 = ls.coders
            outs[sname] = R.reconcile(sname, ls.blind[c1], ls.blind[c2], ls.charlotin[c1], ls.charlotin[c2], resolutions,
                                      coder_1=c1, coder_2=c2, amend_1=ls.amend[c1], amend_2=ls.amend[c2], **common)
        pooled_summary = None
        if len(per) > 1:
            pooled_log = pd.concat([o.override_log for o in outs.values()], ignore_index=True)
            # D-011a: the rate on validation30 + top-ups together decides the trigger (D-042)
            pooled_summary = R.override_summary(pooled_log, name, trigger)
            pooled_summary["n_decisions"] = sum(o.summary["n_decisions"] for o in outs.values())
            pooled_summary["sets_pooled"] = set_names
        if args.a_by_discussion:
            exceeded = (pooled_summary or outs[set_names[0]].summary)["overall"]["trigger_exceeded"]
            if args.a_by_discussion_decision and not exceeded:
                print(f"NOTE: Variable A by discussion although the overrule trigger is not exceeded, by decision "
                      f"{args.a_by_discussion_decision}.", file=sys.stderr)
                exceeded = True
            for sname, ls in per.items():
                c1, c2 = ls.coders
                outs[sname] = R.reconcile(sname, ls.blind[c1], ls.blind[c2], ls.charlotin[c1], ls.charlotin[c2], resolutions,
                                          coder_1=c1, coder_2=c2, amend_1=ls.amend[c1], amend_2=ls.amend[c2],
                                          a_by_discussion=True, trigger_exceeded=exceeded, **common)
    except R.UnresolvedDisagreements as exc:
        print(f"REFUSING to build the gold set for {name}.\n{exc}", file=sys.stderr)
        return 2

    gold_dir = resolve(acfg.get("gold_dir", "data/processed"))
    gold_dir.mkdir(parents=True, exist_ok=True)
    log_path = resolve(acfg.get("override_log_path", "results/override_log.csv"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(log_path, dtype={"decision_id": str}, keep_default_na=False) if log_path.exists() else None
    written: list[Path] = []
    for sname, out in outs.items():
        gold_path = gold_dir / f"gold_{sname}.parquet"
        out.gold.to_parquet(gold_path, index=False)
        existing = R.merge_override_log(existing, out.override_log, sname)
        written.append(gold_path)
        if not (pooled_summary is not None and sname == name):   # validation30's summary is the pooled one below
            sum_md = log_path.parent / f"override_summary_{sname}.md"
            sum_json = log_path.parent / f"override_summary_{sname}.json"
            sum_md.write_text(R.render_summary_md(out.summary))
            sum_json.write_text(json.dumps(out.summary, indent=2, default=str))
            written += [sum_md, sum_json]
        for w in out.summary.get("warnings", []):
            print(f"WARNING [{sname}]: {w}", file=sys.stderr)
        print(f"Gold set written: {gold_path} (n = {len(out.gold)} decisions; Variable A source: {out.summary['a_source']})")
    existing.to_csv(log_path, index=False)
    written.append(log_path)
    if pooled_summary is not None:
        # validation30 + top-ups together: the summary D-011a uses (D-042)
        pmd = log_path.parent / f"override_summary_{name}.md"
        pjs = log_path.parent / f"override_summary_{name}.json"
        pmd.write_text(R.render_summary_md(pooled_summary))
        pjs.write_text(json.dumps(pooled_summary, indent=2, default=str))
        written += [pmd, pjs]

    o = (pooled_summary or outs[set_names[0]].summary)["overall"]
    write_run_record("scripts/09_reconcile.py", inputs=inputs, outputs=written,
                     counts={"set": name, "sets": set_names, "n_decisions": sum(len(x.gold) for x in outs.values()),
                             "pairs": o["pairs"], "overruled": o["both_reject_overruled"], "overrule_rate": o["overrule_rate"],
                             "trigger_exceeded": o["trigger_exceeded"], "a_only": args.a_only,
                             "a_by_discussion": args.a_by_discussion,
                             "a_by_discussion_decision": args.a_by_discussion_decision})
    rate = o["overrule_rate"]
    rate_s = "undefined" if rate != rate else f"{rate:.1%}"
    print(f"Override counts ({name}{' + top-ups' if len(set_names) > 1 else ''}): both accept {o['both_accept']}, "
          f"one reject {o['one_reject_retained']}, both reject (overruled) {o['both_reject_overruled']} of {o['pairs']} pairs; "
          f"overrule rate {rate_s} (D-011a trigger > {o['trigger']:.0%}: "
          f"{'EXCEEDED' if o['trigger_exceeded'] else 'not exceeded'}).")
    if o["trigger_exceeded"] and not args.a_by_discussion:
        print("NOTE: the D-011a trigger is exceeded. The fallback ('code Variable A ourselves') is a separate mode "
              "(--a-by-discussion) and needs the user's decision first.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
