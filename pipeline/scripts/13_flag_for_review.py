#!/usr/bin/env python
"""Step 13: build the flagged-review set after the full LLM run (spec 4, 7.5; D-030c, D-030f).

Usage:
    .venv/bin/python scripts/13_flag_for_review.py --run <full_run_id> [--run <another_run_id>] [--force]

A decision is flagged when the final LLM Variable A differs from Charlotin's on any core
category (fabricated, misrepresented, false_quote). Also flagged, so a human looks at them:
decisions whose LLM output is invalid, refused or errored, and decisions with an unresolved
Variable A quote. Hand-coded decisions (practice, pilot20, validation30, validation_topup<k>)
are never flagged.

Outputs (real runs):
    data/samples/flagged_review.csv          SAMPLE_COLUMNS only (decision_id, set, order): the file
                                             the coding app opens. No LLM output, no Charlotin strata.
    data/samples/flagged_review_strata.csv   STRATA_COLUMNS (Charlotin-derived; coders do not open it)
    llm_runs/<run_id>/flagged_review_manifest.csv   reason per decision (generic: llm_differs,
                                             unresolved_evidence, invalid_output), for the analysts
    llm_runs/<run_id>/llm_labels.parquet     label table of the valid final LLM labels with
                                             a_<cat>_unresolved / b_unresolved flags (analysis input)
<run_id> is the last --run given. LLM output is kept under llm_runs/ so a coder working on the
flagged-review set does not come across it (D-030f). Do not open the manifest or the label table
until both flagged-review submissions are in.

With several --run: refused unless model, prompt hash, rulebook hash and request_config_sha256
are identical. Refuses to replace an existing, different flagged_review.csv once coding on it has
started (coding/local/*/flagged_review.jsonl or a submission exists) unless --force.
Mock runs write everything inside their run directory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import llm_label as L  # noqa: E402
from mismatch.config import PROJECT_ROOT, load_config, write_run_record  # noqa: E402

BLINDING_NOTE = ("NOTE FOR CODERS: do not open {manifest} or {labels} (they contain LLM output and the reason "
                 "each decision was flagged) until both flagged-review submissions are in. Also do not open "
                 "{strata} (Charlotin-derived).")


def coding_started(paths: L.Paths) -> list[str]:
    hits = [str(p) for p in paths.coding_local_dir.glob("*/flagged_review.jsonl")]
    hits += [str(p) for p in paths.submissions_dir.glob("*_flagged_review.jsonl")]
    return hits


def main(argv: Sequence[str] | None = None, *, cfg: Mapping[str, Any] | None = None, root: Path | None = None,
         echo: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, action="append", help="final LLM run id (repeatable)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-mock", action="store_true", help="tests/dry runs: outputs stay in the run directory")
    args = ap.parse_args(argv)
    cfg = cfg or load_config()
    paths = L.Paths(Path(root) if root else PROJECT_ROOT, cfg)
    finals: dict[str, dict[str, Any]] = {}
    mock = False
    runs = []
    try:
        for rid in args.run:
            run, recs = L.read_final(paths, rid)
            if run.meta.get("mock"):
                if not args.allow_mock:
                    raise L.GuardError(f"{rid} is a mock run (fake labels). Use --allow-mock only for dry runs.")
                mock = True
            runs.append(run)
            for r in recs:  # later runs override earlier ones for the same decision
                finals[str(r["decision_id"])] = r
        diff = L.same_fingerprint(runs)
        if diff:
            raise L.GuardError("The runs cannot be combined: " + "; ".join(diff))
    except L.GuardError as exc:
        echo(f"REFUSED: {exc}")
        return 2
    seed = int((cfg.get("sampling") or {}).get("seed", (cfg.get("probe") or {}).get("seed", 20261117)))
    sample, strata, manifest = L.build_flagged_review(paths, finals.values(), seed)

    out_dir = paths.run_dir(args.run[-1])
    manifest_path, labels_path = out_dir / "flagged_review_manifest.csv", out_dir / "llm_labels.parquet"
    if mock:
        sample_path, strata_path = out_dir / "flagged_review.csv", out_dir / "flagged_review_strata.csv"
    else:
        sample_path, strata_path = paths.flagged_review, paths.flagged_review_strata
        if sample_path.exists() and not args.force:
            old = pd.read_csv(sample_path, dtype={"decision_id": str})
            same = old["decision_id"].astype(str).tolist() == sample["decision_id"].tolist()
            started = coding_started(paths)
            if started and not same:
                echo("REFUSED: flagged_review.csv already exists, differs from the new set, and coding on it has "
                     f"started ({', '.join(started)}). Use --force only after agreeing how to handle this.")
                return 2
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(sample_path, index=False)
    strata.to_csv(strata_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    table = L.llm_label_table(finals.values())
    if len(table):
        table.to_parquet(labels_path, index=False)
    echo(f"Flagged {len(sample)} of {len(finals)} decisions -> {sample_path} (strata: {strata_path}); "
         f"reasons -> {manifest_path}; LLM label table ({len(table)} decisions) -> {labels_path}.")
    echo(BLINDING_NOTE.format(manifest=manifest_path, labels=labels_path, strata=strata_path))
    if not mock:
        echo(f"For scripts/14: set analysis.llm_labels_path to {labels_path.relative_to(paths.root)} in "
             f"config/config.yaml.")
    write_run_record("scripts/13_flag_for_review.py", inputs=[str(paths.run_dir(r) / "final.jsonl") for r in args.run],
                     outputs=[str(sample_path), str(strata_path), str(manifest_path), str(labels_path)],
                     counts={"n_final": len(finals), "n_flagged": len(sample), "n_valid": len(table)},
                     extra={"runs": args.run, "mock": mock}, log_path=paths.root / "results" / "run_log.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
