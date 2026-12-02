#!/usr/bin/env python
"""Step 06: draw the practice, pilot and validation samples (spec 3.6; D-017, D-029a/b).

Usage:
    .venv/bin/python scripts/06_draw_samples.py                       # main draw (practice, pilot20, validation50)
    .venv/bin/python scripts/06_draw_samples.py --top-up 15 --batch 1 # extra stratified batch (D-011c)
    .venv/bin/python scripts/06_draw_samples.py --validation30        # 30-decision subsample of validation50 (D-038)
    .venv/bin/python scripts/06_draw_samples.py --allow-small --n-practice 2 --n-pilot 4 --n-validation 8
                                       # TEST ONLY: draw from a small frame into data/samples/_small_frame_test/

Sampling frame = frame decisions whose text is readable (data/interim/text_status.csv, which
scripts 03-04 produce). Draws are disjoint and deterministic (config sampling.seed).

Outputs (main draw), all in data/samples/:
  {practice,pilot20,validation50}.csv          schemas.SAMPLE_COLUMNS (decision_id, set, order): what coders use
  {practice,pilot20,validation50}_strata.csv   schemas.STRATA_COLUMNS (stratum, Charlotin error profile, ...).
                                               CODERS MUST NOT OPEN THESE (they reveal Charlotin's labels).
  validation50_allocation.csv, manifest.json (seed, frame hash, file hashes, allocation)
  and results/sample_vs_frame.md.

Top-ups (D-011c, D-029b): "--top-up N --batch K" writes validation_topup<K>.csv (+ _strata,
_allocation, manifest_validation_topup<K>.json). K must be given explicitly and batches
1..K-1 must exist; batch K excludes practice, pilot20, validation50 and batches 1..K-1.
Re-running the same command verifies the existing files instead of drawing again.

validation30 (D-038): "--validation30" writes validation30.csv (+ validation30_strata.csv,
manifest_validation30.json): a stratified subsample of the existing validation50 sample
(sampling.sizes.validation30 decisions, allocation proportional to validation50's strata,
at least one per stratum; RNG stream [seed, 3]). validation50.csv and its strata file are
only read, never written; the script first checks that validation50_strata.csv matches the
strata recomputed from the frame. Re-running verifies instead of drawing again.

Safety:
  * Refuses to draw if the readable frame has fewer than sampling.min_readable_frame decisions
    (e.g. before the bulk fetch), unless --allow-small, which writes to a separate test folder.
  * Never overwrites existing sample or strata files: if they exist, the draw is recomputed and
    must be byte-identical (then nothing happens); otherwise it stops before writing anything
    and explains why.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import sampling as sm  # noqa: E402
from mismatch.config import load_config, rel, resolve, sha256_file, write_run_record  # noqa: E402
from mismatch.schemas import SAMPLE_COLUMNS, STRATA_COLUMNS  # noqa: E402


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def _refuse(path: Path) -> None:
    sys.exit(f"ERROR: {path} already exists and a fresh draw would differ (the frame, seed or sizes changed "
             f"since it was drawn). Sample files are what coders work on, so they are never overwritten. "
             f"If you really need a new draw, move the old files to an archive folder first and record why "
             f"in docs/design_decisions.md.")


def write_or_verify(path: Path, content: str) -> str:
    """Write ``content`` if the file is new; if it exists it must be identical. Returns 'written'/'identical'."""
    if path.exists():
        if path.read_text(encoding="utf-8") == content:
            return "identical"
        _refuse(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return "written"


def write_or_verify_all(files: dict[Path, str]) -> dict[Path, str]:
    """Verify every existing file first (stop before writing anything if one differs), then write the new ones."""
    for path, content in files.items():
        if path.exists() and path.read_text(encoding="utf-8") != content:
            _refuse(path)
    return {path: write_or_verify(path, content) for path, content in files.items()}


def read_ids(path: Path) -> set[str]:
    df = pd.read_csv(path, dtype={"decision_id": str})
    if "decision_id" not in df.columns:
        sys.exit(f"ERROR: {path} has no decision_id column; it is not a sample file.")
    return set(df["decision_id"])


def top_up(args: argparse.Namespace, sframe: pd.DataFrame, out_dir: Path, seed: int, meta: dict,
           inputs: list[Path]) -> None:
    """Draw (or verify) validation_topup<K> (D-011c, D-029b)."""
    k, n = int(args.batch), int(args.top_up)
    if k < 1 or n < 1:
        sys.exit("ERROR: --top-up N and --batch K must both be at least 1.")
    name = f"validation_topup{k}"
    prior = ["practice", "pilot20", "validation50"] + [f"validation_topup{j}" for j in range(1, k)]
    missing = [p for p in prior if not (out_dir / f"{p}.csv").exists()]
    if missing:
        sys.exit(f"ERROR: --batch {k} needs these earlier sample files in {out_dir}, which are missing: "
                 f"{', '.join(m + '.csv' for m in missing)}. Run the main draw and earlier batches first.")
    excl: set[str] = set()
    for p in prior:
        excl |= read_ids(out_dir / f"{p}.csv")
    tab, alloc = sm.draw_topup(sframe, excl, n, seed, k, name)
    strata = sm.strata_table(sframe, tab)
    assert list(tab.columns) == list(SAMPLE_COLUMNS) and list(strata.columns) == list(STRATA_COLUMNS)
    csv_p, strata_p, alloc_p = out_dir / f"{name}.csv", out_dir / f"{name}_strata.csv", out_dir / f"{name}_allocation.csv"
    st = write_or_verify_all({csv_p: csv_text(tab), strata_p: csv_text(strata), alloc_p: csv_text(alloc)})
    man_p = out_dir / f"manifest_{name}.json"
    # Existing manifest: left byte-identical. New batch: drawn_at_utc. Missing manifest for an
    # existing batch: rewritten, stamped manifest_rewritten_at_utc (the draw time is unknown).
    if st[csv_p] == "written" or not man_p.exists():
        stamp = "drawn_at_utc" if st[csv_p] == "written" else "manifest_rewritten_at_utc"
        man = {**meta, "set": name, "batch": k, "n": len(tab), "excluded_sets": prior,
               "excluded_existing": len(excl), "set_sha256": sha256_file(csv_p),
               "strata_sha256": sha256_file(strata_p), "allocation": alloc.to_dict(orient="records"),
               stamp: dt.datetime.now(dt.timezone.utc).isoformat()}
        man_p.write_text(json.dumps(man, indent=1, default=str))
    verb = "drawn" if st[csv_p] == "written" else "already drawn; re-run verified it is identical"
    print(f"{name}: {len(tab)} decisions ({verb}); strata -> {strata_p.name} (coders must not open it); "
          f"allocation -> {alloc_p.name}")
    write_run_record("06_draw_samples.py", inputs=inputs, outputs=[csv_p, strata_p, alloc_p, man_p],
                     counts={"n": len(tab), "frame_n": len(sframe)},
                     extra={"top_up": name, "batch": k, "seed": seed, "status": st[csv_p]})


def validation30(sframe: pd.DataFrame, out_dir: Path, seed: int, n: int, meta: dict, inputs: list[Path]) -> None:
    """Draw (or verify) validation30, a stratified subsample of validation50 (D-038)."""
    name, parent = "validation30", "validation50"
    parent_p, parent_strata_p = out_dir / f"{parent}.csv", out_dir / f"{parent}_strata.csv"
    for p in (parent_p, parent_strata_p):
        if not p.exists():
            sys.exit(f"ERROR: {p} is missing. validation30 is drawn from the existing validation50 sample; "
                     f"run the main draw first.")
    parent_tab = pd.read_csv(parent_p, dtype={"decision_id": str})
    # validation50's strata must still be what the frame says, or the subsample would not be proportional to them
    if csv_text(sm.strata_table(sframe, parent_tab)) != parent_strata_p.read_text(encoding="utf-8"):
        sys.exit(f"ERROR: {parent_strata_p.name} differs from the strata recomputed from the current frame. "
                 f"Run 'make reproduce' and check git status before drawing {name}.")
    tab, alloc = sm.draw_subsample(sframe, set(parent_tab["decision_id"]), n, seed, name)
    strata = sm.strata_table(sframe, tab)
    assert list(tab.columns) == list(SAMPLE_COLUMNS) and list(strata.columns) == list(STRATA_COLUMNS)
    assert set(tab["decision_id"]) <= set(parent_tab["decision_id"]), "validation30 is not a subset (bug)"
    csv_p, strata_p = out_dir / f"{name}.csv", out_dir / f"{name}_strata.csv"
    st = write_or_verify_all({csv_p: csv_text(tab), strata_p: csv_text(strata)})
    man_p = out_dir / f"manifest_{name}.json"
    if st[csv_p] == "written" or not man_p.exists():
        stamp = "drawn_at_utc" if st[csv_p] == "written" else "manifest_rewritten_at_utc"
        man = {**meta, "set": name, "n": len(tab), "parent_set": parent, "parent_sha256": sha256_file(parent_p),
               "parent_strata_sha256": sha256_file(parent_strata_p), "rng_stream": [seed, sm.SET_INDEX[name]],
               "allocation_basis": f"proportional to {parent} strata, at least one per stratum (D-038)",
               "set_sha256": sha256_file(csv_p), "strata_sha256": sha256_file(strata_p),
               "allocation": alloc.to_dict(orient="records"), stamp: dt.datetime.now(dt.timezone.utc).isoformat()}
        man_p.write_text(json.dumps(man, indent=1, default=str))
    verb = "drawn" if st[csv_p] == "written" else "already drawn; re-run verified it is identical"
    print(f"{name}: {len(tab)} decisions from {parent} ({verb}); strata -> {strata_p.name} (coders must not open it)")
    write_run_record("06_draw_samples.py", inputs=inputs + [parent_p, parent_strata_p], outputs=[csv_p, strata_p, man_p],
                     counts={"n": len(tab), "parent_n": len(parent_tab), "frame_n": len(sframe)},
                     extra={"subsample": name, "parent": parent, "seed": seed, "status": st[csv_p]})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-small", action="store_true",
                    help="TEST ONLY: allow a frame below sampling.min_readable_frame; writes to sampling.small_test_dir")
    ap.add_argument("--n-practice", type=int)
    ap.add_argument("--n-pilot", type=int)
    ap.add_argument("--n-validation", type=int)
    ap.add_argument("--top-up", type=int, metavar="N", help="draw N more validation-style decisions (D-011c); "
                                                             "needs --batch K")
    ap.add_argument("--batch", type=int, metavar="K",
                    help="top-up batch number (1, 2, ...); re-running the same K verifies instead of redrawing")
    ap.add_argument("--validation30", action="store_true",
                    help="draw (or verify) validation30, a stratified subsample of validation50 (D-038)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    if args.validation30 and args.top_up is not None:
        sys.exit("ERROR: --validation30 and --top-up are separate draws; run them one at a time.")
    if (args.top_up is None) != (args.batch is None):
        sys.exit("ERROR: --top-up N and --batch K go together, e.g. '--top-up 15 --batch 1' for the first top-up. "
                 "The explicit batch number makes re-running the command safe (it verifies instead of drawing "
                 "a new batch; D-029b).")

    cfg = load_config(args.config)
    scfg = cfg["sampling"]
    seed = int(scfg["seed"])
    sizes = dict(scfg["sizes"])
    if any(v is not None for v in (args.n_practice, args.n_pilot, args.n_validation)):
        if not args.allow_small:
            sys.exit("ERROR: --n-practice/--n-pilot/--n-validation are for --allow-small test draws only; "
                     "change sampling.sizes in config/config.yaml for real draws.")
        sizes.update({k: v for k, v in (("practice", args.n_practice), ("pilot20", args.n_pilot),
                                        ("validation50", args.n_validation)) if v is not None})
    out_dir = resolve(scfg["small_test_dir"] if args.allow_small else scfg.get("out_dir", "data/samples"))
    svf_path = (out_dir / "sample_vs_frame.md") if args.allow_small else resolve(scfg["sample_vs_frame_path"])

    frame_path = resolve(cfg["frame"]["path"])
    ts_path = resolve((cfg.get("extract") or {}).get("text_status_path", "data/interim/text_status.csv"))
    for p, step in ((frame_path, "02_build_frame.py"), (ts_path, "03_fetch_texts.py and 04_extract_text.py")):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found. Run scripts/{step} first.")
    frame = pd.read_parquet(frame_path)
    ts = pd.read_csv(ts_path, dtype={"decision_id": str})
    sframe = sm.sampling_frame(frame, ts, scfg["year_buckets"])
    n_pending = int((ts["text_status"] == "pending").sum())
    min_n = int(scfg.get("min_readable_frame", 300))
    print(f"Readable frame: {len(sframe)} of {len(frame)} frame decisions ({n_pending} still pending fetch/extraction).")
    if len(sframe) < min_n and not args.allow_small:
        sys.exit(f"ERROR: only {len(sframe)} decisions have readable text, below sampling.min_readable_frame = {min_n}. "
                 f"Drawing now would sample from a small, unrepresentative subset. Fetch and extract the frame "
                 f"first (scripts 03 and 04). (--allow-small exists for testing only and writes to "
                 f"{scfg['small_test_dir']}.)")
    if args.allow_small:
        print(f"*** --allow-small: TEST DRAW written to {out_dir}; not for coding or analysis. ***")
    fhash = sm.frame_hash(sframe)
    unknown_strata = sframe[sframe["stratum"].str.contains("unknown")]["stratum"].value_counts().to_dict()
    if unknown_strata:
        print(f"Note: decisions in explicit 'unknown' strata: {unknown_strata}")

    meta = {"seed": seed, "frame_hash": fhash, "frame_n": len(sframe), "frame_path": rel(frame_path),
            "frame_file_sha256": sha256_file(frame_path), "text_status_sha256": sha256_file(ts_path),
            "snapshot_date": cfg["charlotin"]["snapshot_date"], "allow_small": bool(args.allow_small),
            "pending_text": n_pending, "strata": "year_bucket x court_system x error_profile (D-017)",
            "year_buckets": scfg["year_buckets"], "sampling_weight": 1.0}

    try:
        if args.top_up is not None:
            top_up(args, sframe, out_dir, seed, meta, [frame_path, ts_path])
            return
        if args.validation30:
            validation30(sframe, out_dir, seed, int(sizes.get("validation30", 30)), meta, [frame_path, ts_path])
            return
        sizes = {k: sizes[k] for k in ("practice", "pilot20", "validation50")}   # validation30: --validation30
        sets, alloc = sm.draw_main(sframe, sizes, seed)
        strata = {n: sm.strata_table(sframe, t) for n, t in sets.items()}
    except sm.SamplingError as exc:
        sys.exit(f"ERROR: {exc}")

    # disjointness and contract checks before anything is written
    ids = [set(t["decision_id"]) for t in sets.values()]
    assert sum(len(i) for i in ids) == len(set().union(*ids)), "sets overlap (bug)"
    for name, t in sets.items():
        assert list(t.columns) == list(SAMPLE_COLUMNS)
        assert list(strata[name].columns) == list(STRATA_COLUMNS)
        assert set(strata[name]["decision_id"]) == set(t["decision_id"])

    files: dict[Path, str] = {}
    for name, tab in sets.items():
        files[out_dir / f"{name}.csv"] = csv_text(tab)
        files[out_dir / f"{name}_strata.csv"] = csv_text(strata[name])
    alloc_p = out_dir / "validation50_allocation.csv"
    files[alloc_p] = csv_text(alloc)
    st = write_or_verify_all(files)
    statuses = {name: st[out_dir / f"{name}.csv"] for name in sets}
    man_p = out_dir / "manifest.json"
    man = {**meta, "sizes": sizes, "set_hashes": {n: sha256_file(out_dir / f"{n}.csv") for n in sets},
           "strata_hashes": {n: sha256_file(out_dir / f"{n}_strata.csv") for n in sets},
           "allocation": alloc.to_dict(orient="records")}
    if not man_p.exists() or all(s == "written" for s in statuses.values()):
        stamp = "drawn_at_utc" if all(s == "written" for s in statuses.values()) else "manifest_rewritten_at_utc"
        man[stamp] = dt.datetime.now(dt.timezone.utc).isoformat()
        man_p.write_text(json.dumps(man, indent=1, default=str))
    svf_path.parent.mkdir(parents=True, exist_ok=True)
    svf_path.write_text(sm.sample_vs_frame_md(sframe, sets, meta, alloc), encoding="utf-8")

    for name, tab in sets.items():
        print(f"{name}: {len(tab)} decisions ({statuses[name]})")
    print(f"Strata files (*_strata.csv) written next to the sample files; coders must not open them (D-029a).")
    print(f"Validation allocation ({len(alloc[alloc.n_alloc > 0])} non-empty strata):")
    print(alloc[["stratum", "N_frame", "quota_exact", "n_alloc", "N_available"]].to_string(index=False))
    print(f"Manifest: {man_p}; comparison: {svf_path}")
    outputs = list(files) + [man_p, svf_path]
    write_run_record("06_draw_samples.py", inputs=[frame_path, ts_path], outputs=outputs,
                     counts={**{n: len(t) for n, t in sets.items()}, "frame_n": len(sframe)},
                     extra={"seed": seed, "frame_hash": fhash, "allow_small": bool(args.allow_small)})


if __name__ == "__main__":
    main()
