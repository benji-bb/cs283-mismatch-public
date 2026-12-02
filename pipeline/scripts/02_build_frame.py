#!/usr/bin/env python
"""Step 02: parse the pinned Charlotin snapshot into the sampling frame (spec 3.2).

Usage:
    .venv/bin/python scripts/02_build_frame.py [--snapshot-date YYYY-MM-DD]

Filters, in order (each recorded in results/attrition.csv):
    1_us            country column contains "USA"
    2_lawyer        any listed party is a lawyer role (D-014)
    3_court_scope   drop non-judicial bodies (D-012)
    4_text_retrievable  filled in from the fetch manifest + text quality once scripts 03/04 ran
    5_states_duty   noted only; applied at analysis time from coded data

Outputs (all derived, regenerable; nothing in data/raw is touched):
    data/interim/frame.parquet            rows surviving steps 1-3 (schemas.FRAME_COLUMNS first)
    data/interim/all_rows_parsed.parquet  every snapshot row parsed, before filters (for audits)
    results/attrition.csv                 step, rule, n_in, n_removed, n_out, reason
Not written here: results/court_level_unmatched.csv (frame decisions whose court level is still
unknown, with header hints from the decision texts). Script 04 writes it after extraction, so
this step never reads decision texts and its outputs do not depend on run order.
The snapshot files are made read-only again if they lost that mode (e.g. after a git clone).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import charlotin, courts, text_extract  # noqa: E402
from mismatch.config import ensure_read_only, load_config, resolve, write_run_record  # noqa: E402
from mismatch.schemas import FRAME_COLUMNS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-date", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    date = args.snapshot_date or cfg["charlotin"]["snapshot_date"]
    csv_path = resolve(cfg["charlotin"]["raw_dir"]) / date / "download.csv"
    if not csv_path.exists():
        sys.exit(f"ERROR: no snapshot at {csv_path}. Run scripts/01_snapshot_charlotin.py first.")

    ensure_read_only([csv_path, csv_path.parent / "meta.json"], "Charlotin snapshot")
    raw = charlotin.read_snapshot(csv_path)
    try:
        allrows = charlotin.build_rows(raw, cfg)
    except (charlotin.SchemaError, charlotin.UnmappedItemType, courts.OverrideError) as exc:
        sys.exit(f"ERROR: {exc}")
    frame, _ = charlotin.apply_filters(allrows, cfg)
    missing = [c for c in FRAME_COLUMNS if c not in frame.columns]
    if missing:
        sys.exit(f"ERROR (bug): frame lacks contract columns {missing}")
    frame = frame[list(FRAME_COLUMNS) + [c for c in frame.columns if c not in FRAME_COLUMNS]]

    fcfg = cfg["frame"]
    frame_path = resolve(fcfg["path"])
    all_path = frame_path.parent / "all_rows_parsed.parquet"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    allrows.to_parquet(all_path, index=False)
    frame.to_parquet(frame_path, index=False)

    avail = text_extract.refresh_text_status(cfg, frame)
    att = charlotin.write_attrition(cfg, avail)
    unm = frame[frame["court_category"] == "unknown"]

    n_bad_dates = int((~allrows["date_valid"]).sum())
    n_override = int(frame["court_rule"].str.startswith("override:").sum())
    print(f"Parsed {len(allrows)} rows (invalid dates: {n_bad_dates}).")
    print("Attrition:")
    for _, a in att.iterrows():
        n_out = "" if pd.isna(a["n_out"]) else int(a["n_out"])
        n_in = "" if pd.isna(a["n_in"]) else int(a["n_in"])
        print(f"  {a['step']}: {n_in} -> {n_out}  {a['reason'][:110]}")
    print(f"Frame rows: {len(frame)}; party_mixed: {int(frame['party_mixed'].sum())}; court overrides applied: "
          f"{n_override}; unknown court category: {len(unm)} decisions / {unm['court_raw'].nunique()} strings "
          f"(review list with text hints: written by scripts/04_extract_text.py)")
    write_run_record(
        "02_build_frame.py",
        inputs=[csv_path, cfg["_path"]],
        outputs=[frame_path, all_path, resolve(fcfg["attrition_path"])],
        counts={"rows_all": len(allrows), "frame_rows": len(frame), "invalid_dates": n_bad_dates,
                "party_mixed": int(frame["party_mixed"].sum()), "court_unknown_rows": len(unm),
                "court_overrides": n_override},
        extra={"snapshot_date": date},
    )


if __name__ == "__main__":
    main()
