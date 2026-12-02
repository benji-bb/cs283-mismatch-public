#!/usr/bin/env python
"""Step 01: take the Charlotin CSV snapshot once, write meta.json, print a schema summary.

Usage:
    .venv/bin/python scripts/01_snapshot_charlotin.py                 # snapshot date from config
    .venv/bin/python scripts/01_snapshot_charlotin.py --summary-only  # re-print summary of existing snapshot

Never overwrites an existing snapshot directory. Network goes through mismatch.http.
meta.json stores the response headers minus sensitive ones (cookies, auth; http.safe_headers).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mismatch import charlotin  # noqa: E402
from mismatch.config import load_config, resolve, sha256_bytes, write_run_record  # noqa: E402
from mismatch.http import HttpClient, safe_headers  # noqa: E402


def snapshot_dir(cfg: dict, date: str) -> Path:
    return resolve(cfg["charlotin"].get("raw_dir", "data/raw/charlotin")) / date


def take_snapshot(cfg: dict, date: str, client: HttpClient | None = None) -> Path:
    """Download the CSV into a new dated directory. Exits if the directory already has a snapshot."""
    d = snapshot_dir(cfg, date)
    csv_path = d / "download.csv"
    if csv_path.exists() or (d / "meta.json").exists():
        sys.exit(f"Snapshot already exists at {d}; refusing to overwrite. Use --summary-only to inspect it.")
    client = client or HttpClient(cfg)
    url = cfg["charlotin"]["csv_url"]
    # Fresh fetch (not from an older cache entry) so the snapshot reflects today.
    resp = client.get(url, refresh=True)
    if not resp.ok:
        sys.exit(f"CSV download failed: HTTP {resp.status_code} for {url}. Check the link on {cfg['charlotin']['page_url']}.")
    ctype = resp.headers.get("Content-Type", "")
    if "html" in ctype.lower():
        sys.exit(f"CSV URL returned HTML (Content-Type {ctype}); the link has probably moved. Not saving.")
    d.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(resp.content)
    df = charlotin.read_snapshot(csv_path)
    meta = {
        "source_url": url,
        "final_url": resp.final_url,
        "retrieved_at_utc": dt.datetime.fromtimestamp(resp.fetched_at, dt.timezone.utc).isoformat(),
        "snapshot_date": date,
        "http_status": resp.status_code,
        "http_headers": safe_headers(resp.headers),   # Set-Cookie, auth etc. removed
        "bytes": len(resp.content),
        "sha256": sha256_bytes(resp.content),
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "licence": cfg["charlotin"].get("licence"),
        "attribution": cfg["charlotin"].get("attribution"),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    # Make the raw files read-only as an extra guard against accidental edits.
    for p in (csv_path, d / "meta.json"):
        p.chmod(0o444)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-date", default=None, help="YYYY-MM-DD (default: config charlotin.snapshot_date)")
    ap.add_argument("--summary-only", action="store_true", help="Do not download; summarise existing snapshot")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    date = args.snapshot_date or cfg["charlotin"]["snapshot_date"]
    d = snapshot_dir(cfg, date)
    if not args.summary_only:
        d = take_snapshot(cfg, date)
        print(f"Snapshot written to {d}")
    csv_path = d / "download.csv"
    if not csv_path.exists():
        sys.exit(f"No snapshot at {csv_path}. Run without --summary-only first.")
    df = charlotin.read_snapshot(csv_path)
    summary = charlotin.schema_summary(df, cfg)
    print(charlotin.format_summary(summary))
    out = resolve("results/probe/schema_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    write_run_record(
        "01_snapshot_charlotin.py",
        inputs=[],
        outputs=[csv_path, d / "meta.json", out],
        counts={"rows": int(len(df)), "columns": int(df.shape[1])},
        extra={"snapshot_date": date, "summary_only": args.summary_only},
    )


if __name__ == "__main__":
    main()
