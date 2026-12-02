#!/usr/bin/env python
"""Step 03: fetch decision texts for the frame (spec 3.3; D-015).

Usage:
    .venv/bin/python scripts/03_fetch_texts.py --dry-run                 # show the plan, no network
    .venv/bin/python scripts/03_fetch_texts.py --ids-from data/samples/validation50.csv
    .venv/bin/python scripts/03_fetch_texts.py --max-requests 50         # stop after 50 network requests
    .venv/bin/python scripts/03_fetch_texts.py --yes                     # whole frame (confirm large batch)
    .venv/bin/python scripts/03_fetch_texts.py --refresh-failed          # retry http_error / not_pdf rows

What it does, per frame decision:
  * raw file already in data/raw/decisions/  -> recorded in the manifest, nothing fetched
  * Charlotin-hosted or external PDF          -> fetched through mismatch.http (throttled, cached,
                                                robots.txt checked) and saved read-only
  * web page / no link                         -> status "not_retrievable" with a reason
Re-running is safe: files on disk are never fetched again and never overwritten, and the
HTTP cache means a URL is never requested twice (auth failures such as 401/403 are never
cached, and --refresh-failed bypasses the cache for decisions whose current manifest status
is http_error or not_pdf). Network work stops cleanly (progress kept) when the --max-requests
budget is used up (all hosts together, enforced inside mismatch.http), or when a host's rate
limit or maintenance window is hit (only that host stops).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import fetch  # noqa: E402
from mismatch.config import load_config, resolve, write_run_record  # noqa: E402
from mismatch.config import load_ids as config_load_ids  # noqa: E402
from mismatch.http import BudgetExceeded, HttpClient, QuotaExceeded, ThrottleStateError  # noqa: E402


def load_ids(path: str) -> list[str]:
    """Decision ids from ``--ids-from`` (shared with scripts 04 and 05; clear errors)."""
    return config_load_ids(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-from", help="CSV with a decision_id column; fetch only these decisions")
    ap.add_argument("--max-requests", type=int, default=None,
                    help="stop after this many live network requests (all hosts together, incl. robots.txt "
                         "and retries)")
    ap.add_argument("--refresh-failed", action="store_true",
                    help="fetch again (bypassing the HTTP cache) decisions whose current manifest status is "
                         "http_error or not_pdf")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no network, no files written")
    ap.add_argument("--yes", action="store_true",
                    help="confirm a large batch (more than fetch.confirm_above network fetches without --max-requests)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    if args.max_requests is not None and args.max_requests < 0:
        sys.exit("ERROR: --max-requests must be 0 or more.")

    cfg = load_config(args.config)
    fcfg = cfg.get("fetch") or {}
    frame_path = resolve(cfg["frame"]["path"])
    if not frame_path.exists():
        sys.exit(f"ERROR: {frame_path} not found. Run scripts/02_build_frame.py first.")
    frame = pd.read_parquet(frame_path)
    if args.ids_from:
        ids = load_ids(args.ids_from)
        unknown = sorted(set(ids) - set(frame["decision_id"]))
        if unknown:
            print(f"WARNING: {len(unknown)} listed ids are not in the frame and are ignored: {unknown[:10]}")
        frame = frame[frame["decision_id"].isin(ids)]
    dec_dir = resolve(fcfg.get("decisions_dir", "data/raw/decisions"))
    man_path = resolve(fcfg.get("manifest", "data/raw/decisions/manifest.csv"))
    full_manifest = fetch.read_manifest(man_path)
    cur = fetch.current_manifest(full_manifest).set_index("decision_id")

    tasks = fetch.plan_tasks(frame, dec_dir)
    refresh_ids: set[str] = set()
    if args.refresh_failed and not cur.empty:
        refresh_ids = set(cur.index[cur["status"].isin(fetch.REFRESHABLE_STATUSES)])
        refresh_ids &= {t.decision_id for t in tasks if t.action == "fetch"}
        print(f"--refresh-failed: {len(refresh_ids)} decisions with status http_error/not_pdf will be fetched "
              f"again, bypassing the HTTP cache.")
    client = HttpClient(cfg, max_requests=args.max_requests)
    by_action = pd.Series([t.action for t in tasks]).value_counts().to_dict() if tasks else {}
    need_net = sum(1 for t in tasks if t.action == "fetch"
                   and (t.decision_id in refresh_ids or client.cached(t.url) is None))
    print(f"Plan for {len(tasks)} decisions: {by_action}")
    print(f"PDF fetches needing the network (not in HTTP cache): {need_net}")

    if args.dry_run:
        for t in tasks[:40]:
            print(f"  {t.decision_id:>6} {t.action:<16} {t.source_kind:<15} {t.url[:90]} {t.reason}")
        if len(tasks) > 40:
            print(f"  ... {len(tasks) - 40} more")
        write_run_record("03_fetch_texts.py", inputs=[frame_path], outputs=[],
                         counts={"tasks": len(tasks), **{f"plan_{k}": v for k, v in by_action.items()},
                                 "network_needed": need_net}, extra={"dry_run": True})
        return

    confirm_above = int(fcfg.get("confirm_above", 25))
    if need_net > confirm_above and args.max_requests is None and not args.yes:
        sys.exit(f"This run would make about {need_net} network fetches (at >= 5 s each for Charlotin). "
                 f"Re-run with --yes to confirm, or limit it with --max-requests N or --ids-from <csv>.")

    def throttle_stop(exc: ThrottleStateError) -> None:
        sys.exit(f"ERROR: {exc}\nScript 03 stopped before making further requests; no manifest rows were "
                 f"written for the remaining decisions. Fix the throttle file and re-run the same command.")

    try:
        client.throttle.verify_all()      # a corrupt state file stops the run before anything is written
    except ThrottleStateError as exc:
        throttle_stop(exc)

    def unchanged(row: dict) -> bool:
        """True if the manifest already holds an identical current row (keeps re-runs idempotent)."""
        if row["decision_id"] not in cur.index:
            return False
        old = cur.loc[row["decision_id"]]
        return all(str(old.get(k, "")) == str(row.get(k, "") or "") for k in ("status", "url", "sha256", "error", "file"))

    stopped: dict[str, str] = {}          # host (or "*" for all) -> reason network work stopped

    counts = {"recorded_existing": 0, "fetched_ok": 0, "fetch_failed": 0, "not_retrievable": 0,
              "unchanged": 0}
    skipped_network = 0
    for t in tasks:
        host = fetch.host_of(t.url)
        if t.action == "fetch" and ("*" in stopped or host in stopped):
            skipped_network += 1          # keep recording offline rows; skip further network work
            continue
        refresh = t.decision_id in refresh_ids
        try:
            if t.action == "have_file":
                row = fetch.record_existing(t, fetch.existing_raw_file(dec_dir, t.decision_id), client)
                key = "recorded_existing"
            elif t.action == "fetch":
                row = fetch.fetch_pdf(client, t, dec_dir, refresh=refresh)
                key = "fetched_ok" if row["status"] == "ok" else "fetch_failed"
                print(f"  {t.decision_id}: {row['status']} {row['error']}")
            else:
                row = {"decision_id": t.decision_id, "source": fetch.source_label(t.source_kind), "url": t.url,
                       "status": "not_retrievable", "retrieved_at": fetch.now_iso(), "error": t.reason}
                key = "not_retrievable"
        except ThrottleStateError as exc:
            throttle_stop(exc)
        except BudgetExceeded as exc:
            stopped.setdefault("*", str(exc))
            skipped_network += 1
            continue
        except QuotaExceeded as exc:
            stopped.setdefault(host, str(exc))
            skipped_network += 1
            continue
        if unchanged(row):
            counts["unchanged"] += 1
            continue
        fetch.append_manifest(man_path, [row])
        counts[key] += 1

    stop_reason = "; ".join(f"{'all hosts' if h == '*' else h}: {r}" for h, r in stopped.items())
    if stopped:
        print(f"Stopped network work early: {stop_reason}. {skipped_network} fetches left for a later run; "
              f"progress is saved, so just re-run the same command later.")
    print(f"Done. {counts}; live network requests this run: {dict(client.network_requests)}")
    write_run_record("03_fetch_texts.py", inputs=[frame_path], outputs=[man_path] if man_path.exists() else [],
                     counts={**counts, "network_requests": client.total_requests,
                             "network_tasks_left": skipped_network},
                     extra={"dry_run": False, "stop_reason": stop_reason, "ids_from": args.ids_from,
                            "max_requests": args.max_requests, "refresh_failed": bool(args.refresh_failed),
                            "refreshed": len(refresh_ids)})


if __name__ == "__main__":
    main()
