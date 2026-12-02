#!/usr/bin/env python
"""Step 05: find keyword passages around verification language (spec 3.5).

Usage:
    .venv/bin/python scripts/05_extract_passages.py                  # every extracted decision
    .venv/bin/python scripts/05_extract_passages.py --ids-from data/samples/pilot20.csv

Reads data/interim/text/<id>.txt (raw text) and writes data/interim/passages/<id>.json
(schemas.PassageFile: character offsets into the raw text, so the coding app can highlight
them). Keywords and window size come from config "passages". A passage file is rebuilt only
when its text or the keyword settings changed, so re-running is cheap.
Decisions whose text is flagged low/failed get passages too (they are marked in the summary),
but they are not in the sampling frame unless their flag is listed in sampling.readable_flags.

The output folder is app.passages_dir (under app.data_root), the same folder the coding app
reads. Passage files for decisions no longer in the frame (data/interim/frame.parquet) are
moved to <passages_dir>/_orphaned/<UTC timestamp>/ and listed in the output and run record.
Safety: it refuses to move anything if the frame is empty, if more than 20% of the passage
files would be moved, or if an orphan decision appears in any sample file (data/samples/*.csv),
unless --force-prune is given. The run record also stores an aggregate SHA-256 over all
passage files (name + content hash).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import passages as ps, text_extract as tx  # noqa: E402
from mismatch.config import load_config, load_ids, rel, resolve, sha256_file, write_run_record  # noqa: E402


def passages_dir(cfg: dict) -> Path:
    """app.passages_dir under app.data_root (both project-relative unless absolute)."""
    app = cfg.get("app") or {}
    return resolve(Path(str(app.get("data_root") or ".")) / str(app.get("passages_dir") or "data/interim/passages"))


def aggregate_hash(out_dir: Path) -> tuple[str, int]:
    """SHA-256 over sorted '<file name> <sha256>' lines of every passage file; (hash, n_files)."""
    files = sorted(out_dir.glob("*.json"))
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name} {sha256_file(f)}\n".encode())
    return h.hexdigest(), len(files)


MAX_PRUNE_SHARE = 0.20


def sample_ids(samples_dir: Path) -> dict[str, list[str]]:
    """decision_id -> sample files (names) in ``samples_dir`` that list it."""
    import pandas as pd

    out: dict[str, list[str]] = {}
    for f in sorted(samples_dir.glob("*.csv")) if samples_dir.exists() else []:
        try:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
        except Exception:
            continue
        if "decision_id" in df.columns:
            for d in df["decision_id"]:
                out.setdefault(d.strip(), []).append(f.name)
    return out


def find_orphans(out_dir: Path, frame_ids: set[str]) -> list[Path]:
    return [f for f in sorted(out_dir.glob("*.json")) if f.stem not in frame_ids]


def check_prune(orphans: list[Path], n_files: int, frame_ids: set[str], in_samples: dict[str, list[str]],
                force: bool) -> list[str]:
    """Problems that block moving the orphans (empty list = safe, or --force-prune given)."""
    if not orphans:
        return []
    probs = []
    if not frame_ids:
        probs.append("the frame is empty, so every passage file would count as an orphan")
    if n_files and len(orphans) / n_files > MAX_PRUNE_SHARE:
        probs.append(f"{len(orphans)} of {n_files} passage files ({len(orphans) / n_files:.0%}) would be moved, "
                     f"more than {MAX_PRUNE_SHARE:.0%}")
    hit = {f.stem: in_samples[f.stem] for f in orphans if f.stem in in_samples}
    if hit:
        probs.append(f"orphan decisions are listed in sample files (coders may be using them): {hit}")
    return [] if force else probs


def move_orphans(out_dir: Path, orphans: list[Path], stamp: str) -> list[str]:
    """Move orphan passage files to out_dir/_orphaned/<stamp>/; returns the moved names."""
    if not orphans:
        return []
    dest = out_dir / "_orphaned" / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for f in orphans:
        f.replace(dest / f.name)
    return [f.name for f in orphans]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-from", help="CSV with a decision_id column")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-prune", action="store_true",
                    help="move orphan passage files even if the frame is empty, more than 20%% would move, "
                         "or an orphan is in a sample file")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    pcfg = cfg["passages"]
    ecfg = cfg.get("extract") or {}
    q_path = resolve(ecfg.get("quality_path", "data/interim/text_quality.csv"))
    if not q_path.exists():
        sys.exit(f"ERROR: {q_path} not found. Run scripts/04_extract_text.py first.")
    frame_path = resolve(cfg["frame"]["path"])
    if not frame_path.exists():
        sys.exit(f"ERROR: {frame_path} not found. Run scripts/02_build_frame.py first.")
    frame_ids = set(pd.read_parquet(frame_path, columns=["decision_id"])["decision_id"].astype(str))
    quality = tx.read_quality(q_path)
    quality = quality[quality["decision_id"].isin(frame_ids)]
    if args.ids_from:
        ids = set(load_ids(args.ids_from))
        quality = quality[quality["decision_id"].isin(ids)]
    text_dir = resolve(ecfg.get("text_dir", "data/interim/text"))
    out_dir = passages_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    orphans = find_orphans(out_dir, frame_ids)
    samples_dir = resolve((cfg.get("sampling") or {}).get("out_dir", "data/samples"))
    in_samples = sample_ids(samples_dir)
    for f in orphans:
        if f.stem in in_samples:
            print(f"WARNING: passage file {f.name} is for a decision no longer in the frame but listed in "
                  f"{in_samples[f.stem]} in {samples_dir}.")
    probs = check_prune(orphans, len(list(out_dir.glob("*.json"))), frame_ids, in_samples, args.force_prune)
    if probs:
        sys.exit("ERROR: not moving orphan passage files: " + "; ".join(probs)
                 + ". Check the frame and samples; re-run with --force-prune if this is intended.")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pruned = move_orphans(out_dir, orphans, stamp)
    if pruned:
        print(f"Moved {len(pruned)} passage file(s) for decisions no longer in the frame to "
              f"{out_dir / '_orphaned' / stamp}: {pruned}")
    cfg_hash = ps.keywords_config_hash(pcfg)

    built = skipped = 0
    n_passages, chars_passages, chars_full = [], 0, 0
    for _, q in quality.iterrows():
        did = q["decision_id"]
        tp = text_dir / f"{did}.txt"
        if not tp.exists():
            print(f"  {did}: no text file; run script 04.")
            continue
        text_sha = sha256_file(tp)
        op = out_dir / f"{did}.json"
        if op.exists() and not args.force:
            old = json.loads(op.read_text())
            if old.get("text_sha256") == text_sha and old.get("keywords_config_hash") == cfg_hash:
                skipped += 1
                n_passages.append(len(old["passages"]))
                continue
        raw = tp.read_bytes().decode("utf-8")
        pf = ps.build_passage_file(did, raw, text_sha, pcfg)
        probs = ps.validate_passage_file(pf, raw)
        if probs:
            sys.exit(f"ERROR (bug): passage file for {did} invalid: {probs[:3]}")
        op.write_text(json.dumps(pf, ensure_ascii=False, indent=1))
        built += 1
        n_passages.append(len(pf["passages"]))
        chars_passages += sum(p["end"] - p["start"] for p in pf["passages"])
        chars_full += len(raw)
        flag = "" if q["quality_flag"] == "ok" else f" [text quality: {q['quality_flag']}]"
        print(f"  {did}: {len(pf['passages'])} passages, {sum(p['end'] - p['start'] for p in pf['passages'])} "
              f"of {len(raw)} chars{flag}")
    share = f"{chars_passages / chars_full:.0%}" if chars_full else "n/a"
    print(f"Built {built}, up to date {skipped}. Passages per decision: "
          f"{pd.Series(n_passages).describe()[['min', '50%', 'max']].to_dict() if n_passages else {}}; "
          f"passage share of text (built this run): {share}")
    agg, n_files = aggregate_hash(out_dir)
    print(f"Passage folder {out_dir}: {n_files} files; aggregate sha256 {agg[:16]}...")
    write_run_record("05_extract_passages.py", inputs=[q_path, frame_path], outputs=[],
                     counts={"built": built, "skipped_up_to_date": skipped, "pruned": len(pruned),
                             "passage_files": n_files},
                     extra={"keywords_config_hash": cfg_hash, "window_chars": pcfg.get("window_chars"),
                            "passages_dir": rel(out_dir), "passages_aggregate_sha256": agg,
                            "pruned_files": pruned,
                            "orphaned_dir": rel(out_dir / "_orphaned" / stamp) if pruned else None,
                            "force_prune": bool(args.force_prune)})


if __name__ == "__main__":
    main()
