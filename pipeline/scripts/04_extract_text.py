#!/usr/bin/env python
"""Step 04: extract text from fetched decisions and measure its quality (spec 3.4).

Usage:
    .venv/bin/python scripts/04_extract_text.py                  # every fetched frame decision
    .venv/bin/python scripts/04_extract_text.py --ids-from data/samples/validation50.csv
    .venv/bin/python scripts/04_extract_text.py --force          # re-extract even if up to date

For each decision with a raw file in data/raw/decisions/ (manifest status "ok"):
    data/interim/text/<id>.txt         raw extracted text (passage offsets index into this)
    data/interim/text/<id>.norm.txt    normalised text for matching (NFKC, straight quotes,
                                       de-hyphenation, whitespace collapsed)
    data/interim/text/<id>.pages.json  page start offsets, OCR pages
    data/interim/text_quality.csv      one row per decision; quality_flag ok | low | failed
Pages without a usable text layer are OCRed with Tesseract when it is installed; if it is
not, those decisions are flagged (never silently used) and the reason is recorded.
Afterwards it refreshes data/interim/text_status.csv and the "4_text_retrievable" and
"4b_english_text" rows of results/attrition.csv. Up-to-date decisions are skipped, so
re-running is cheap.

Reproducibility: the settings hash stored per decision covers the extraction settings, the
word list's SHA-256 and the Tesseract version, so changing any of them re-extracts. If the
word list (extract.wordlist_path) is missing the script stops, unless
extract.allow_heuristic_wordlist is true or --allow-heuristic-wordlist is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mismatch import charlotin, courts, fetch, text_extract as tx  # noqa: E402
from mismatch.config import ensure_read_only, load_config, load_ids, rel, resolve, sha256_file, write_run_record  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-from", help="CSV with a decision_id column; extract only these")
    ap.add_argument("--force", action="store_true", help="re-extract even when outputs are up to date")
    ap.add_argument("--allow-heuristic-wordlist", action="store_true",
                    help="if the word list is missing, use the vowel heuristic for nondict_token_share "
                         "(less reproducible; recorded in the run log)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ecfg, fcfg = cfg.get("extract") or {}, cfg.get("fetch") or {}
    frame_path = resolve(cfg["frame"]["path"])
    if not frame_path.exists():
        sys.exit(f"ERROR: {frame_path} not found. Run scripts/02_build_frame.py first.")
    frame = pd.read_parquet(frame_path)
    man_path = resolve(fcfg.get("manifest", "data/raw/decisions/manifest.csv"))
    if not man_path.exists():
        sys.exit(f"ERROR: {man_path} not found. Run scripts/03_fetch_texts.py first.")
    man = fetch.current_manifest(fetch.read_manifest(man_path))
    ok = man[(man["status"] == "ok") & man["decision_id"].isin(frame["decision_id"])]
    if args.ids_from:
        ids = set(load_ids(args.ids_from))
        ok = ok[ok["decision_id"].isin(ids)]
    dec_dir = resolve(fcfg.get("decisions_dir", "data/raw/decisions"))
    ensure_read_only([dec_dir / (f or f"{d}.pdf") for d, f in zip(ok["decision_id"], ok["file"])], "raw decision")
    text_dir = resolve(ecfg.get("text_dir", "data/interim/text"))
    q_path = resolve(ecfg.get("quality_path", "data/interim/text_quality.csv"))
    # One dict per decision; the CSV is (re)built from these with explicit dtypes.
    records: dict[str, dict] = {str(r["decision_id"]): r for r in tx.read_quality(q_path).to_dict("records")}
    save_every = 10

    ocr, ocr_detail = tx.make_ocr(ecfg)
    print(f"OCR: {'available, ' + ocr_detail if ocr else 'NOT available (' + ocr_detail + '); image-only pages will be flagged'}")
    # Resolve the word-list path once; the same file is loaded and hashed.
    wl_path = resolve(ecfg["wordlist_path"]) if ecfg.get("wordlist_path") else None
    words = tx.load_wordlist(wl_path)
    wordlist_sha = sha256_file(wl_path) if words is not None and wl_path is not None else None
    if words is None:
        if not (args.allow_heuristic_wordlist or ecfg.get("allow_heuristic_wordlist")):
            sys.exit(f"ERROR: word list {ecfg.get('wordlist_path')!r} not found. nondict_token_share needs it for "
                     f"reproducible quality flags. Install a word list (e.g. the 'words' package) and set "
                     f"extract.wordlist_path, or accept the less reproducible vowel heuristic with "
                     f"--allow-heuristic-wordlist (or extract.allow_heuristic_wordlist: true).")
        print(f"WARNING: word list {ecfg.get('wordlist_path')!r} not found; nondict_token_share uses the "
              f"vowel heuristic (allowed by flag/config; recorded in the run log).")
    tess_ver = tx.tesseract_version(ecfg.get("tesseract_cmd")) if ocr is not None else None

    settings_sha = tx.settings_hash(ecfg, ocr is not None, wordlist_sha, tess_ver)
    done = skipped = 0
    try:
        for _, m in ok.iterrows():
            did = str(m["decision_id"])
            raw_p = dec_dir / (m["file"] or f"{did}.pdf")
            if not raw_p.exists():
                print(f"  {did}: raw file {raw_p.name} missing although manifest says ok; re-run script 03.")
                continue
            src_sha = sha256_file(raw_p)
            txt_p = text_dir / f"{did}.txt"
            old = records.get(did)
            if (not args.force and old is not None and txt_p.exists()
                    and str(old.get("source_sha256", "")) == src_sha
                    and str(old.get("text_sha256", "")) == sha256_file(txt_p)
                    and str(old.get("extract_settings_sha256", "")) == settings_sha):
                skipped += 1
                continue
            ex = tx.extract_file(raw_p, ecfg, ocr, ocr_detail)
            q = tx.assess_quality(ex, ecfg, words)
            raw_out, _, _ = tx.write_text_outputs(text_dir, did, ex)
            # The row is recorded only after its text files are written, so a crash never
            # leaves a quality row pointing at missing or stale text.
            records[did] = {**q, "decision_id": did, "source_file": raw_p.name, "source_sha256": src_sha,
                            "text_sha256": sha256_file(raw_out), "extract_settings_sha256": settings_sha}
            done += 1
            print(f"  {did}: {q['quality_flag']:<6} pages={q['pages']} cpp={q['chars_per_page']} "
                  f"nondict={q['nondict_token_share']} ocr={q['ocr_used']} {q['quality_reason']}", flush=True)
            if done % save_every == 0:
                tx.write_quality(q_path, records.values())   # checkpoint: a later crash keeps this work
    finally:
        out = tx.write_quality(q_path, records.values())

    avail = tx.refresh_text_status(cfg, frame)
    unm_path = resolve(cfg["frame"].get("court_unmatched_path", "results/court_level_unmatched.csv"))
    unm_path.parent.mkdir(parents=True, exist_ok=True)
    unm = courts.unmatched_table(frame, text_dir)
    unm.to_csv(unm_path, index=False)
    print(f"Court level still unknown: {len(unm)} decisions ({int(unm['hint_rule'].ne('').sum())} with a "
          f"header hint) -> {rel(unm_path)}")
    att = charlotin.write_attrition(cfg, avail)
    flags = out["quality_flag"].value_counts().to_dict()
    n_cpp_only = tx.chars_per_page_only_count(out)
    n_non_en = int(out["quality_rules"].fillna("").astype(str).str.split(";")
                   .map(lambda r: tx.RULE_NON_ENGLISH in r).sum())
    print(f"Extracted {done}, up to date {skipped}. Quality flags (all extracted so far): {flags}")
    print(f"  flagged low by the chars/page rule alone (D-029d, for review): {n_cpp_only}; "
          f"likely non-English (D-029c): {n_non_en}")
    for step in ("4_text_retrievable", "4b_english_text"):
        r = att[att["step"] == step].iloc[0]
        print(f"Attrition {step}: {r['n_in']} -> {r['n_out']}  ({str(r['reason'])[:160]})")
    write_run_record("04_extract_text.py", inputs=[man_path, frame_path],
                     outputs=[q_path, resolve(ecfg.get("text_status_path", "data/interim/text_status.csv")),
                              resolve(cfg["frame"]["attrition_path"]), unm_path],
                     counts={"extracted": done, "skipped_up_to_date": skipped,
                             **{f"flag_{k}": int(v) for k, v in flags.items()},
                             "low_chars_per_page_only": n_cpp_only, "likely_non_english": n_non_en},
                     extra={"ocr": ocr_detail, "tesseract_version": tess_ver,
                            "nondict_method": "wordlist" if words is not None else "heuristic",
                            "wordlist_path": rel(wl_path) if wl_path else None, "wordlist_sha256": wordlist_sha,
                            "extract_settings_sha256": settings_sha})


if __name__ == "__main__":
    main()
