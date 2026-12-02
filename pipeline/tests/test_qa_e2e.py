"""QA (tester A): end-to-end mock run of the whole pipeline in tmp_path (spec 10).

fake Charlotin snapshot -> frame + attrition -> fake decision files (txt, a text-layer PDF,
an image-only PDF read by a stub OCR, an image-only PDF with no OCR) -> text + quality ->
passages -> samples -> two SYNTHETIC coders' exported JSONL submissions with deliberate
disagreements -> scripts/08 agreement -> filled-in resolutions -> scripts/09 reconcile +
override log -> MockClient LLM labels on validation30 with one invented quotation ->
scripts/11 evidence check catches it -> scripts/12 LLM vs gold -> full mock run ->
scripts/13 flagged review -> A-only reconcile of the flagged set -> scripts/14 analysis.

Every number asserted is recomputed independently in this file from the synthetic design.
All data, texts and labels are invented by this test (they are NOT human labels) and live
only under tmp_path; a guard asserts the real data/, coding/, results/ and llm_runs/
directories are byte-for-byte unchanged afterwards.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mismatch import agreement as A
from mismatch import charlotin, passages as PS, reconcile as R, sampling as sm, schemas as S
from mismatch import text_extract as TX
from mismatch.config import load_config
from mismatch.llm_client import MockClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "llm"))
import synth  # noqa: E402
import llm_project as P  # noqa: E402

CORE = S.CORE_CATEGORIES
SEED = 20261118
SIZES = {"practice": 2, "pilot20": 4, "validation50": 8}
INVENTED = "The court expressly held that counsel invented forty separate appellate decisions from whole cloth."

# ---------------------------------------------------------------------------- synthetic design

FED, STATE = "S.D. New York", "SC New York"   # classified federal_trial / state_trial by courts.py
FILLER = ("The parties submitted their briefs on the pending motion and the court heard argument from both "
          "sides before taking the matter under advisement. The record reflects that the filing was signed "
          "by counsel of record and served on all parties in the ordinary course. ")


def s_fab(i):
    return f"The Court finds that the authority cited as Lennox v. Harrow number {i} does not exist in any reporter."


def s_mis(i):
    return f"Counsel cited Garnet v. Board number {i} for a holding that the opinion does not contain."


S_FQ = "The quoted language attributed to the appellate court does not appear anywhere in that opinion."
S_EXIST = "Rule 11 required counsel to verify that every cited authority actually exists."
S_SUPPORT = ("Rule 11 required counsel to read each cited case and confirm that it supports the proposition "
             "for which it is cited.")
S_SANC = "Counsel is ordered to pay a monetary sanction of two thousand dollars to the Clerk of Court."


def did_of(i: int) -> str:
    return str(70001 + i)


def truth(i: int) -> dict:
    """Synthetic 'true' content of decision i (readable decisions are i = 0..23)."""
    misrep_stratum = i % 4 in (1, 3)
    cats = ["fabricated"] + (["misrepresented"] if misrep_stratum else [])
    if i in (9, 15):
        cats.append("false_quote")
    level = ("existence", "support", "none_stated")[i % 3]
    return {"cats": cats, "checks": [level], "court": FED if i % 4 in (0, 1) else STATE,
            "date": f"2025-{1 + (i % 12):02d}-{10 + (i % 15):02d}"}


def text_of(i: int) -> str:
    t = truth(i)
    parts = [f"MEMORANDUM ORDER IN CASE {did_of(i)}.", FILLER, s_fab(i)]
    if "misrepresented" in t["cats"]:
        parts.append(s_mis(i))
    if "false_quote" in t["cats"]:
        parts.append(S_FQ)
    if t["checks"] == ["existence"]:
        parts.append(S_EXIST)
    elif t["checks"] == ["support"]:
        parts.append(S_SUPPORT)
    parts += [FILLER, S_SANC, "It is so ordered."]
    return " ".join(parts)


def items_of(cats) -> str:
    m = {"fabricated": "Fabricated: Case Law | invented case", "misrepresented": "Misrepresented: Case Law | wrong holding",
         "false_quote": "False Quotes: Case Law | quote not in source"}
    return " || ".join(m[c] for c in cats)


SNAP_COLS = ["case_id", "Case Name", "Court", "State(s)", "Date", "Party(ies)", "AI Tool", "Hallucination Items",
             "Outcome", "Monetary Penalty", "Professional Sanction", "Alleged", "Vendor Disputed",
             "Vendor Disputed Explanation", "Pointer", "Source", "Details", "Legal Field Primary",
             "Legal Field Secondary"]


def snapshot_rows() -> list[dict]:
    rows = []

    def row(i, court, country, date, party, items, source):
        rows.append({"case_id": did_of(i), "Case Name": f"Synthetic v. Case {i}", "Court": court, "State(s)": country,
                     "Date": date, "Party(ies)": party, "AI Tool": "ChatGPT", "Hallucination Items": items,
                     "Outcome": "Monetary sanction", "Monetary Penalty": "2000", "Professional Sanction": "No",
                     "Alleged": "No", "Vendor Disputed": "No", "Vendor Disputed Explanation": "", "Pointer": "QA",
                     "Source": source, "Details": "", "Legal Field Primary": "civil", "Legal Field Secondary": ""})
    for i in range(24):
        t = truth(i)
        row(i, t["court"], "USA", t["date"], "Lawyer; Pro Se Litigant" if i == 5 else "Lawyer", items_of(t["cats"]),
            f"/documents/{did_of(i)}/order.pdf")
    row(24, FED, "USA", "2025-06-01", "Lawyer", items_of(["fabricated"]), f"/documents/{did_of(24)}/scan.pdf")  # no OCR
    row(25, STATE, "USA", "2025-13-45", "Lawyer", items_of(["fabricated"]), "")                                  # bad date, no source
    row(26, "Ontario SCJ", "Canada", "2025-02-02", "Lawyer", items_of(["fabricated"]), "")
    row(27, "High Court", "United Kingdom", "2025-02-03", "Lawyer", items_of(["fabricated"]), "")
    row(28, FED, "USA", "2025-02-04", "Pro Se Litigant", items_of(["fabricated"]), "")
    row(29, STATE, "USA", "2025-02-05", "Pro Se Litigant", items_of(["misrepresented"]), "")
    row(30, "NLRB", "USA", "2025-02-06", "Lawyer", items_of(["fabricated"]), "")
    return rows


def make_pdf(path: Path, text: str, image_only: bool) -> None:
    import pymupdf
    if not image_only:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=9)
        doc.save(str(path))
        doc.close()
        return
    src = pymupdf.open()
    p = src.new_page(width=400, height=200)
    p.insert_text((20, 100), "SCANNED ORDER", fontsize=14)
    pix = p.get_pixmap(dpi=72)
    src.close()
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.insert_image(page.rect, stream=pix.tobytes("png"))
    doc.save(str(path))
    doc.close()


def hand_kappa(y1, y2) -> float:
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum(c1[k] * c2.get(k, 0) for k in c1) / (n * n)
    return float("nan") if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def rule(cv: bool, j1: str, j2: str) -> bool:
    """The overrule rule, written out independently of schemas.overrule."""
    return (not cv) if (j1 == "reject" and j2 == "reject") else cv


def mismatch_of(cats, level):
    if level == "none_stated":
        return None
    return (("misrepresented" in cats) or ("false_quote" in cats)) and level in ("existence", "citation")


def llm_labels_for(cats, level, fab_quote=None, i=0, mis_quote=None):
    """Schema-valid synthetic LLM answer (label_v3 JSON) quoting decision i's text."""
    # the duty quote is always the sentence actually in decision i (a mislabelled level still quotes real text)
    text_level = truth(i)["checks"][0]
    quote = S_EXIST if text_level == "existence" else S_SUPPORT if text_level == "support" else ""
    return P.answer(list(cats), [level], fab_quote=fab_quote or s_fab(i), mis_quote=mis_quote or s_mis(i),
                    fq_quote=S_FQ, duty_quote=quote)


def _script(name):
    spec = importlib.util.spec_from_file_location("qa_e2e_" + name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _real_state() -> dict[str, str]:
    out = {}
    for d in ("data", "coding", "results", "llm_runs"):
        base = ROOT / d
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    st = p.stat()
                    out[str(p)] = f"{st.st_size}:{st.st_mtime_ns}"
    return out


# ---------------------------------------------------------------------------- the run


def test_end_to_end_mock_pipeline(tmp_path, monkeypatch):
    real_before = _real_state()
    root = tmp_path / "proj"
    for d in ("data/raw/charlotin/2099-01-01", "data/raw/decisions", "data/interim/text", "data/interim/passages",
              "data/samples", "data/processed", "coding/submissions", "results", "docs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "tests" / "fixtures" / "llm" / "rulebook.md", root / "docs" / "rulebook.md")

    cfg = copy.deepcopy(load_config())
    cfg.pop("_path", None)
    cfg["charlotin"]["snapshot_date"] = "2099-01-01"
    cfg["charlotin"]["raw_dir"] = str(root / "data/raw/charlotin")
    cfg["frame"] = {"path": str(root / "data/interim/frame.parquet"), "attrition_path": str(root / "results/attrition.csv"),
                    "court_unmatched_path": str(root / "results/court_level_unmatched.csv")}
    cfg["agreement"].update({"submissions_dir": str(root / "coding/submissions"), "samples_dir": str(root / "data/samples"),
                             "output_dir": str(root / "results/agreement"), "gold_dir": str(root / "data/processed"),
                             "override_log_path": str(root / "results/override_log.csv"), "bootstrap_reps": 300})
    cfg["llm"]["rulebook_path"] = "docs/rulebook.md"
    # D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
    cfg["llm"]["gate_set"] = "validation30"
    cfg["llm"]["flag_llm_differs"] = True   # this end-to-end test covers the flagged-review path (off for the project, D-050)
    cfg["analysis"]["gold_sets"] = ["validation30", "validation_topup*"]
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cfg["_path"] = str(cfg_path)
    s08, s09, s14 = _script("08_agreement.py"), _script("09_reconcile.py"), _script("14_analysis.py")
    s10, s11, s12, s13 = (_script(n) for n in ("10_llm_label.py", "11_check_evidence.py", "12_llm_vs_gold.py",
                                               "13_flag_for_review.py"))
    for m in (s08, s09, s14):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)  # these default to the real results/

    # ---- 1. snapshot -> frame -> attrition (filters 1-3) ----------------------------------------
    snap = root / "data/raw/charlotin/2099-01-01/download.csv"
    pd.DataFrame(snapshot_rows(), columns=SNAP_COLS).to_csv(snap, index=False)
    raw = charlotin.read_snapshot(snap)
    allrows = charlotin.build_rows(raw, cfg)
    assert len(allrows) == 31
    frame, att13 = charlotin.apply_filters(allrows, cfg)
    assert [(a["step"], a["n_in"], a["n_removed"], a["n_out"]) for a in att13] == [
        ("1_us", 31, 2, 29), ("2_lawyer", 29, 2, 27), ("3_court_scope", 27, 1, 26)]
    assert len(frame) == 26
    fr = frame.set_index("decision_id")
    assert bool(fr.loc[did_of(5), "party_mixed"]) is True and int(fr["party_mixed"].sum()) == 1
    assert pd.isna(fr.loc[did_of(25), "date"])                      # malformed date -> NaT, row kept
    assert fr.loc[did_of(25), "source_kind"] == "missing"
    for i in range(24):
        t = truth(i)
        for c in CORE:
            assert bool(fr.loc[did_of(i), f"charlotin_{c}"]) is (c in t["cats"]), (i, c)
        assert fr.loc[did_of(i), "court_system"] == ("federal" if t["court"] == FED else "state")
    frame = frame[list(S.FRAME_COLUMNS) + [c for c in frame.columns if c not in S.FRAME_COLUMNS]]
    frame.to_parquet(root / "data/interim/frame.parquet", index=False)

    # ---- 2. fake decision files -> text + quality (incl. OCR) ------------------------------------
    ext = dict(cfg["extract"])
    words = TX.load_wordlist(ext.get("wordlist_path"))
    calls = []

    def stub_ocr(page):
        calls.append(page.number)
        return text_of(23)
    qual, manifest = [], []
    for i in range(25):
        d = did_of(i)
        if i == 22:
            src = root / f"data/raw/decisions/{d}.pdf"
            make_pdf(src, text_of(i), image_only=False)
            ex = TX.extract_file(src, ext, None)
        elif i in (23, 24):
            src = root / f"data/raw/decisions/{d}.pdf"
            make_pdf(src, "", image_only=True)
            ex = TX.extract_file(src, ext, stub_ocr if i == 23 else None, "stub OCR" if i == 23 else "OCR unavailable")
        else:
            src = root / f"data/raw/decisions/{d}.txt"
            src.write_text(text_of(i), encoding="utf-8")
            ex = TX.extract_file(src, ext, None)
        q = TX.assess_quality(ex, ext, words)
        qual.append({"decision_id": d, **q})
        manifest.append({"decision_id": d, "status": "ok", "source": "charlotin", "error": ""})
        if q["quality_flag"] == "ok":
            TX.write_text_outputs(root / "data/interim/text", d, ex)
    manifest.append({"decision_id": did_of(25), "status": "not_retrievable", "source": "charlotin", "error": "no link"})
    qdf = pd.DataFrame(qual).set_index("decision_id")
    assert calls == [0]                                              # stub OCR used exactly once (decision 23)
    assert bool(qdf.loc[did_of(23), "ocr_used"]) and qdf.loc[did_of(23), "quality_flag"] == "ok"
    assert not bool(qdf.loc[did_of(22), "ocr_used"]) and qdf.loc[did_of(22), "quality_flag"] == "ok"
    assert qdf.loc[did_of(24), "quality_flag"] == "failed"
    assert (qdf.drop(index=did_of(24))["quality_flag"] == "ok").all()
    avail = TX.text_availability(frame, pd.DataFrame(manifest), pd.DataFrame(qual), cfg["sampling"]["readable_flags"])
    assert (avail["text_status"] == "readable").sum() == 24
    _, att = charlotin.build_attrition(allrows, cfg, avail)
    a4 = att[att.step == "4_text_retrievable"].iloc[0]
    assert (int(a4.n_in), int(a4.n_removed), int(a4.n_out)) == (26, 2, 24)
    att.to_csv(root / "results/attrition.csv", index=False)

    # ---- 3. passages --------------------------------------------------------------------------
    for i in range(24):
        d = did_of(i)
        raw_t = (root / f"data/interim/text/{d}.txt").read_text(encoding="utf-8")
        pf = PS.build_passage_file(d, raw_t, hashlib.sha256(raw_t.encode()).hexdigest(), cfg["passages"])
        assert PS.validate_passage_file(pf, raw_t) == []
        assert pf["passages"], d                                     # every text has an error keyword at least
        joined = " ".join(p["text"] for p in pf["passages"])
        if truth(i)["checks"] != ["none_stated"]:
            assert "Rule 11" in joined.replace("\n", " ")
        (root / f"data/interim/passages/{d}.json").write_text(json.dumps(pf), encoding="utf-8")

    # ---- 4. samples ---------------------------------------------------------------------------
    sf = sm.sampling_frame(frame, avail, cfg["sampling"]["year_buckets"])
    assert len(sf) == 24 and sf["stratum"].nunique() == 4
    sets, alloc = sm.draw_main(sf, SIZES, SEED)
    sets2, _ = sm.draw_main(sf.sample(frac=1, random_state=1), SIZES, SEED)
    for name, t in sets.items():
        assert t.to_csv(index=False) == sets2[name].to_csv(index=False)
        t.to_csv(root / f"data/samples/{name}.csv", index=False, lineterminator="\n")
    ids = {n: set(t["decision_id"]) for n, t in sets.items()}
    assert sum(map(len, ids.values())) == len(set().union(*ids.values())) == 14
    assert not ({did_of(24), did_of(25)} & set().union(*ids.values()))
    pool = sf[~sf.decision_id.isin(ids["practice"] | ids["pilot20"])]
    assert set(pool["stratum"]) <= set(sm.strata_table(sf, sets["validation50"])["stratum"])  # D-029a
    # validation30 is drawn as a stratified subsample of validation50 (here all 8 of its decisions)
    v30, _ = sm.draw_subsample(sf, set(sets["validation50"]["decision_id"]), 8, SEED)
    assert set(v30["decision_id"]) == set(sets["validation50"]["decision_id"]) and set(v30["set"]) == {"validation30"}
    v30.to_csv(root / "data/samples/validation30.csv", index=False, lineterminator="\n")
    val = v30.sort_values("order")["decision_id"].tolist()
    idx = {did_of(i): i for i in range(26)}

    # ---- 5. two synthetic coders with deliberate disagreements --------------------------------
    T = {d: truth(idx[d]) for d in val}
    duty_ids = [d for d in val if T[d]["checks"] != ["none_stated"]]
    d_b = duty_ids[0]                                                # benji flips existence <-> support
    d_a = val[1] if val[1] != d_b else val[2]                        # aj toggles misrepresented in blind A
    d_s = [d for d in val if d not in (d_b, d_a)][0]                 # benji adds a sanction type
    mis_true = [d for d in val if "misrepresented" in T[d]["cats"]]
    mis_false = [d for d in val if "misrepresented" not in T[d]["cats"]]
    d_flip_mis = mis_true[0]                                         # both reject Charlotin misrepresented=True
    d_one_rej = mis_false[0]                                         # only aj rejects fabricated -> retained
    d_flip_fq = [d for d in val if "false_quote" not in T[d]["cats"] and d != d_flip_mis][-1]  # both reject fq=False
    blind = {"aj": {}, "benji": {}}
    judg = {"aj": {d: {} for d in val}, "benji": {d: {} for d in val}}
    for d in val:
        for coder in ("aj", "benji"):
            cats, checks, sanc = list(T[d]["cats"]), list(T[d]["checks"]), ["monetary"]
            if coder == "benji" and d == d_b:
                checks = ["support"] if checks == ["existence"] else ["existence"]
            if coder == "aj" and d == d_a:
                cats = [c for c in cats if c != "misrepresented"] if "misrepresented" in cats else cats + ["misrepresented"]
            if coder == "benji" and d == d_s:
                sanc = ["warning_admonishment", "monetary"]
            blind[coder][d] = (cats, checks, sanc)
    judg["aj"][d_flip_mis]["misrepresented"] = judg["benji"][d_flip_mis]["misrepresented"] = "reject"
    judg["aj"][d_one_rej]["fabricated"] = "reject"
    judg["aj"][d_flip_fq]["false_quote"] = judg["benji"][d_flip_fq]["false_quote"] = "reject"
    charl = {d: {c: c in T[d]["cats"] for c in CORE} for d in val}
    for coder in ("aj", "benji"):
        recs = []
        for k, d in enumerate(val):
            cats, checks, sanc = blind[coder][d]
            recs.append(synth.record(coder, "validation30", d, "blind", f"2026-11-20T10:{k:02d}:00Z",
                                     synth.step1(cats=cats, checks=checks, sanction=sanc)))
            recs.append(synth.record(coder, "validation30", d, "reveal", f"2026-11-20T11:{k:02d}:00Z",
                                     synth.reveal_body(charl[d], judg[coder][d])))
        synth.write_submission(root / f"coding/submissions/{coder}_validation30.jsonl", recs)

    # ---- 6. agreement (scripts/08) ------------------------------------------------------------
    assert s08.main(["--set", "validation30", "--config", str(cfg_path)]) == 0
    out08 = root / "results/agreement/validation30"
    metrics = json.loads((out08 / "metrics.json").read_text())
    m1 = metrics["step1"]
    bmax = {c: [blind[c][d][1][0] for d in sorted(val)] for c in ("aj", "benji")}
    assert m1["n_decisions"] == 8
    assert m1["variable_b_max"]["kappa"] == pytest.approx(hand_kappa(bmax["aj"], bmax["benji"]))
    assert m1["variable_b_max"]["raw_agreement"] == pytest.approx(7 / 8)
    am = {c: ["misrepresented" in blind[c][d][0] for d in sorted(val)] for c in ("aj", "benji")}
    assert m1["variable_a"]["misrepresented"]["kappa"] == pytest.approx(hand_kappa(am["aj"], am["benji"]))
    assert m1["variable_a"]["misrepresented"]["n_disagree"] == 1
    assert m1["variable_a"]["fabricated"]["kappa"] is None          # constant True for both: undefined
    ch2 = metrics["step2_charlotin"]
    assert (ch2["misrepresented"]["both_reject"], ch2["fabricated"]["one_reject"], ch2["false_quote"]["both_reject"]) == (1, 1, 1)
    assert ch2["overall"]["overrule_rate"] == pytest.approx(2 / 24)
    gate = pd.read_csv(out08 / "gate_table.csv").set_index("statistic")
    # D-041: the configured gate uses the 3-level Variable B scale; the 5-level max is still reported.
    b3 = {c: [S.b_level_3(x) for x in bmax[c]] for c in ("aj", "benji")}
    assert gate.loc[A.B3_GATE_ROW, "value"] == pytest.approx(hand_kappa(b3["aj"], b3["benji"]))
    assert "Variable B max level" not in gate.index
    assert m1["variable_b_3level"]["kappa"] == pytest.approx(hand_kappa(b3["aj"], b3["benji"]))
    dis = pd.read_csv(out08 / "disagreements.csv", dtype=str, keep_default_na=False)
    req = dis[dis.resolution_required == "True"]
    assert set(zip(req.decision_id, req.field)) == {(d_b, "b_checks"), (d_s, "sanction_type")}
    assert set(zip(dis.decision_id, dis.field, dis.reason)) >= {(d_a, "a_misrepresented", "variable_a_for_review")}

    # ---- 7. reconcile: refuses until resolved, then gold + override log (scripts/09) ----------
    assert s09.main(["--set", "validation30", "--config", str(cfg_path)]) == 2
    assert not (root / "data/processed/gold_validation30.parquet").exists()
    dis.loc[(dis.decision_id == d_b) & (dis.field == "b_checks"), ["resolution", "resolution_rationale"]] = ["=aj", "discussed"]
    dis.loc[(dis.decision_id == d_s) & (dis.field == "sanction_type"), ["resolution", "resolution_rationale"]] = ['["monetary"]', "discussed"]
    dis.to_csv(out08 / "disagreements.csv", index=False)
    assert s09.main(["--set", "validation30", "--config", str(cfg_path)]) == 0
    gold = pd.read_parquet(root / "data/processed/gold_validation30.parquet").set_index("decision_id")
    log = pd.read_csv(root / "results/override_log.csv", dtype={"decision_id": str})
    assert len(gold) == 8 and len(log) == 24 and int(log["overruled"].astype(str).eq("True").sum()) == 2
    gold_cats = {}
    for d in val:
        cats = [c for c in CORE if rule(charl[d][c], judg["aj"][d].get(c, "accept"), judg["benji"][d].get(c, "accept"))]
        gold_cats[d] = cats
        for c in CORE:
            assert bool(gold.loc[d, f"a_{c}"]) is (c in cats), (d, c)
        assert gold.loc[d, "b_max_level"] == T[d]["checks"][0]       # resolution "=aj" == truth
        assert json.loads(gold.loc[d, "sanction_type"]) == ["monetary"]
        mm = mismatch_of(cats, T[d]["checks"][0])
        assert (gold.loc[d, "mismatch"] is None if mm is None else bool(gold.loc[d, "mismatch"]) is mm), d
    assert bool(gold.loc[d_flip_mis, "a_misrepresented"]) is False and bool(gold.loc[d_flip_fq, "a_false_quote"]) is True
    assert bool(gold.loc[d_one_rej, "a_fabricated"]) is True
    assert gold.loc[d_b, "resolution_source"] == "discussion" and gold.loc[d_s, "resolution_source"] == "discussion"

    # ---- 8. LLM labels on validation30 (MockClient) with one invented quotation ---------------
    d_inv = val[0]
    d_llm_b = next(d for d in val if T[d]["checks"] == ["support"] and d != d_inv)
    llm_val = {}
    for d in val:
        level = "existence" if d == d_llm_b else T[d]["checks"][0]
        llm_val[d] = (list(T[d]["cats"]), level)
    script = {d: [llm_labels_for(llm_val[d][0], llm_val[d][1], fab_quote=INVENTED if d == d_inv else None, i=idx[d])]
              for d in val}
    mc = MockClient(script=script)
    code = s10.main(["--set", "validation30", "--run-id", "MOCK_val"], cfg=cfg, root=root, client=mc,
                    echo=lambda s: None, sleep=lambda s: None)
    assert code == 0 and len(mc.calls) == 8
    sent = " ".join(r.user_text for r in mc.calls)
    for leak in ("invented case", "wrong holding", "quote not in source"):   # Charlotin item text never sent
        assert leak not in sent

    # ---- 9. evidence check catches the invented quotation (scripts/11) ------------------------
    mc_rq = MockClient(script={d_inv: [llm_labels_for(llm_val[d_inv][0], llm_val[d_inv][1], fab_quote=INVENTED, i=idx[d_inv])]})
    assert s11.main(["--run", "MOCK_val"], cfg=cfg, root=root, client=mc_rq, echo=lambda s: None) == 0
    assert len(mc_rq.calls) == 1 and INVENTED in mc_rq.calls[0].user_text   # re-queued once with the bad quote
    rd = root / "llm_runs/MOCK_val"
    finals = {r["decision_id"]: r for r in map(json.loads, (rd / "final.jsonl").read_text().splitlines())}
    assert finals[d_inv]["evidence_check"]["variable_a.evidence.fabricated"] == "unresolved"
    assert finals[d_inv]["labels"]["variable_a"]["evidence"]["fabricated"] == INVENTED   # never silently fixed
    for d in val:
        if d != d_inv:
            assert set(finals[d]["evidence_check"].values()) <= {"exact"}, (d, finals[d]["evidence_check"])
    rep = json.loads((rd / "evidence_report.json").read_text())
    assert rep["n_unresolved_labels"] == 1 and rep["n_decisions_with_unresolved"] == 1

    # ---- 10. LLM vs gold (scripts/12) -----------------------------------------------------------
    code = s12.main(["--run", "MOCK_val", "--allow-mock"], cfg=cfg, root=root, echo=lambda s: None)
    g12 = json.loads((root / "results/llm_vs_gold/MOCK_val/gate.json").read_text())
    rows = {r["statistic"]: r for r in g12["rows"]}
    exp_b = hand_kappa([S.b_level_3(llm_val[d][1]) for d in sorted(val)],
                       [S.b_level_3(T[d]["checks"][0]) for d in sorted(val)])
    assert rows[A.B3_GATE_ROW]["value"] == pytest.approx(exp_b)
    assert rows[A.B3_GATE_ROW]["result"] == ("PASS" if exp_b >= 0.7 else "FAIL")
    llm_mis = ["misrepresented" in llm_val[d][0] for d in sorted(val)]
    gold_mis = ["misrepresented" in gold_cats[d] for d in sorted(val)]
    m12 = json.loads((root / "results/llm_vs_gold/MOCK_val/metrics.json").read_text())
    assert m12["variable_a"]["misrepresented"]["raw_agreement"] == pytest.approx(
        sum(a == b for a, b in zip(llm_mis, gold_mis)) / 8)
    assert rows["LLM coverage of gold set"]["value"] == pytest.approx(1.0)
    assert g12["n_with_unresolved_evidence"] == 1 and g12["mock"] is True
    assert code == (0 if g12["overall"] == "PASS" else 1)
    assert not (root / "results/llm_vs_gold/gate_latest.json").exists()  # a mock gate never unlocks the full run

    # ---- 11. full mock run, evidence, flagged review (scripts/10, 11, 13) -----------------------
    full_ids = sorted(set(frame.decision_id) - set().union(*ids.values()), key=lambda x: (len(x), x))
    assert len(full_ids) == 12
    readable_full = [d for d in full_ids if d not in (did_of(24), did_of(25))]
    d_flag = next(d for d in readable_full if "misrepresented" not in truth(idx[d])["cats"])
    llm_full = {d: (list(truth(idx[d])["cats"]) + (["misrepresented"] if d == d_flag else []), truth(idx[d])["checks"][0])
                for d in readable_full}
    def full_reply(req):
        d = req.metadata["decision_id"]
        # the wrong 'misrepresented' label on d_flag quotes a real sentence (so evidence passes, A still differs)
        return llm_labels_for(*llm_full[d], i=idx[d], mis_quote=s_fab(idx[d]) if d == d_flag else None)
    mc_full = MockClient(default=full_reply)
    out10: list[str] = []
    code = s10.main(["--set", "full", "--run-id", "MOCK_full", "--override-gate", "QA e2e mock"], cfg=cfg, root=root,
                    client=mc_full, echo=out10.append, sleep=lambda s: None)
    assert code == 0, out10
    assert sorted({r.metadata["decision_id"] for r in mc_full.calls}) == sorted(readable_full)   # no text -> skipped
    assert s11.main(["--run", "MOCK_full"], cfg=cfg, root=root, echo=lambda s: None) == 0
    assert s13.main(["--run", "MOCK_full", "--allow-mock"], cfg=cfg, root=root, echo=lambda s: None) == 0
    fl = pd.read_csv(root / "llm_runs/MOCK_full/flagged_review.csv", dtype={"decision_id": str})
    assert fl["decision_id"].tolist() == [d_flag]
    assert not (root / "data/samples/flagged_review.csv").exists()

    # ---- 12. flagged review by both synthetic coders, A-only reconcile ------------------------
    ch_f = {c: bool(fr.loc[d_flag, f"charlotin_{c}"]) for c in CORE}
    rf = {c: [synth.record(c, "flagged_review", d_flag, "reveal", "2026-11-21T10:00:00Z",
                           synth.reveal_body(ch_f, {"misrepresented": "reject"}))] for c in ("aj", "benji")}
    outf = R.reconcile("flagged_review", None, None, A.charlotin_table(rf["aj"]), A.charlotin_table(rf["benji"]), None,
                       coder_1="aj", coder_2="benji", a_only=True)
    assert bool(outf.gold.iloc[0]["a_misrepresented"]) is True       # both rejected Charlotin's False -> flipped
    outf.gold.to_parquet(root / "data/processed/gold_flagged_review.parquet", index=False)

    # ---- 13. analysis (scripts/14) --------------------------------------------------------------
    cfg2 = yaml.safe_load(cfg_path.read_text())
    cfg2["analysis"].update({"output_dir": str(root / "results/analysis"),
                             "table_path": str(root / "data/processed/analysis_table.parquet"),
                             "llm_labels_path": str(root / "llm_runs/MOCK_full/llm_labels.parquet"),
                             "gold_sets": ["validation30"]})
    cfg_path.write_text(yaml.safe_dump(cfg2, sort_keys=False))
    # the real attrition file from charlotin.build_attrition (incl. the 5_states_duty placeholder row) is used as is
    assert s14.main(["--config", str(cfg_path), "--stretch"]) == 0
    res = json.loads((root / "results/analysis/results.json").read_text())
    # expected, recomputed from the design: gold for validation30, LLM for the rest, flagged A from the review
    final = {}
    for d in val:
        final[d] = (gold_cats[d], T[d]["checks"][0], "gold")
    for d in readable_full:
        cats, level = llm_full[d]
        if d == d_flag:
            cats = [c for c in CORE if c in cats]                     # flagged gold A == LLM A here (misrep True)
        final[d] = (cats, level, "flagged_review" if d == d_flag else "llm")
    duty = {d: v for d, v in final.items() if v[1] != "none_stated"}
    k = sum(bool(mismatch_of(v[0], v[1])) for v in duty.values())
    restricted = {d: v for d, v in duty.items() if ("misrepresented" in v[0] or "false_quote" in v[0])}
    k_r = sum(bool(mismatch_of(v[0], v[1])) for v in restricted.values())
    assert res["n_by_source"] == {"gold": 8, "llm": len(readable_full) - 1, "flagged_review": 1}
    assert (res["main"]["n"], res["main"]["k"]) == (len(duty), k)
    assert res["main"]["rate"] == pytest.approx(k / len(duty))
    assert res["main"]["ci_low"] <= res["main"]["rate"] <= res["main"]["ci_high"]
    assert (res["restricted"]["n"], res["restricted"]["k"]) == (len(restricted), k_r)
    att_out = pd.read_csv(root / "results/analysis/attrition.csv")
    sd = att_out[att_out.step == "states_duty"].iloc[0]
    assert (int(sd.n_in), int(sd.n_out)) == (len(final), len(duty))
    assert list(att_out["step"][:4]) == ["1_us", "2_lawyer", "3_court_scope", "4_text_retrievable"]
    rob = pd.read_csv(root / "results/analysis/robustness.csv").set_index("variant")
    hand = {d: v for d, v in duty.items() if v[2] == "gold"}
    assert int(rob.loc["hand-coded only", "n"]) == len(hand)
    assert int(rob.loc["hand-coded only", "k"]) == sum(bool(mismatch_of(v[0], v[1])) for v in hand.values())
    summary = (root / "results/analysis/summary.md").read_text()
    assert f"n = {len(duty)}" in summary
    for f in ("crosstab.csv", "trend.csv", "regression.csv"):
        assert (root / "results/analysis" / f).exists()

    # ---- nothing real was touched ---------------------------------------------------------------
    assert _real_state() == real_before, "the e2e run wrote into the real data/, coding/, results/ or llm_runs/"


def test_script_14_accepts_attrition_written_by_frame_builder(tmp_path):
    from mismatch import analysis as AN
    cfg = load_config()
    allrows = charlotin.build_rows(pd.DataFrame(snapshot_rows(), columns=SNAP_COLS).astype(str).replace("nan", ""), cfg)
    _, att = charlotin.build_attrition(allrows, cfg, None)
    p = tmp_path / "attrition.csv"
    att.to_csv(p, index=False)                       # exactly what charlotin.write_attrition writes
    prior = pd.read_csv(p)                           # exactly what scripts/14 reads
    table = pd.DataFrame([{"decision_id": "1", "source": "gold", "date": "2025-03-01", "court_raw": "X",
                           "court_level": "trial", "court_category": "federal_trial", "party_mixed": False,
                           "a_fabricated": True, "a_misrepresented": True, "a_false_quote": False, "a_other": False,
                           "a_cannot_determine": False, "b_checks": '["existence"]', "b_max_level": "existence",
                           "b_explicitness": "explicit", "b_imposed_or_mentioned": "imposed"}])
    res = AN.run_analysis(table, AN.AnalysisSettings(), prior_attrition=prior)
    assert res.main["n"] == 1
