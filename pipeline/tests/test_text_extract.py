"""Tests for mismatch.text_extract (synthetic PDFs generated with PyMuPDF; OCR mocked)."""
from __future__ import annotations

import pandas as pd
import pytest

from mismatch import text_extract as tx

CFG = {"min_page_chars": 50, "scan_page_chars": 300, "low_chars_per_page": 100, "max_nondict_share": 0.6}


# ------------------------------------------------------------------ normalise
@pytest.mark.parametrize("raw,expected", [
    ("“Quoted” and ‘single’", '"Quoted" and \'single\''),
    ("veri-\nfication of cita-\n  tions", "verification of citations"),
    ("Rule 11-\nBased", "Rule 11- Based"),          # no de-hyphenation before an upper-case letter / digit
    ("well-known  rule", "well-known rule"),         # ordinary hyphen kept
    ("a\n\n\tb\f c  ", "a b c"),
    ("ﬁnd the ofﬁce", "find the office"),   # NFKC ligatures
    ("co­operate", "cooperate"),                # soft hyphen removed
    ("", ""),
])
def test_normalise(raw, expected):
    assert tx.normalise(raw) == expected


def test_normalise_idempotent():
    s = "The “court” must veri-\nfy   each cite."
    assert tx.normalise(tx.normalise(s)) == tx.normalise(s)


# ------------------------------------------------------------------ text-layer PDF
def test_extract_text_layer_pdf(text_pdf):
    ex = tx.extract_file(text_pdf, CFG, ocr=None)
    assert len(ex.pages) == 2 and not ex.ocr_pages and not ex.unread_pages
    assert "UNITED STATES DISTRICT COURT" in ex.text
    assert ex.page_offsets()[1] == len(ex.pages[0]) + len(tx.PAGE_SEPARATOR)
    q = tx.assess_quality(ex, CFG, words=None)
    assert q["quality_flag"] == "ok", q
    assert q["pages"] == 2 and q["ocr_used"] is False and q["chars"] > 0
    assert "verify every citation and confirm that each authority supports the proposition" in tx.normalise(ex.text)


# ------------------------------------------------------------------ image-only PDF / OCR
def test_image_pdf_without_tesseract_is_flagged_failed(image_pdf, monkeypatch):
    monkeypatch.setattr(tx.shutil, "which", lambda exe: None)
    ocr, detail = tx.make_ocr(CFG)
    assert ocr is None and detail == "tesseract not installed"
    ex = tx.extract_file(image_pdf, CFG, ocr=ocr, ocr_detail=detail)
    assert ex.unread_pages == [1]
    q = tx.assess_quality(ex, CFG, words=None)
    assert q["quality_flag"] == "failed"
    assert "tesseract not installed" in q["quality_reason"]


def test_image_pdf_with_mocked_ocr(image_pdf):
    calls = []

    def fake_ocr(page):
        calls.append(page.number)
        return "SCANNED ORDER: counsel must verify citations. " * 5

    ex = tx.extract_file(image_pdf, CFG, ocr=fake_ocr, ocr_detail="mock")
    assert calls == [0] and ex.ocr_pages == [1] and ex.unread_pages == []
    q = tx.assess_quality(ex, CFG, words=None)
    assert q["ocr_used"] is True and q["ocr_pages"] == "1" and q["quality_flag"] == "ok"


def test_ocr_error_on_page_is_recorded_not_raised(image_pdf):
    def boom(page):
        raise RuntimeError("tesseract crashed")

    ex = tx.extract_file(image_pdf, CFG, ocr=boom, ocr_detail="mock")
    assert ex.unread_pages == [1]
    assert tx.assess_quality(ex, CFG, None)["quality_flag"] == "failed"


def test_partial_unread_pages_flag_low():
    ex = tx.Extraction(pages=["x " * 400, ""], unread_pages=[2], ocr_detail="tesseract not installed")
    q = tx.assess_quality(ex, CFG, None)
    assert q["quality_flag"] == "low" and "1 of 2 image-only" in q["quality_reason"]


def test_unopenable_pdf(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf at all")
    ex = tx.extract_file(p, CFG, ocr=None)
    assert tx.assess_quality(ex, CFG, None)["quality_flag"] == "failed"


def test_tesseract_status_never_raises(monkeypatch):
    monkeypatch.setattr(tx.shutil, "which", lambda exe: None)
    assert tx.tesseract_status() == (False, "tesseract not installed")


# ------------------------------------------------------------------ html / txt
def test_html_and_txt(tmp_path):
    h = tmp_path / "1.html"
    h.write_text("<html><style>p{}</style><p>Counsel must <b>verify</b>.</p><p>Second &amp; last.</p></html>")
    ex = tx.extract_file(h, CFG, None)
    assert "Counsel must verify." in ex.text and "Second & last." in ex.text and "p{}" not in ex.text
    t = tmp_path / "2.txt"
    t.write_bytes(b"line one\r\nline two")
    assert tx.extract_file(t, CFG, None).text == "line one\nline two"


# ------------------------------------------------------------------ dictionary metric
def test_nondict_share():
    words = {"court", "verify", "citation", "case"}
    share, method = tx.nondict_token_share("Court verifies citations; xqzt cases", words)
    assert method == "wordlist" and share == pytest.approx(0.2)
    share_h, method_h = tx.nondict_token_share("court xxxxx", None)
    assert method_h == "heuristic" and share_h == pytest.approx(0.5)


def test_low_flag_for_nondict_share():
    ex = tx.Extraction(pages=["qwrtp zxcvb mnbvc " * 50])
    q = tx.assess_quality(ex, CFG, {"court"})
    assert q["quality_flag"] == "low" and "nondict_token_share" in q["quality_reason"]


# ------------------------------------------------------------------ availability (attrition step 4)
def test_text_availability():
    frame = pd.DataFrame({"decision_id": ["1", "2", "3", "4", "5", "6"],
                          "source_kind": ["charlotin_pdf", "charlotin_pdf", "external_other", "missing",
                                          "charlotin_pdf", "charlotin_pdf"]})
    man = pd.DataFrame({"decision_id": ["1", "2", "3", "4", "5"],
                        "status": ["ok", "ok", "not_retrievable", "not_retrievable", "http_error"],
                        "source": ["charlotin", "charlotin", "external_other", "missing", "charlotin"],
                        "error": ["", "", "x", "y", "HTTP 404"]})
    q = pd.DataFrame({"decision_id": ["1", "2"], "quality_flag": ["ok", "low"]})
    a = tx.text_availability(frame, man, q, ["ok"]).set_index("decision_id")
    assert a.loc["1", "text_status"] == "readable"
    assert a.loc["2", "text_status"] == "not_readable" and "low" in a.loc["2", "text_reason"]
    assert "web page" in a.loc["3", "text_reason"] and "no source link" in a.loc["4", "text_reason"]
    assert a.loc["5", "text_reason"] == "fetch failed: http_error"
    assert a.loc["6", "text_status"] == "pending"


def test_write_text_outputs(tmp_path):
    ex = tx.Extraction(pages=["Page “one”", "Page two"])
    raw_p, norm_p, pages_p = tx.write_text_outputs(tmp_path, "9", ex)
    assert raw_p.read_text() == "Page “one”\n\nPage two"
    assert norm_p.read_text() == 'Page "one" Page two'
    assert '"page_start_offsets": [0, 12]' in pages_p.read_text()


def test_settings_hash_changes():
    assert tx.settings_hash(CFG, True) != tx.settings_hash({**CFG, "min_page_chars": 10}, True)
    assert tx.settings_hash(CFG, True) != tx.settings_hash(CFG, False)


@pytest.mark.skipif(not tx.tesseract_status()[0], reason="Tesseract binary not installed")
def test_image_pdf_real_tesseract(image_pdf):
    ocr, detail = tx.make_ocr({"ocr_dpi": 300, "ocr_lang": "eng"})
    ex = tx.extract_file(image_pdf, CFG, ocr=ocr, ocr_detail=detail)
    assert ex.ocr_pages == [1] and "verify" in ex.text.lower()


# ------------------------------------------------------------------ fix round 1 (D-029c/d, reproducibility)
ES_TEXT = ("El tribunal determinó que la parte demandante no presentó los documentos en el plazo establecido "
           "por la ley y que las citas del escrito no existen en la jurisprudencia del país. ") * 15
EN_TEXT = ("The court finds that counsel failed to verify the citations in the brief and that the cases "
           "cited do not exist in any reporter. ") * 15


def test_non_english_check():
    flag, en, es = tx.likely_non_english(ES_TEXT, {})
    assert flag and es > en
    assert not tx.likely_non_english(EN_TEXT, {})[0]
    # an English opinion quoting some Spanish is not flagged
    assert not tx.likely_non_english(EN_TEXT * 3 + ES_TEXT[:400], {})[0]
    # too short to judge / disabled
    assert not tx.likely_non_english(ES_TEXT[:300], {"non_english": {"min_tokens": 200}})[0]
    assert not tx.likely_non_english(ES_TEXT, {"non_english": {"enabled": False}})[0]


def test_assess_quality_non_english_rule():
    q = tx.assess_quality(tx.Extraction(pages=[ES_TEXT]), {**CFG, "max_nondict_share": 1.0}, None)
    assert q["quality_flag"] == "low" and q["quality_reason"].startswith("likely_non_english")
    assert q["quality_rules"] == tx.RULE_NON_ENGLISH
    q2 = tx.assess_quality(tx.Extraction(pages=[EN_TEXT]), CFG, None)
    assert q2["quality_flag"] == "ok" and q2["quality_rules"] == ""


def test_chars_per_page_only_count_and_reasons():
    short = tx.Extraction(pages=["Counsel must verify citations. " * 2, "Short page here. " * 2])
    q = tx.assess_quality(short, {**CFG, "low_chars_per_page": 400}, None)
    assert q["quality_flag"] == "low" and q["quality_rules"] == tx.RULE_CHARS_PER_PAGE
    qdf = pd.DataFrame([{**q, "decision_id": "1"},
                        {"decision_id": "2", "quality_flag": "low", "quality_rules": "chars_per_page;nondict_share"},
                        {"decision_id": "3", "quality_flag": "low", "quality_rules": tx.RULE_NON_ENGLISH},
                        {"decision_id": "4", "quality_flag": "ok", "quality_rules": ""}])
    assert tx.chars_per_page_only_count(qdf) == 1
    frame = pd.DataFrame({"decision_id": ["1", "2", "3", "4"], "source_kind": ["charlotin_pdf"] * 4})
    man = pd.DataFrame({"decision_id": ["1", "2", "3", "4"], "status": ["ok"] * 4, "source": ["charlotin"] * 4,
                        "error": [""] * 4})
    a = tx.text_availability(frame, man, qdf, ["ok"]).set_index("decision_id")["text_reason"]
    assert a["1"] == tx.REASON_CPP_ONLY and a["2"] == "extraction quality_flag=low"
    assert a["3"] == tx.REASON_NON_ENGLISH and a["4"] == "readable"


def test_settings_hash_includes_wordlist_and_tesseract():
    base = tx.settings_hash(CFG, True, "a" * 64, "5.3.0")
    assert base != tx.settings_hash(CFG, True, "b" * 64, "5.3.0")
    assert base != tx.settings_hash(CFG, True, "a" * 64, "5.4.1")
    assert base != tx.settings_hash(CFG, True, None, "5.3.0")
    # Tesseract version is irrelevant when OCR is off
    assert tx.settings_hash(CFG, False, "a" * 64, "5.3.0") == tx.settings_hash(CFG, False, "a" * 64, None)
    assert base != tx.settings_hash({**CFG, "non_english": {"ratio": 2.0}}, True, "a" * 64, "5.3.0")


# ------------------------------------------------------------------ script 04 (offline, synthetic project)
def _s04_project(tmp_path, fixtures_dir, wordlist):
    import yaml

    from mismatch import charlotin as ch
    from mismatch.config import load_config

    real = load_config()
    rows = ch.build_rows(ch.read_snapshot(fixtures_dir / "charlotin_sample.csv"), real)
    frame, _ = ch.build_attrition(rows, real, None)
    interim = tmp_path / "interim"
    interim.mkdir()
    rows.to_parquet(interim / "all_rows_parsed.parquet", index=False)
    frame.to_parquet(interim / "frame.parquet", index=False)
    dec = tmp_path / "dec"
    dec.mkdir()
    (dec / "1.txt").write_text(EN_TEXT)
    (dec / "2.txt").write_text(ES_TEXT)
    pd.DataFrame({"decision_id": ["1", "2"], "source": ["courtlistener"] * 2, "url": ["u1", "u2"],
                  "status": ["ok", "ok"], "file": ["1.txt", "2.txt"]}).to_csv(dec / "manifest.csv", index=False)
    cfg = {k: real[k] for k in ("charlotin", "filters", "court_overrides") if k in real}
    cfg.update({
        "frame": {"path": str(interim / "frame.parquet"), "attrition_path": str(tmp_path / "attrition.csv"),
                  "court_unmatched_path": str(tmp_path / "unmatched.csv")},
        "fetch": {"decisions_dir": str(dec), "manifest": str(dec / "manifest.csv")},
        "extract": {"text_dir": str(interim / "text"), "quality_path": str(interim / "q.csv"),
                    "text_status_path": str(interim / "ts.csv"), "min_page_chars": 50, "scan_page_chars": 300,
                    "low_chars_per_page": 400, "max_nondict_share": 1.0, "wordlist_path": str(wordlist),
                    "tesseract_cmd": "definitely-not-installed-tesseract"},
        "sampling": {"readable_flags": ["ok"]},
    })
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return p


def _s04(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("t04_extract", Path(__file__).resolve().parents[1]
                                                  / "scripts" / "04_extract_text.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = []
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: recs.append(k))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["04_extract_text.py", *argv])
        mod.main()
    return run, recs


def test_s04_refuses_heuristic_then_flags_non_english(tmp_path, fixtures_dir, monkeypatch):
    wl = tmp_path / "words.txt"                       # does not exist yet
    cfg = _s04_project(tmp_path, fixtures_dir, wl)
    run, recs = _s04(monkeypatch)
    with pytest.raises(SystemExit, match="word list"):
        run("--config", str(cfg))
    assert not (tmp_path / "interim" / "q.csv").exists()
    run("--config", str(cfg), "--allow-heuristic-wordlist")
    q = pd.read_csv(tmp_path / "interim" / "q.csv", dtype={"decision_id": str}).set_index("decision_id")
    assert q.loc["1", "quality_flag"] == "ok" and q.loc["2", "quality_flag"] == "low"
    assert q.loc["2", "quality_rules"] == tx.RULE_NON_ENGLISH and q.loc["1", "nondict_method"] == "heuristic"
    att = pd.read_csv(tmp_path / "attrition.csv").set_index("step")
    assert att.loc["4b_english_text", "n_removed"] == 1
    assert recs[-1]["counts"]["likely_non_english"] == 1 and recs[-1]["counts"]["low_chars_per_page_only"] == 0
    assert recs[-1]["extra"]["wordlist_sha256"] is None
    unm = pd.read_csv(tmp_path / "unmatched.csv", dtype=str, keep_default_na=False)   # written by 04 (m1)
    assert list(unm.columns)[:2] == ["decision_id", "court_raw"]
    # a word list appearing changes the settings hash, so both decisions are re-extracted
    wl.write_text("\n".join(EN_TEXT.lower().replace(".", "").split()))
    run("--config", str(cfg))
    assert recs[-1]["counts"]["extracted"] == 2 and recs[-1]["extra"]["wordlist_sha256"]
    run("--config", str(cfg))                         # and then it is up to date
    assert recs[-1]["counts"]["extracted"] == 0 and recs[-1]["counts"]["skipped_up_to_date"] == 2


def test_s04_ids_from_clear_error(tmp_path, fixtures_dir, monkeypatch):
    cfg = _s04_project(tmp_path, fixtures_dir, tmp_path / "w.txt")
    run, _ = _s04(monkeypatch)
    (tmp_path / "ids.csv").write_text("id\n1\n")
    with pytest.raises(SystemExit, match="no 'decision_id' column"):
        run("--config", str(cfg), "--ids-from", str(tmp_path / "ids.csv"))


# ------------------------------------------------------------------ regression: pandas 3 string dtype (Phase 5 crash)
OLD_V1_CSV = (
    "decision_id,source_file,pages,chars,chars_per_page,empty_pages,nondict_token_share,ocr_used,quality_flag,"
    "quality_reason,ocr_pages,source_sha256,text_sha256,nondict_method,extract_settings_sha256\n"
    "1,1.txt,1,2000,2000.0,0,,False,ok,,,oldsha,oldtext,,v1hash\n"          # empty numeric + string columns
    "5,5.pdf,3,90,30.0,2,0.3581,True,low,chars_per_page 30.0 < 400,,s5,t5,wordlist,v1hash\n"
)


def test_read_quality_old_format_explicit_dtypes(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text(OLD_V1_CSV)
    q = tx.read_quality(p)
    assert list(q.columns) == tx.QUALITY_COLUMNS
    assert q["nondict_token_share"].dtype == "float64" and q["chars_per_page"].dtype == "float64"
    assert str(q["pages"].dtype) == "Int64" and str(q["ocr_used"].dtype) == "boolean"
    assert (q["quality_rules"] == "").all()              # column missing in v1 -> empty
    recs = {r["decision_id"]: r for r in q.to_dict("records")}
    recs["1"] = {**recs["1"], "nondict_token_share": 0.3581, "quality_rules": "chars_per_page",
                 "en_stopword_share": 0.31, "ocr_used": False}
    out = tx.write_quality(p, recs.values())              # previously: TypeError on float into str column
    back = tx.read_quality(p).set_index("decision_id")
    assert back.loc["1", "nondict_token_share"] == pytest.approx(0.3581)
    assert back.loc["1", "quality_rules"] == "chars_per_page" and bool(back.loc["5", "ocr_used"]) is True
    assert list(out["decision_id"]) == ["1", "5"] and not list(tmp_path.glob("*.tmp"))


def test_s04_with_old_quality_csv_and_crash_keeps_done_rows(tmp_path, fixtures_dir, monkeypatch):
    wl = tmp_path / "words.txt"
    wl.write_text("the\ncourt\n")
    cfg = _s04_project(tmp_path, fixtures_dir, wl)
    q_path = tmp_path / "interim" / "q.csv"
    q_path.write_text(OLD_V1_CSV)
    run, recs = _s04(monkeypatch)
    real_extract = tx.extract_file

    def boom(path, *a, **k):
        if path.name == "2.txt":
            raise RuntimeError("simulated crash")
        return real_extract(path, *a, **k)

    monkeypatch.setattr(tx, "extract_file", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run("--config", str(cfg))
    q = tx.read_quality(q_path).set_index("decision_id")
    assert q.loc["1", "extract_settings_sha256"] != "v1hash"    # decision 1 saved before the crash
    assert q.loc["1", "quality_flag"] == "ok" and "5" in q.index  # old rows are kept
    monkeypatch.setattr(tx, "extract_file", real_extract)
    run("--config", str(cfg))
    assert recs[-1]["counts"]["extracted"] == 1 and recs[-1]["counts"]["skipped_up_to_date"] == 1
    q = tx.read_quality(q_path).set_index("decision_id")
    assert q.loc["2", "quality_rules"] == tx.RULE_NON_ENGLISH
