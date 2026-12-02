"""Headless tests of app/coding_app.py with Streamlit AppTest on synthetic fixtures.

Covers spec section 10: required-field enforcement, autosave/resume, Step 1 lock
after reveal (amend record), export refusal, and the blinding guarantees. Every
test runs against a temporary copy of tests/fixtures/app/, never real data.
"""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "coding_app.py"
FIX = ROOT / "tests" / "fixtures" / "app"
sys.path.insert(0, str(ROOT / "app"))

from mismatch.coding_store import AppPaths, CodingStore, StoreError  # noqa: E402

SENTINELS = ("SENTINEL_CHARLOTIN", "SENTINEL_ERROR_PROFILE", "SENTINEL_STRATUM",
             "SENTINEL_OTHER_CODER", "SENTINEL_LLM", "SENTINEL_RESULTS", "SENTINEL_OUTCOME")
KEYWORDS = [r"verif(y|ies|ied|ying|ication)", r"\bread(s|ing)?\b", r"confirm(s|ed|ing|ation)?",
            r"\bcheck(s|ed|ing)?\b", "Rule 11", "reasonable inquiry"]


# ---------------------------------------------------------------------------
# Fixture data root
# ---------------------------------------------------------------------------


def build_data_root(root: Path) -> Path:
    shutil.copytree(FIX / "data", root / "data")
    frame = pd.DataFrame(json.loads((FIX / "frame.json").read_text()))
    frame.to_parquet(root / "data" / "interim" / "frame.parquet")
    pdir = root / "data" / "interim" / "passages"
    pdir.mkdir(parents=True)
    for t in (root / "data" / "interim" / "text").glob("*.txt"):
        text = t.read_text(encoding="utf-8")
        spans = sorted((max(0, m.start() - 60), min(len(text), m.end() + 60))
                       for k in KEYWORDS for m in re.finditer(k, text, re.I))
        merged: list[list[int]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        pf = {"schema_version": "1.0", "decision_id": t.stem,
              "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "window_chars": 60,
              "keywords_config_hash": "test",
              "passages": [{"start": s, "end": e, "text": text[s:e], "keywords": []} for s, e in merged]}
        (pdir / f"{t.stem}.json").write_text(json.dumps(pf))
    # Planted files the app must never read (blinding sentinels).
    other = root / "coding" / "local" / "benji"
    other.mkdir(parents=True)
    (other / "practice.jsonl").write_text(json.dumps({
        "decision_id": "9001", "step": "blind", "coder_id": "benji", "set": "practice",
        "complete": True, "other": {"notes": "SENTINEL_OTHER_CODER"}}) + "\n")
    sub = root / "coding" / "submissions"
    sub.mkdir(parents=True)
    (sub / "benji_practice.jsonl").write_text('{"notes": "SENTINEL_OTHER_CODER"}\n')
    llm = root / "llm_runs" / "run1"
    llm.mkdir(parents=True)
    (llm / "outputs.jsonl").write_text('{"decision_id": "9001", "labels": "SENTINEL_LLM"}\n')
    res = root / "results"
    res.mkdir()
    (res / "override_log.csv").write_text("SENTINEL_RESULTS\n")
    return root


@pytest.fixture
def data_root(tmp_path, monkeypatch) -> Path:
    root = build_data_root(tmp_path / "root")
    monkeypatch.setenv("MISMATCH_DATA_ROOT", str(root))
    monkeypatch.setenv("MISMATCH_CODER", "aj")
    monkeypatch.setenv("MISMATCH_SET", "practice")
    monkeypatch.delenv("MISMATCH_CONFIG", raising=False)
    return root


def new_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def store_for(root: Path, coder: str = "aj") -> CodingStore:
    from mismatch.config import load_config

    paths = AppPaths.from_config(load_config(), root)
    return CodingStore(paths, coder, "practice", ["aj", "benji"])


def jsonl(root: Path, coder: str = "aj") -> list[dict]:
    p = root / "coding" / "local" / coder / "practice.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def all_text(at: AppTest) -> str:
    """Every string the app rendered (markdown, captions, alerts, html, widget values, tables)."""
    parts: list[str] = []
    for coll in (at.markdown, at.caption, at.info, at.success, at.warning, at.error, at.title,
                 at.subheader, at.header, at.text):
        parts += [str(e.value) for e in coll]
    parts += [e.proto.body for e in at.get("html")]
    for coll in (at.text_area, at.text_input):
        parts += [str(w.value) for w in coll]
    for coll in (at.multiselect, at.selectbox, at.radio):
        for w in coll:
            parts += [str(o) for o in w.options] + [str(w.value)]
    for df in at.dataframe:
        parts.append(df.value.to_csv())
    return "\n".join(parts)


def fill_step1(at: AppTest, complete: bool = True) -> AppTest:
    at.multiselect(key="a_cats").set_value(["fabricated", "misrepresented"]).run()
    at.text_area(key="a_ev_fabricated").input("counsel later conceded that the case does not exist")
    at.text_area(key="a_ev_misrepresented").input("it says nothing of the kind; it concerns venue")
    at.multiselect(key="b_checks").set_value(["existence", "support"]).run()
    at.radio(key="b_explicit").set_value("explicit")
    at.radio(key="b_imposed").set_value("imposed")
    at.multiselect(key="b_source").set_value(["quoted_rule", "judge_words"])
    at.text_area(key="b_ev").input("counsel was obligated to read each case cited")
    at.multiselect(key="o_sanction").set_value(["monetary"])
    at.radio(key="o_disclosure").set_value("no")
    if complete:
        at.radio(key="o_conf").set_value("high")
    at.run()
    assert not at.exception, at.exception
    return at


def button_keys(at: AppTest) -> set[str]:
    return {b.key for b in at.button}


def finish_decision(at: AppTest) -> AppTest:
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    for c in ("fabricated", "misrepresented"):
        at.radio(key=f"c_j_{c}").set_value("accept")
    at.radio(key="c_j_false_quote").set_value("accept")
    at.run()
    at.button(key="save_step2").click().run()
    assert not at.exception, at.exception
    return at


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_first_screen_shows_metadata_and_no_charlotin(data_root):
    at = new_app()
    text = all_text(at)
    assert "Doe v. Example Logistics (SYNTHETIC)" in text  # order column respected (9001 first)
    assert "D. Nowhere (synthetic)" in text and "2025-03-14" in text and "trial" in text
    for s in SENTINELS:
        assert s not in text, s
    assert "reveal" not in button_keys(at)
    assert "save_step2" not in button_keys(at)
    # keyword highlighting present in the text pane
    html = at.get("html")[0].proto.body
    assert "<mark" in html and "Rule 11" in html and 'class="psg"' in html


def test_required_fields_enforced(data_root):
    at = new_app()
    at.button(key="save_step1").click().run()
    assert any("not complete" in e.value for e in at.error)
    recs = jsonl(data_root)
    assert len(recs) == 1 and recs[0]["complete"] is False and recs[0]["step"] == "blind"
    assert "reveal" not in button_keys(at)

    fill_step1(at, complete=False)  # confidence missing
    at.button(key="save_step1").click().run()
    assert any("coder_confidence" in e.value for e in at.error)
    assert jsonl(data_root)[-1]["complete"] is False

    at.radio(key="o_conf").set_value("high").run()
    at.button(key="save_step1").click().run()
    rec = jsonl(data_root)[-1]
    assert rec["complete"] is True and rec["variable_b"]["max_level"] == "support"
    from mismatch.config import load_config
    expected_cb = str((load_config().get("app") or {}).get("codebook_version", "v0"))
    assert rec["seconds_spent"] >= 0 and rec["codebook_version"] == expected_cb
    assert "reveal" in button_keys(at)


def test_none_stated_combination_flagged_and_derived_max_live(data_root):
    at = new_app()
    at.multiselect(key="b_checks").set_value(["existence", "citation"]).run()
    assert any("Derived maximum" in m.value and "Citation" in m.value for m in at.markdown)
    at.multiselect(key="b_checks").set_value(["none_stated", "existence"]).run()
    assert any("cannot be combined" in e.value for e in at.error)


def test_autosave_on_navigation_and_resume_after_restart(data_root):
    at = new_app()
    at.multiselect(key="a_cats").set_value(["fabricated"]).run()
    at.text_area(key="a_ev_fabricated").input("the case does not exist").run()
    at.button(key="nav_next").click().run()
    recs = jsonl(data_root)
    assert recs and recs[-1]["decision_id"] == "9001" and recs[-1]["complete"] is False
    assert "In re Fictional Holdings" in all_text(at)

    # Browser closed: a brand-new session resumes at the last decision worked on.
    at2 = new_app()
    assert "Doe v. Example Logistics" in [m.value for m in at2.markdown][0] or \
        any("Doe v. Example Logistics" in m.value for m in at2.markdown)
    assert at2.multiselect(key="a_cats").value == ["fabricated"]
    assert at2.text_area(key="a_ev_fabricated").value == "the case does not exist"


def test_skip_and_return(data_root):
    at = new_app()
    at.button(key="nav_skip").click().run()
    assert jsonl(data_root)[-1].get("skipped") is True
    st = store_for(data_root).state("9001")
    assert st.status == "skipped"


def test_step1_locks_after_reveal_and_amend_is_new_record(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    assert "SENTINEL_CHARLOTIN" not in all_text(at)
    at.button(key="reveal").click().run()
    assert not at.exception
    text = all_text(at)
    assert "SENTINEL_CHARLOTIN" in text  # Charlotin items only now
    assert at.multiselect(key="a_cats").disabled
    assert "save_step1" not in button_keys(at)
    # The lock is enforced in the store, not only in the UI.
    with pytest.raises(StoreError, match="locked"):
        store_for(data_root).save_blind("9001", {"variable_a": {"categories": ["fabricated"]}})

    at.checkbox(key="amend_mode").check().run()
    assert not at.multiselect(key="a_cats").disabled
    at.radio(key="o_conf").set_value("low").run()
    at.button(key="save_amend").click().run()
    assert any("reason" in e.value for e in at.error)  # reason required
    at.radio(key="o_conf").set_value("low")
    at.text_area(key="amend_reason").input("re-read the sanction paragraph").run()
    at.button(key="save_amend").click().run()
    recs = jsonl(data_root)
    steps = [r["step"] for r in recs]
    assert steps.count("blind") == 1 and steps[-1] == "amend"
    blind = next(r for r in recs if r["step"] == "blind")
    amend = recs[-1]
    assert blind["other"]["coder_confidence"] == "high"  # blind label never lost
    assert amend["other"]["coder_confidence"] == "low" and amend["supersedes"] == blind["record_id"]
    assert amend["amend_reason"] == "re-read the sanction paragraph"


def test_lock_survives_restart(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    at2 = new_app()  # browser closed right after reveal, Step 2 never saved
    assert at2.multiselect(key="a_cats").disabled
    assert "save_step1" not in button_keys(at2)


def test_step2_reject_requires_rationale(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    for c in ("fabricated", "misrepresented"):
        at.radio(key=f"c_j_{c}").set_value("accept")
    at.radio(key="c_j_false_quote").set_value("reject").run()
    at.button(key="save_step2").click().run()
    assert any("rationale" in e.value for e in at.error)
    assert jsonl(data_root)[-1]["complete"] is False
    at.text_area(key="c_r_false_quote").input("No quotation is discussed").run()
    at.button(key="save_step2").click().run()
    rec = jsonl(data_root)[-1]
    assert rec["step"] == "reveal" and rec["complete"] is True
    assert rec["charlotin"]["fabricated"]["charlotin_value"] is True  # value from the frame
    assert rec["charlotin"]["false_quote"]["charlotin_value"] is False


def test_export_refused_when_incomplete_then_forced(data_root):
    at = new_app()
    finish_decision(at)
    at.button(key="export").click().run()
    assert any("Export refused" in e.value for e in at.error)
    sub = data_root / "coding" / "submissions"
    assert not (sub / "aj_practice.jsonl").exists()
    at.checkbox(key="force_export").check().run()
    at.button(key="export").click().run()
    assert (sub / "aj_practice.jsonl").exists() and (sub / "aj_practice.jsonl.sha256").exists()
    meta = json.loads((sub / "aj_practice.export.json").read_text())
    assert meta["forced"] is True and sorted(meta["incomplete_decision_ids"]) == ["9002", "9003"]


def test_full_export_after_all_done(data_root):
    at = new_app()
    for _ in range(3):
        finish_decision(at)
        at.button(key="nav_next").click().run()
    at.button(key="export").click().run()
    assert any("Exported" in s.value for s in at.success)
    meta = json.loads((data_root / "coding" / "submissions" / "aj_practice.export.json").read_text())
    assert meta["forced"] is False and meta["n_complete"] == 3


def test_blinding_no_forbidden_reads_and_no_leaks(data_root, monkeypatch):
    opened: list[str] = []
    real_open, real_io_open = builtins.open, io.open
    parquet_cols: list[tuple] = []
    real_read_parquet = pd.read_parquet
    real_read_csv = pd.read_csv
    csv_reads: list[str] = []

    def spy_open(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    def spy_parquet(path, *a, **k):
        opened.append(str(path))
        parquet_cols.append(tuple(k.get("columns") or ()))
        return real_read_parquet(path, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    def spy_csv(path, *a, **k):  # pandas' C engine opens files without builtins.open
        csv_reads.append(str(path))
        opened.append(str(path))
        return real_read_csv(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", spy_parquet)
    monkeypatch.setattr(pd, "read_csv", spy_csv)
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    # Before reveal: no Charlotin column was ever loaded, no sentinel shown.
    assert parquet_cols and all("items_json" not in c and not any(x.startswith("charlotin_") for x in c)
                                for c in parquet_cols)
    for s in SENTINELS:
        assert s not in all_text(at), s
    at.button(key="reveal").click().run()
    at.checkbox(key="force_export").check().run()
    at.button(key="export").click().run()
    text = all_text(at)
    for s in ("SENTINEL_OTHER_CODER", "SENTINEL_LLM", "SENTINEL_RESULTS", "SENTINEL_ERROR_PROFILE"):
        assert s not in text, s
    forbidden = [str((data_root / p).resolve()) for p in
                 ("coding/local/benji", "coding/submissions/benji_practice.jsonl", "llm_runs", "results",
                  "data/samples/practice_strata.csv")]
    for f in opened:
        rf = str(Path(f).resolve())
        assert not any(rf.startswith(x) for x in forbidden), f"app opened forbidden file {f}"
    assert csv_reads, "spy did not see the sample CSV being read"
    for f in csv_reads:
        rf = Path(f).resolve()
        assert not rf.name.endswith("_strata.csv"), f"read_csv on strata file {f}"
        assert not str(rf).startswith(str((data_root / "coding" / "local" / "benji").resolve())), f
        assert not rf.name.startswith("benji_"), f


def test_coder_and_set_fixed_for_session(data_root, monkeypatch):
    monkeypatch.delenv("MISMATCH_CODER")
    monkeypatch.delenv("MISMATCH_SET")
    at = new_app()
    assert at.selectbox(key="pick_coder").options == ["aj", "benji"]
    at.selectbox(key="pick_coder").set_value("aj")
    at.selectbox(key="pick_set").set_value("practice").run()
    at.button(key="start").click().run()
    assert not at.exception
    assert at.session_state["coder_id"] == "aj"
    assert not [s for s in at.selectbox if s.key == "pick_coder"]  # no way to switch coder
    monkeypatch.setenv("MISMATCH_CODER", "benji")
    monkeypatch.setenv("MISMATCH_SET", "practice")
    at.run()
    assert at.session_state["coder_id"] == "aj"
    at.button(key="save_step1").click().run()
    assert jsonl(data_root, "aj") and len(jsonl(data_root, "benji")) == 1  # only the planted line


def test_unknown_coder_refused(data_root, monkeypatch):
    monkeypatch.setenv("MISMATCH_CODER", "mallory")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert any("unknown coder" in e.value for e in at.error)


def test_missing_sample_gives_clear_error(data_root, monkeypatch):
    monkeypatch.setenv("MISMATCH_SET", "validation50")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert any("make samples" in e.value for e in at.error)


def test_missing_text_gives_clear_error(data_root):
    (data_root / "data" / "interim" / "text" / "9001.txt").unlink()
    at = new_app()
    assert any("make extract" in e.value for e in at.error)


def test_stale_passages_ignored_with_warning(data_root):
    p = data_root / "data" / "interim" / "text" / "9001.txt"
    p.write_text(p.read_text() + "\nEdited.\n")
    at = new_app()
    assert any("different version" in c.value for c in at.caption)


def test_evidence_not_in_text_warns(data_root):
    at = new_app()
    at.multiselect(key="a_cats").set_value(["fabricated"]).run()
    at.text_area(key="a_ev_fabricated").input("this sentence is not in the decision").run()
    assert any("Not found verbatim" in c.value for c in at.caption)
    at.text_area(key="a_ev_fabricated").input("the case does not\nexist").run()
    assert not any("Not found verbatim" in c.value for c in at.caption)


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------


def test_highlight_html_escapes_and_marks():
    import coding_helpers as H

    text = "a <b> verify x Rule 11 y"
    hits = H.find_hits(text, H.compile_keywords(["verif(y|ied)", "Rule 11"]))
    out = H.highlight_html(text, hits, [(0, 5)], dom_id="t")
    assert "&lt;b&gt;" in out and out.count('class="kw"') == 2 and 'id="t-hit-1"' in out


def test_form_roundtrip():
    import coding_helpers as H
    from mismatch.coding_store import normalize_step1

    step1 = {"variable_a": {"categories": ["other"], "evidence": {"other": "x"}, "other_description": "d"},
             "variable_b": {"checks": ["none_stated"]},
             "other": {"ai_disclosure_flag": True, "sanction_type": ["none"], "coder_confidence": "low"}}
    form = H.step1_to_form(normalize_step1(step1))
    assert normalize_step1(H.form_to_step1(form)) == normalize_step1(step1)
    assert H.empty_form()["a_cats"] == [] and H.empty_form()["o_disclosure"] is None


# ---------------------------------------------------------------------------
# Fix round 1
# ---------------------------------------------------------------------------


def test_skip_after_editing_complete_step1_is_not_marked_skipped(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.radio(key="o_conf").set_value("medium").run()   # edit a complete Step 1
    at.button(key="nav_skip").click().run()
    rec = jsonl(data_root)[-1]
    assert rec["complete"] is True and "skipped" not in rec
    assert rec["other"]["coder_confidence"] == "medium"
    assert store_for(data_root).state("9001").status == "step1_saved"
    assert any("not marked skipped" in i.value for i in at.info)


def test_skip_on_complete_unchanged_or_locked_writes_nothing_skipped(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    n = len(jsonl(data_root))
    at.button(key="nav_skip").click().run()           # complete, unchanged: like Next
    assert len(jsonl(data_root)) == n
    at.button(key="nav_prev").click().run()
    at.button(key="reveal").click().run()
    n = len(jsonl(data_root))
    at.button(key="nav_skip").click().run()           # locked: like Next
    assert len(jsonl(data_root)) == n
    assert not any(r.get("skipped") for r in jsonl(data_root))
    assert store_for(data_root).state("9001").status == "step2_pending"


def test_error_keywords_marked_in_distinct_colour(data_root):
    at = new_app()
    body = at.get("html")[0].proto.body
    errs = re.findall(r'<mark class="kw" data-hit="\d+" data-kind="err"[^>]*>(.*?)</mark>', body, re.S)
    assert any("does not exist" in e.lower() for e in errs), errs
    kws = re.findall(r'<mark class="kw" data-hit="\d+" data-kind="kw"[^>]*>(.*?)</mark>', body, re.S)
    assert "Rule 11" in kws
    assert "pink" in body and "error keyword" in body  # legend


def test_error_keyword_helper_marks_fictitious():
    import coding_helpers as H

    text = "Counsel must verify. The case is fictitious and does not exist."
    hits, kinds = H.find_hits_kinds(text, H.compile_keywords(["verif(y|ied)"]),
                                    H.compile_keywords(["fictitious", r"do(es)? not exist"]))
    marked = {text[s:e]: k for (s, e), k in zip(hits, kinds)}
    assert marked == {"verify": "kw", "fictitious": "err", "does not exist": "err"}
    out = H.highlight_html(text, hits, [], dom_id="t", kinds=kinds)
    assert len(re.findall(r'<mark class="kw" data-hit="\d+" data-kind="err"', out)) == 2
    assert 'mark.kw[data-kind="err"]' in out


def test_topup_set_listed_in_picker_only_when_file_exists(data_root, monkeypatch):
    import coding_helpers as H

    sd = data_root / "data" / "samples"
    assert "validation_topup1" not in H.list_known_sets(sd)
    for name in ("validation_topup1", "validation_topup0", "validation_topupX", "validation_topup2"):
        shutil.copy(sd / "practice.csv", sd / f"{name}.csv")
    sets = H.list_known_sets(sd)
    assert sets[-2:] == ["validation_topup1", "validation_topup2"]
    assert "validation_topup0" not in sets and "validation_topupX" not in sets
    monkeypatch.delenv("MISMATCH_CODER")
    monkeypatch.delenv("MISMATCH_SET")
    at = new_app()
    assert "validation_topup1" in at.selectbox(key="pick_set").options


def test_unknown_set_message_mentions_topups(data_root, monkeypatch):
    monkeypatch.setenv("MISMATCH_SET", "validation_topup0")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert any("unknown set" in e.value and "validation_topup<k>" in e.value for e in at.error)


def test_sanction_other_has_its_own_label(data_root):
    at = new_app()
    ms = at.multiselect(key="o_sanction")
    labels = [ms.format_func(o) for o in ms.options]
    assert "Other sanction (say which in Notes)" in labels
    assert "Other error (describe)" not in labels


def test_missing_charlotin_value_is_an_error_not_present(data_root):
    import pandas as pd

    fp = data_root / "data" / "interim" / "frame.parquet"
    df = pd.read_parquet(fp)
    df["charlotin_misrepresented"] = df["charlotin_misrepresented"].astype("boolean")
    df.loc[df["decision_id"].astype(str) == "9001", "charlotin_misrepresented"] = pd.NA
    df.to_parquet(fp)
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    assert not at.exception
    assert any("charlotin_misrepresented" in e.value and "missing" in e.value for e in at.error)
    assert not any("Misrepresented" in m.value and "PRESENT" in m.value for m in at.markdown)
    assert "save_step2" not in button_keys(at)


def test_local_ip_check():
    sys.argv = ["x"]
    src = APP.read_text()
    ns: dict = {}
    exec(src[src.index("def is_local_ip"):src.index("def main")], ns)
    ok = ns["is_local_ip"]
    for ip in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1", "127.0.1.1"):
        assert ok(ip), ip
    for ip in ("192.168.1.5", "::ffff:192.168.1.5", "10.0.0.1", "fe80::1"):
        assert not ok(ip), ip


def test_validation_messages_use_screen_labels(data_root):
    at = new_app()
    at.multiselect(key="a_cats").set_value(["misrepresented"]).run()
    labels = {t.label for t in at.text_area}
    assert "Supporting sentence for 'Misrepresented' (paste from the text)" in labels
    at.button(key="save_step1").click().run()
    err = "\n".join(e.value for e in at.error)
    for friendly in ("Supporting sentence for 'Misrepresented'", "Your confidence", "Sanction type",
                     "Checks the court prescribed"):
        assert friendly in err, friendly
    at.multiselect(key="b_checks").set_value(["support"]).run()
    cap = " ".join(c.value for c in at.caption)
    for friendly in ("Source of the duty", "Explicit or inferred?", "Imposed or only mentioned?",
                     "Supporting sentence(s) for the duty"):
        assert friendly in cap, friendly


def test_friendly_problem_mapping():
    import coding_helpers as H
    from mismatch.schemas import validate_step1, validate_step2

    probs = validate_step1({}) + validate_step2({"charlotin": {"fabricated": {"judgment": "reject"}}})
    out = H.friendly_problems(probs)
    assert all("[" in o for o in out), [o for o in out if "[" not in o]  # every message mapped
    assert any(o.startswith("Rationale for rejecting 'Fabricated'") for o in out)
    assert any(o.startswith("Accept or Reject for 'False quotation'") for o in out)


def test_unsaved_amend_kept_after_step2_save_and_warned(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low").run()
    for c in ("fabricated", "misrepresented", "false_quote"):
        at.radio(key=f"c_j_{c}").set_value("accept")
    at.run()
    at.button(key="save_step2").click().run()
    assert any("amendment is NOT saved" in w.value for w in at.warning)
    assert at.radio(key="o_conf").value == "low"  # edit still on screen, still unsaved
    at.text_area(key="amend_reason").input("misread confidence").run()
    at.button(key="save_amend").click().run()
    recs = jsonl(data_root)
    assert recs[-1]["step"] == "amend" and recs[-1]["other"]["coder_confidence"] == "low"
    assert store_for(data_root).state("9001").done


def test_amend_save_keeps_unsaved_step2_answers(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    at.radio(key="c_j_fabricated").set_value("accept").run()   # Step 2 not saved yet
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low")
    at.text_area(key="amend_reason").input("fix").run()
    at.button(key="save_amend").click().run()
    assert at.radio(key="c_j_fabricated").value == "accept"
    at.button(key="nav_next").click().run()                  # autosaved as Step 2 draft
    rv = [r for r in jsonl(data_root) if r["step"] == "reveal"][-1]
    assert rv["charlotin"]["fabricated"]["judgment"] == "accept"


def test_cannot_determine_no_error_found_is_complete(data_root):
    at = new_app()
    at.multiselect(key="a_cats").set_value(["cannot_determine"]).run()
    assert any("[no_error_found]" in c.value for c in at.caption)
    at.multiselect(key="b_checks").set_value(["none_stated"]).run()
    at.radio(key="o_disclosure").set_value("no")
    at.radio(key="o_conf").set_value("medium")
    at.multiselect(key="o_sanction").set_value(["none"])
    at.text_area(key="o_notes").input("[no_error_found] allegation rejected").run()
    at.button(key="save_step1").click().run()
    rec = jsonl(data_root)[-1]
    assert rec["complete"] is True and rec["variable_a"]["categories"] == ["cannot_determine"]
    assert rec["other"]["notes"].startswith("[no_error_found]")


def test_symlinked_own_dir_refused_in_app(data_root):
    (data_root / "coding" / "local" / "aj").symlink_to(data_root / "coding" / "local" / "benji",
                                                       target_is_directory=True)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert any("must be a real folder" in e.value for e in at.error)
    assert "SENTINEL_OTHER_CODER" not in all_text(at)


def test_reveal_greyed_out_explained(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.radio(key="o_conf").set_value("low").run()
    assert at.button(key="reveal").disabled
    assert any("greyed out" in c.value for c in at.caption)


def test_status_marker_step2_pending(data_root):
    at = new_app()
    fill_step1(at)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    assert "[step 2 pending]" in at.selectbox(key="jump").format_func(0)


def test_old_style_sample_with_strata_columns_still_blind(data_root):
    """A legacy sample CSV that still carries Charlotin-derived columns never leaks them."""
    sd = data_root / "data" / "samples"
    old = pd.read_csv(sd / "practice.csv").merge(pd.read_csv(sd / "practice_strata.csv"),
                                                  on=["decision_id", "set"])
    old.to_csv(sd / "practice.csv", index=False)
    at = new_app()
    assert "Doe v. Example Logistics" in all_text(at)
    for s in ("SENTINEL_STRATUM", "SENTINEL_ERROR_PROFILE"):
        assert s not in all_text(at)


def test_export_does_not_claim_unsaved_amendment_discarded(data_root):
    at = new_app()
    finish_decision(at)
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low").run()       # unsaved amend edit
    at.button(key="export").click().run()
    warns = [w.value for w in at.warning]
    assert not any("was discarded" in w for w in warns), warns
    assert any("NOT saved and is not in this export" in w for w in warns), warns
    assert at.radio(key="o_conf").value == "low"        # still on screen, still saveable
    at.text_area(key="amend_reason").input("fix confidence").run()
    at.button(key="save_amend").click().run()
    assert jsonl(data_root)[-1]["step"] == "amend"
    # Navigating away with an unsaved amendment still warns that it is discarded.
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("medium").run()
    at.button(key="nav_next").click().run()
    assert any("was discarded" in w.value for w in at.warning)


def test_jump_target_accepts_index_or_formatted_label():
    """Regression: Streamlit can return the formatted label of the
    "Go to decision" option instead of its index after the label changes."""
    import coding_helpers as H

    assert H.jump_target(2, 3) == 2
    assert H.jump_target("2", 3) == 2
    assert H.jump_target("1. [skipped] ByoPlanet International v. Johansson and", 3) == 0
    assert H.jump_target("3. [done] Some case (flag)", 3) == 2
    assert H.jump_target("9. [done] Out of range", 3) is None
    assert H.jump_target("not a label", 3) is None
    assert H.jump_target(None, 3) is None


def test_skip_then_jump_does_not_crash(data_root):
    """Manual-testing path: Skip a decision (its label gains [skipped]), then jump."""
    at = new_app()
    at.button(key="nav_skip").click().run()
    assert not at.exception, at.exception
    at.selectbox(key="jump").set_value(0).run()
    assert not at.exception, at.exception
    at.selectbox(key="jump").set_value(2).run()
    assert not at.exception, at.exception


def test_none_stated_shows_duty_implied_only_reminder(data_root):
    at = new_app()
    assert not any("[duty_implied_only]" in c.value for c in at.caption)
    at.multiselect(key="b_checks").set_value(["none_stated"]).run()
    assert any("[duty_implied_only]" in c.value and "B7" in c.value for c in at.caption)
    at.multiselect(key="b_checks").set_value(["existence"]).run()
    assert not any("[duty_implied_only]" in c.value for c in at.caption)


def test_notes_help_lists_all_tags(data_root):
    at = new_app()
    help_text = at.text_area(key="o_notes").help or ""
    for tag in ("[generic_verify]", "[bare_rule]", "[no_error_found]",
                "[derivative_decision]", "[duty_implied_only]"):
        assert tag in help_text
