"""QA usability tests of the hand-coding app (app/coding_app.py), simulating two coders.

QA tester B. Every test runs Streamlit's headless ``AppTest`` against a temporary copy
of the synthetic fixtures in ``tests/fixtures/app/`` (never the real ``coding/`` or
``data/`` folders). All labels entered here are SYNTHETIC TEST INPUTS chosen to exercise
the app; they are not human codings of any real decision.

Scenario: coder ``benji`` codes the practice set first (his notes/rationales carry
``SENTINEL_BENJI_*`` strings), then coder ``aj`` codes it while every file read is
spied on. Decoy LLM outputs and combined results are planted under ``llm_runs/``,
``results/`` and ``data/processed/``. Known defects are kept as strict xfails.
"""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "coding_app.py"
FIX = ROOT / "tests" / "fixtures" / "app"
for _p in (ROOT / "src", ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mismatch import agreement as AG  # noqa: E402
from mismatch import coding_store as CS  # noqa: E402
from mismatch import schemas as S  # noqa: E402
from mismatch.config import load_config  # noqa: E402

ORDER = ["9001", "9002", "9003"]           # practice.csv "order" column
FIXTURE_KEYWORDS = [r"verif(y|ies|ied|ying|ication)", r"\bread(s|ing)?\b", r"confirm(s|ed|ing|ation)?",
                    r"\bcheck(s|ed|ing)?\b", "Rule 11", "reasonable inquiry"]
LLM_SENTINEL = "SENTINEL_LLM_DECOY"
RESULTS_SENTINEL = "SENTINEL_RESULTS_DECOY"
PROCESSED_SENTINEL = "SENTINEL_PROCESSED_DECOY"
BENJI_SENTINEL = "SENTINEL_BENJI"

# ---------------------------------------------------------------------------
# Synthetic coder inputs (test data, not real labels)
# ---------------------------------------------------------------------------

EV_9001_FAB = "counsel later conceded that the case does not exist"
EV_9001_MIS = "it says nothing of the kind; it concerns venue"
EV_9001_B = "counsel was obligated to read each case cited"
EV_9002_FQ = "Those words appear nowhere in Epsilon v. Zeta."
EV_9002_B = "requiring attorneys to verify every citation produced with generative tools"
EV_9003_FAB = "Appellant's brief cites two decisions that do not exist."
EV_9003_OTHER = 'It also attaches an "exhibit" that is not part of the record.'
EV_9003_B = "Counsel must check that every authority cited actually exists before filing."


def labels_for(coder: str) -> dict[str, dict[str, Any]]:
    """Synthetic Step-1 and Step-2 inputs per decision for one simulated coder.

    The two coders deliberately disagree on 9002 Variable B and 9003 Variable A
    ('other'), and both reject Charlotin's 'misrepresented' on 9001.
    """
    tag = f" {BENJI_SENTINEL}_NOTES" if coder == "benji" else ""
    rat = f"{BENJI_SENTINEL}_RATIONALE synthetic" if coder == "benji" else "synthetic aj rationale"
    d: dict[str, dict[str, Any]] = {
        "9001": {
            "a_cats": ["fabricated", "misrepresented"],
            "a_ev": {"fabricated": EV_9001_FAB, "misrepresented": EV_9001_MIS},
            "b_checks": ["existence", "support"], "b_explicit": "explicit", "b_imposed": "imposed",
            "b_source": ["quoted_rule", "judge_words"], "b_ev": EV_9001_B,
            "o_sanction": ["monetary"], "o_disclosure": "no", "o_conf": "high",
            "o_notes": "synthetic" + tag, "o_flag": False,
            "step2": {"fabricated": ("accept", ""), "misrepresented": ("reject", rat),
                      "false_quote": ("accept", "")},
        },
        "9002": {
            "a_cats": ["false_quote"], "a_ev": {"false_quote": EV_9002_FQ},
            "b_checks": ["citation"], "b_explicit": "explicit", "b_imposed": "mentioned",
            "b_source": ["quoted_rule"], "b_ev": EV_9002_B,
            "o_sanction": ["warning_admonishment"], "o_disclosure": "yes", "o_conf": "medium",
            "o_notes": "synthetic flag reason" + tag, "o_flag": True,
            "step2": {"fabricated": ("accept", ""), "misrepresented": ("accept", ""),
                      "false_quote": ("reject", rat) if coder == "aj" else ("accept", "")},
        },
        "9003": {
            "a_cats": ["fabricated", "other"],
            "a_ev": {"fabricated": EV_9003_FAB, "other": EV_9003_OTHER},
            "a_other_desc": "[factual_record] exhibit not in record",
            "b_checks": ["existence"], "b_explicit": "explicit", "b_imposed": "imposed",
            "b_source": ["judge_words"], "b_ev": EV_9003_B,
            "o_sanction": ["striking_filing"], "o_disclosure": "no", "o_conf": "high",
            "o_notes": "synthetic" + tag, "o_flag": False,
            "step2": {"fabricated": ("accept", ""), "misrepresented": ("accept", ""),
                      "false_quote": ("accept", "")},
        },
    }
    if coder == "benji":
        d["9002"].update({"b_checks": ["none_stated"]})
        d["9003"].update({"a_cats": ["fabricated"], "a_ev": {"fabricated": EV_9003_FAB}})
        d["9003"].pop("a_other_desc")
    return d


# ---------------------------------------------------------------------------
# Fixture data root
# ---------------------------------------------------------------------------


def build_root(root: Path) -> Path:
    """Copy the synthetic app fixtures into ``root`` and plant decoy LLM/results files."""
    shutil.copytree(FIX / "data", root / "data")
    frame = pd.DataFrame(json.loads((FIX / "frame.json").read_text()))
    frame.to_parquet(root / "data" / "interim" / "frame.parquet")
    pdir = root / "data" / "interim" / "passages"
    pdir.mkdir(parents=True)
    for t in (root / "data" / "interim" / "text").glob("*.txt"):
        text = t.read_text(encoding="utf-8")
        spans = sorted((max(0, m.start() - 60), min(len(text), m.end() + 60))
                       for k in FIXTURE_KEYWORDS for m in re.finditer(k, text, re.I))
        merged: list[list[int]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        (pdir / f"{t.stem}.json").write_text(json.dumps({
            "schema_version": "1.0", "decision_id": t.stem,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "window_chars": 60,
            "keywords_config_hash": "qa", "passages": [
                {"start": s, "end": e, "text": text[s:e], "keywords": []} for s, e in merged]}))
    # Decoy LLM output and combined results: the app must never read or show these.
    llm = root / "llm_runs" / "qa_decoy_run"
    llm.mkdir(parents=True)
    (llm / "outputs.jsonl").write_text("".join(json.dumps({
        "decision_id": d, "labels": {"variable_a": {"categories": ["fabricated"],
                                                    "evidence": {"fabricated": LLM_SENTINEL}},
                                     "other": {"notes": LLM_SENTINEL}}}) + "\n" for d in ORDER))
    res = root / "results" / "agreement" / "practice"
    res.mkdir(parents=True)
    (res / "disagreements.csv").write_text(f"decision_id,field\n9001,{RESULTS_SENTINEL}\n")
    (root / "results" / "llm_vs_gold").mkdir(parents=True)
    (root / "results" / "llm_vs_gold" / "gate_latest.json").write_text(json.dumps({"x": LLM_SENTINEL}))
    proc = root / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "gold_practice.csv").write_text(f"decision_id,note\n9001,{PROCESSED_SENTINEL}\n")
    return root


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    r = build_root(tmp_path / "root")
    monkeypatch.setenv("MISMATCH_DATA_ROOT", str(r))
    monkeypatch.delenv("MISMATCH_CONFIG", raising=False)
    monkeypatch.delenv("MISMATCH_CODER", raising=False)
    monkeypatch.delenv("MISMATCH_SET", raising=False)
    return r


def start(monkeypatch, coder: str, set_name: str = "practice", *, check: bool = True,
          query: dict[str, str] | None = None) -> AppTest:
    """Launch a fresh app session (a fresh session = a simulated restart)."""
    monkeypatch.setenv("MISMATCH_CODER", coder)
    monkeypatch.setenv("MISMATCH_SET", set_name)
    at = AppTest.from_file(str(APP), default_timeout=60)
    if query:
        at.query_params.update(query)
    at.run()
    if check:
        assert not at.exception, at.exception
    return at


def jsonl(root: Path, coder: str, set_name: str = "practice") -> list[dict]:
    p = root / "coding" / "local" / coder / f"{set_name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def all_text(at: AppTest) -> str:
    """Every string the app rendered (markdown, alerts, html, widget values, tables)."""
    parts: list[str] = []
    for coll in (at.markdown, at.caption, at.info, at.success, at.warning, at.error, at.title,
                 at.subheader, at.header, at.text):
        parts += [str(e.value) for e in coll]
    parts += [e.proto.body for e in at.get("html")]
    for coll in (at.text_area, at.text_input):
        parts += [str(w.value) for w in coll] + [str(w.label) for w in coll]
    for coll in (at.multiselect, at.selectbox, at.radio):
        for w in coll:
            parts += [str(o) for o in w.options] + [str(w.value)]
    for df in at.dataframe:
        parts.append(df.value.to_csv())
    return "\n".join(parts)


def keys(at: AppTest, kind: str = "button") -> set[str]:
    return {w.key for w in getattr(at, kind)}


def current_did(at: AppTest) -> str:
    return ORDER[at.session_state["idx"]]


def fill_step1(at: AppTest, lab: dict[str, Any], *, skip: tuple[str, ...] = ()) -> AppTest:
    """Enter synthetic Step-1 answers through the widgets (conditional widgets need a rerun)."""
    at.multiselect(key="a_cats").set_value(lab["a_cats"]).run()
    for c, ev in lab["a_ev"].items():
        if f"a_ev_{c}" not in skip:
            at.text_area(key=f"a_ev_{c}").input(ev)
    if "a_other_desc" in lab and "a_other_desc" not in skip:
        at.text_input(key="a_other_desc").input(lab["a_other_desc"])
    at.multiselect(key="b_checks").set_value(lab["b_checks"]).run()
    if lab["b_checks"] != ["none_stated"]:
        for k in ("b_explicit", "b_imposed"):
            if k not in skip:
                at.radio(key=k).set_value(lab[k])
        if "b_source" not in skip:
            at.multiselect(key="b_source").set_value(lab["b_source"])
        if "b_ev" not in skip:
            at.text_area(key="b_ev").input(lab["b_ev"])
    for k in ("o_disclosure", "o_conf"):
        if k not in skip:
            at.radio(key=k).set_value(lab[k])
    if "o_sanction" not in skip:
        at.multiselect(key="o_sanction").set_value(lab["o_sanction"])
    at.text_area(key="o_notes").input(lab["o_notes"])
    if lab.get("o_flag"):
        at.checkbox(key="o_flag").check()
    at.run()
    assert not at.exception, at.exception
    return at


def fill_step2(at: AppTest, lab: dict[str, Any]) -> AppTest:
    for c, (j, r) in lab["step2"].items():
        at.radio(key=f"c_j_{c}").set_value(j)
        if r:
            at.text_area(key=f"c_r_{c}").input(r)
    at.run()
    return at


def code_decision(at: AppTest, lab: dict[str, Any]) -> AppTest:
    fill_step1(at, lab)
    at.button(key="save_step1").click().run()
    assert "reveal" in keys(at), [e.value for e in at.error]
    at.button(key="reveal").click().run()
    fill_step2(at, lab)
    at.button(key="save_step2").click().run()
    assert not at.exception, at.exception
    assert any("is complete" in s.value for s in at.success), [e.value for e in at.error]
    return at


def code_whole_set(monkeypatch, coder: str, export: bool = True) -> AppTest:
    at = start(monkeypatch, coder)
    labs = labels_for(coder)
    for i, did in enumerate(ORDER):
        assert current_did(at) == did
        code_decision(at, labs[did])
        if i < len(ORDER) - 1:
            at.button(key="nav_next").click().run()
    if export:
        at.button(key="export").click().run()
        assert any("Exported" in s.value for s in at.success), [e.value for e in at.error]
    return at


# ---------------------------------------------------------------------------
# 1. Required fields
# ---------------------------------------------------------------------------


def test_required_fields_missing_evidence_and_duty_fields_blocked(root, monkeypatch):
    at = start(monkeypatch, "aj")
    lab = labels_for("aj")["9001"]
    fill_step1(at, lab, skip=("a_ev_misrepresented", "b_explicit", "o_conf"))
    caption = " ".join(c.value for c in at.caption)
    assert "Still missing" in caption and "misrepresented" in caption
    at.button(key="save_step1").click().run()
    err = "\n".join(e.value for e in at.error)
    assert "not complete" in err
    for needle in ("evidence missing for misrepresented", "explicitness required", "coder_confidence"):
        assert needle in err, needle
    rec = jsonl(root, "aj")[-1]
    assert rec["step"] == "blind" and rec["complete"] is False
    assert "reveal" not in keys(at)
    assert any("Available after a complete Step 1" in c.value for c in at.caption)
    # Store-level enforcement too: mark_revealed refuses a draft.
    store = CS.CodingStore(CS.AppPaths.from_config(load_config(), root), "aj", "practice", ["aj", "benji"])
    with pytest.raises(CS.StoreError, match="complete Step 1"):
        store.mark_revealed("9001")


@pytest.mark.parametrize("cats,extra,needle", [
    (["cannot_determine", "fabricated"], {"a_ev_fabricated": "the case does not exist"},
     "cannot_determine must be the only"),
    (["other"], {"a_ev_other": "the case does not exist"}, "other_description required"),
])
def test_required_fields_category_rules_blocked(root, monkeypatch, cats, extra, needle):
    at = start(monkeypatch, "aj")
    at.multiselect(key="a_cats").set_value(cats).run()
    for k, v in extra.items():
        at.text_area(key=k).input(v)
    at.multiselect(key="b_checks").set_value(["none_stated"]).run()
    at.radio(key="o_disclosure").set_value("no")
    at.radio(key="o_conf").set_value("low")
    at.multiselect(key="o_sanction").set_value(["none"]).run()
    at.button(key="save_step1").click().run()
    assert any(needle in e.value for e in at.error), [e.value for e in at.error]
    assert jsonl(root, "aj")[-1]["complete"] is False
    assert "reveal" not in keys(at)


def test_derived_variable_b_maximum_is_live(root, monkeypatch):
    at = start(monkeypatch, "aj")
    for checks, shown in ((["existence"], "Existence"), (["existence", "quotation"], "Quotation"),
                          (["citation", "support"], "Support"), (["none_stated"], "None stated")):
        at.multiselect(key="b_checks").set_value(checks).run()
        assert any("Derived maximum" in m.value and shown in m.value for m in at.markdown), checks
    # none_stated hides the duty fields
    assert "b_explicit" not in keys(at, "radio")


def test_step2_reject_without_rationale_blocked(root, monkeypatch):
    at = start(monkeypatch, "aj")
    fill_step1(at, labels_for("aj")["9001"])
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    for c in S.CORE_CATEGORIES:
        at.radio(key=f"c_j_{c}").set_value("reject")
    at.run()
    at.button(key="save_step2").click().run()
    err = "\n".join(e.value for e in at.error)
    assert all(f"charlotin.{c}.rationale required" in err for c in S.CORE_CATEGORIES)
    assert jsonl(root, "aj")[-1]["complete"] is False
    assert CS.CodingStore(CS.AppPaths.from_config(load_config(), root), "aj", "practice",
                          ["aj", "benji"]).state("9001").status == "step2_pending"


# ---------------------------------------------------------------------------
# 2. Autosave and resume
# ---------------------------------------------------------------------------


def test_autosave_on_jump_and_resume_at_last_decision(root, monkeypatch):
    at = start(monkeypatch, "aj")
    code_decision(at, labels_for("aj")["9001"])
    at.button(key="nav_next").click().run()
    assert current_did(at) == "9002"
    # Partial work on 9002, never saved explicitly; jumping away autosaves it as a draft.
    at.multiselect(key="a_cats").set_value(["false_quote"]).run()
    at.text_area(key="a_ev_false_quote").input(EV_9002_FQ).run()
    at.selectbox(key="jump").set_value(2).run()
    assert current_did(at) == "9003"
    assert any("Autosaved Step 1 for 9002" in i.value for i in at.info)
    last = jsonl(root, "aj")[-1]
    assert last["decision_id"] == "9002" and last["complete"] is False

    at2 = start(monkeypatch, "aj")  # simulated restart (browser closed)
    assert current_did(at2) == "9002"
    assert at2.multiselect(key="a_cats").value == ["false_quote"]
    assert at2.text_area(key="a_ev_false_quote").value == EV_9002_FQ
    assert any("1 of 3 decisions done" in (p.proto.text or "") for p in at2.get("progress"))
    # 9001's saved answers are still there when navigating back.
    at2.button(key="nav_prev").click().run()
    assert current_did(at2) == "9001" and at2.multiselect(key="a_cats").disabled
    assert at2.text_area(key="b_ev").value == EV_9001_B


def test_resume_after_reveal_without_step2(root, monkeypatch):
    at = start(monkeypatch, "aj")
    lab = labels_for("aj")["9001"]
    fill_step1(at, lab)
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()
    at.radio(key="c_j_fabricated").set_value("accept").run()  # not saved
    at2 = start(monkeypatch, "aj")
    assert current_did(at2) == "9001"
    assert at2.multiselect(key="a_cats").disabled and "save_step1" not in keys(at2)
    assert at2.radio(key="c_j_fabricated").value is None   # unsaved Step 2 is not kept
    assert "save_step2" in keys(at2)


def test_resume_skips_done_and_returns_to_skipped(root, monkeypatch):
    at = start(monkeypatch, "aj")
    code_decision(at, labels_for("aj")["9001"])
    at.button(key="nav_next").click().run()
    at.button(key="nav_skip").click().run()      # skip 9002
    assert current_did(at) == "9003"
    code_decision(at, labels_for("aj")["9003"])
    at2 = start(monkeypatch, "aj")
    assert current_did(at2) == "9002"           # only the skipped one is left
    assert any("[skipped]" in str(o) for o in [at2.selectbox(key="jump").format_func(i) for i in range(3)])


# ---------------------------------------------------------------------------
# 3. Step 1 lock and amend (append-only)
# ---------------------------------------------------------------------------


def _reveal_9001(at: AppTest) -> None:
    fill_step1(at, labels_for("aj")["9001"])
    at.button(key="save_step1").click().run()
    at.button(key="reveal").click().run()


def test_locked_step1_cannot_be_changed_silently(root, monkeypatch):
    at = start(monkeypatch, "aj")
    _reveal_9001(at)
    before = (root / "coding" / "local" / "aj" / "practice.jsonl").read_bytes()
    assert at.multiselect(key="a_cats").disabled and at.radio(key="o_conf").disabled
    from streamlit.testing.v1.errors import AppTestError

    with pytest.raises(AppTestError, match="disabled"):     # the UI refuses edits
        at.multiselect(key="a_cats").set_value(["cannot_determine"])
    # A tampered client could still push values into session state: force them in,
    # then save Step 2 and navigate. Nothing may reach the blind record.
    at.session_state["a_cats"] = ["cannot_determine"]
    at.session_state["o_conf"] = "low"
    at.run()
    fill_step2(at, labels_for("aj")["9001"])
    at.button(key="save_step2").click().run()
    at.button(key="nav_next").click().run()
    after = (root / "coding" / "local" / "aj" / "practice.jsonl").read_bytes()
    assert after.startswith(before)              # append-only: old bytes untouched
    recs = jsonl(root, "aj")
    assert [r["step"] for r in recs].count("blind") == 1
    assert not any(r["step"] == "amend" for r in recs)
    blind = next(r for r in recs if r["step"] == "blind")
    assert blind["variable_a"]["categories"] == ["fabricated", "misrepresented"]
    assert blind["other"]["coder_confidence"] == "high"
    at.button(key="nav_prev").click().run()
    assert at.multiselect(key="a_cats").value == ["fabricated", "misrepresented"]


def test_amend_flow_creates_amend_record_and_flag(root, monkeypatch):
    at = start(monkeypatch, "aj")
    _reveal_9001(at)
    path = root / "coding" / "local" / "aj" / "practice.jsonl"
    before = path.read_bytes()
    # Untick discards
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low").run()
    at.checkbox(key="amend_mode").uncheck().run()
    assert at.radio(key="o_conf").value == "high" and path.read_bytes() == before
    # No reason -> refused
    at.checkbox(key="amend_mode").check().run()
    at.checkbox(key="o_flag").check()
    at.text_area(key="o_notes").input("synthetic: discuss duty wording").run()
    at.button(key="save_amend").click().run()
    assert any("reason" in e.value for e in at.error) and path.read_bytes() == before
    # With a reason -> new amend record; blind record untouched
    at.checkbox(key="o_flag").check()
    at.text_area(key="o_notes").input("synthetic: discuss duty wording")
    at.text_area(key="amend_reason").input("flag for discussion").run()
    at.button(key="save_amend").click().run()
    assert any("Amendment saved" in s.value for s in at.success)
    data = path.read_bytes()
    assert data.startswith(before)
    recs = jsonl(root, "aj")
    blind = [r for r in recs if r["step"] == "blind"]
    amend = [r for r in recs if r["step"] == "amend"]
    assert len(blind) == 1 and len(amend) == 1
    assert blind[0]["other"]["flag_for_discussion"] is False
    assert amend[0]["other"]["flag_for_discussion"] is True
    assert amend[0]["supersedes"] == blind[0]["record_id"] and amend[0]["amend_reason"] == "flag for discussion"
    assert any("Flagged for discussion: 1" in c.value for c in at.caption)
    assert any("latest amendment" in c.value for c in at.caption)


def test_unsaved_amend_discarded_with_warning_on_navigation(root, monkeypatch):
    at = start(monkeypatch, "aj")
    _reveal_9001(at)
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low").run()
    at.button(key="nav_next").click().run()
    assert any("Unsaved amendment for 9001 was discarded" in w.value for w in at.warning)
    assert not any(r["step"] == "amend" for r in jsonl(root, "aj"))


def test_unsaved_amend_warning_survives_saving_step2(root, monkeypatch):
    at = start(monkeypatch, "aj")
    _reveal_9001(at)
    at.checkbox(key="amend_mode").check().run()
    at.radio(key="o_conf").set_value("low").run()       # amend edit, not saved
    fill_step2(at, labels_for("aj")["9001"])
    at.button(key="save_step2").click().run()
    at.button(key="nav_next").click().run()
    assert any("Unsaved amendment for 9001 was discarded" in w.value for w in at.warning)


# ---------------------------------------------------------------------------
# 4. Export
# ---------------------------------------------------------------------------


def test_export_refused_when_incomplete_lists_ids(root, monkeypatch):
    at = start(monkeypatch, "aj")
    code_decision(at, labels_for("aj")["9001"])
    at.button(key="export").click().run()
    err = "\n".join(e.value for e in at.error)
    assert "Export refused" in err and "9002" in err and "9003" in err and "9001" not in err.split(":")[-1]
    assert not (root / "coding" / "submissions").exists() or \
        not (root / "coding" / "submissions" / "aj_practice.jsonl").exists()


def test_complete_export_loads_downstream(root, monkeypatch):
    code_whole_set(monkeypatch, "aj")
    sub = root / "coding" / "submissions"
    f = sub / "aj_practice.jsonl"
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    assert (sub / "aj_practice.jsonl.sha256").read_text().split()[0] == digest
    meta = json.loads((sub / "aj_practice.export.json").read_text())
    assert meta["forced"] is False and meta["n_complete"] == 3 and meta["sha256"] == digest

    recs_store = CS.load_submission(f)
    recs = AG.load_submission(f)
    assert recs == recs_store
    assert AG.check_submission(recs, "aj", "practice", expected_ids=ORDER) == []
    blind = AG.records_to_table(recs, "blind").set_index("decision_id")
    assert list(blind.index) == ORDER
    assert blind.loc["9001", "b_max_level"] == "support"
    assert blind.loc["9002", "b_max_level"] == "citation"
    assert bool(blind.loc["9003", "a_other"]) and not bool(blind.loc["9003", "a_misrepresented"])
    ch = AG.charlotin_table(recs).set_index("decision_id")
    assert ch.loc["9001", "misrepresented_judgment"] == "reject"
    assert bool(ch.loc["9001", "misrepresented_charlotin_value"]) is True
    assert bool(ch.loc["9002", "false_quote_charlotin_value"]) is True
    for r in recs:
        assert set(r) <= set(S.CodingRecord.__annotations__)
    # Tampering is caught by both loaders.
    f.write_text(f.read_text().replace("synthetic", "SYNTHETIC", 1))
    with pytest.raises(AG.SubmissionError):
        AG.load_submission(f)
    with pytest.raises(CS.StoreError):
        CS.load_submission(f)


def test_two_coders_exports_feed_agreement_and_reconcile(root, monkeypatch):
    from mismatch import reconcile as RC

    code_whole_set(monkeypatch, "benji")
    code_whole_set(monkeypatch, "aj")
    sub = root / "coding" / "submissions"
    ls = AG.load_double_coded_set(sub, ["aj", "benji"], "practice", expected_ids=ORDER)
    dis = AG.build_disagreements(ls.blind["aj"], ls.blind["benji"], name_1="aj", name_2="benji")
    req = dis[dis["resolution_required"].astype(bool)]
    assert ("9002", "b_max_level") in set(zip(req["decision_id"], req["field"])) or \
        any(req["decision_id"].eq("9002"))
    with pytest.raises(RC.UnresolvedDisagreements):
        RC.reconcile("practice", ls.blind["aj"], ls.blind["benji"], ls.charlotin["aj"],
                     ls.charlotin["benji"], None, coder_1="aj", coder_2="benji")
    # Overrule rule on the exported Step-2 judgments: both rejected 9001 misrepresented.
    c1 = ls.charlotin["aj"].set_index("decision_id")
    c2 = ls.charlotin["benji"].set_index("decision_id")
    assert S.overrule(bool(c1.loc["9001", "misrepresented_charlotin_value"]),
                      c1.loc["9001", "misrepresented_judgment"], c2.loc["9001", "misrepresented_judgment"]) is False
    assert S.overrule(True, c1.loc["9002", "false_quote_judgment"], c2.loc["9002", "false_quote_judgment"]) is True


def test_reexport_archives_previous(root, monkeypatch):
    at = code_whole_set(monkeypatch, "aj")
    at.button(key="export").click().run()
    arch = list((root / "coding" / "submissions" / "archive").glob("aj_practice.*"))
    assert len(arch) == 3


# ---------------------------------------------------------------------------
# 5. Blinding
# ---------------------------------------------------------------------------


SENTINELS = (BENJI_SENTINEL, LLM_SENTINEL, RESULTS_SENTINEL, PROCESSED_SENTINEL,
             "SENTINEL_ERROR_PROFILE", "SENTINEL_STRATUM", "SENTINEL_OUTCOME", "SENTINEL_CHARLOTIN_DETAILS")


class ReadSpy:
    """Record every path opened/listed by the app (builtins/io open, Path readers, listings, parquet)."""

    def __init__(self, monkeypatch) -> None:
        import pyarrow.parquet as pq

        self.paths: list[str] = []
        real_open, real_rt, real_rb = builtins.open, Path.read_text, Path.read_bytes
        real_scandir, real_listdir, real_iterdir = os.scandir, os.listdir, Path.iterdir
        real_rp, real_schema = pd.read_parquet, pq.read_schema
        rec = self.paths.append

        def spy_open(file, *a, **k):
            rec(str(file))
            return real_open(file, *a, **k)

        def spy_rt(p, *a, **k):
            rec(str(p))
            return real_rt(p, *a, **k)

        def spy_rb(p, *a, **k):
            rec(str(p))
            return real_rb(p, *a, **k)

        def spy_scandir(p=".", *a, **k):
            rec(str(p))
            return real_scandir(p, *a, **k)

        def spy_listdir(p=".", *a, **k):
            rec(str(p))
            return real_listdir(p, *a, **k)

        def spy_iterdir(p):
            rec(str(p))
            return real_iterdir(p)

        def spy_rp(p, *a, **k):
            rec(str(p))
            return real_rp(p, *a, **k)

        def spy_schema(p, *a, **k):
            rec(str(p))
            return real_schema(p, *a, **k)

        monkeypatch.setattr(builtins, "open", spy_open)
        monkeypatch.setattr(io, "open", spy_open)
        monkeypatch.setattr(Path, "read_text", spy_rt)
        monkeypatch.setattr(Path, "read_bytes", spy_rb)
        monkeypatch.setattr(os, "scandir", spy_scandir)
        monkeypatch.setattr(os, "listdir", spy_listdir)
        monkeypatch.setattr(Path, "iterdir", spy_iterdir)
        monkeypatch.setattr(pd, "read_parquet", spy_rp)
        monkeypatch.setattr(pq, "read_schema", spy_schema)

    def forbidden_hits(self, root: Path, other: str = "benji") -> list[str]:
        bad_prefixes = [str((root / p).resolve()) for p in
                        (f"coding/local/{other}", "llm_runs", "results", "data/processed",
                         f"coding/submissions/{other}_")]
        bad_prefixes += [str((ROOT / p).resolve()) for p in ("llm_runs", "results", "data/processed",
                                                             f"coding/local/{other}")]
        out = []
        for f in self.paths:
            try:
                rf = str(Path(f).resolve())
            except (OSError, ValueError):
                continue
            if any(rf == b or rf.startswith(b.rstrip("_") + os.sep) or (b.endswith("_") and rf.startswith(b))
                   for b in bad_prefixes):
                out.append(f)
        return out


def test_blinding_aj_never_reads_or_shows_benji_or_llm(root, monkeypatch):
    code_whole_set(monkeypatch, "benji")
    assert any(BENJI_SENTINEL in json.dumps(r) for r in jsonl(root, "benji"))
    assert (root / "coding" / "submissions" / "benji_practice.jsonl").exists()

    spy = ReadSpy(monkeypatch)
    at = start(monkeypatch, "aj")
    seen = [all_text(at)]
    labs = labels_for("aj")
    fill_step1(at, labs["9001"])
    seen.append(all_text(at))
    at.button(key="save_step1").click().run()
    seen.append(all_text(at))
    at.button(key="reveal").click().run()
    seen.append(all_text(at))
    fill_step2(at, labs["9001"])
    at.button(key="save_step2").click().run()
    seen.append(all_text(at))
    at.button(key="nav_next").click().run()
    seen.append(all_text(at))
    at.checkbox(key="force_export").check().run()
    at.button(key="export").click().run()
    seen.append(all_text(at))
    at.button(key="nav_prev").click().run()
    at.checkbox(key="amend_mode").check().run()
    seen.append(all_text(at))

    blob = "\n".join(seen)
    for s in SENTINELS:
        assert s not in blob, f"rendered forbidden content {s}"
    assert spy.paths, "spy recorded nothing; the test is not observing reads"
    assert spy.forbidden_hits(root) == []
    # The app's own store never yielded benji's records.
    assert all(r["coder_id"] == "aj" for r in jsonl(root, "aj"))


def test_blinding_query_string_and_env_switch_do_not_change_coder(root, monkeypatch):
    code_whole_set(monkeypatch, "benji", export=False)
    spy = ReadSpy(monkeypatch)
    at = start(monkeypatch, "aj", query={"coder": "benji", "coder_id": "benji", "set": "practice"})
    assert at.session_state["coder_id"] == "aj"
    assert at.multiselect(key="a_cats").value == []          # benji's saved answers not loaded
    monkeypatch.setenv("MISMATCH_CODER", "benji")
    at.query_params["coder"] = "benji"
    at.run()
    assert at.session_state["coder_id"] == "aj"
    assert at.multiselect(key="a_cats").value == []
    assert BENJI_SENTINEL not in all_text(at)
    assert spy.forbidden_hits(root) == []


def test_blinding_data_root_pointed_at_other_coder_dir(root, monkeypatch):
    code_whole_set(monkeypatch, "benji", export=False)
    spy = ReadSpy(monkeypatch)
    monkeypatch.setenv("MISMATCH_DATA_ROOT", str(root / "coding" / "local" / "benji"))
    at = start(monkeypatch, "aj", check=False)
    assert at.error and BENJI_SENTINEL not in all_text(at)
    assert not [p for p in spy.paths if Path(p).name == "practice.jsonl"
                and "benji" in Path(p).resolve().parts]


def test_blinding_store_and_guard_refuse_other_coder_and_llm(root):
    paths = CS.AppPaths.from_config(load_config(), root)
    g = CS.BlindingGuard(paths, "aj", ["aj", "benji"])
    (root / "coding" / "local" / "benji").mkdir(parents=True, exist_ok=True)
    for p in (root / "coding" / "local" / "benji" / "practice.jsonl",
              root / "coding" / "submissions" / "benji_practice.jsonl",
              root / "coding" / "submissions",
              root / "llm_runs" / "qa_decoy_run" / "outputs.jsonl",
              root / "results" / "agreement" / "practice" / "disagreements.csv",
              root / "data" / "processed" / "gold_practice.csv",
              root / "data" / "samples" / ".." / ".." / "llm_runs" / "qa_decoy_run" / "outputs.jsonl"):
        with pytest.raises(CS.BlindingViolation):
            g.check(p)


def test_blinding_symlinked_own_dir_to_other_coder_refused(root, monkeypatch):
    code_whole_set(monkeypatch, "benji", export=False)
    (root / "coding" / "local" / "aj").symlink_to(root / "coding" / "local" / "benji",
                                                   target_is_directory=True)
    spy = ReadSpy(monkeypatch)
    at = start(monkeypatch, "aj", check=False)
    benji_file = str((root / "coding" / "local" / "benji" / "practice.jsonl").resolve())
    assert benji_file not in {str(Path(p).resolve()) for p in spy.paths}
    assert at.exception or at.error


# ---------------------------------------------------------------------------
# 6. Set names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["practice", "pilot20", "validation50", "flagged_review"])
def test_known_fixed_sets_accepted(name):
    assert S.is_known_set(name)
    assert CS.validate_set(name) == name


def test_topup_name_is_known_to_schema():
    assert S.is_known_set("validation_topup1") and S.is_known_set("validation_topup12")


def test_topup_set_accepted_by_store():
    assert CS.validate_set("validation_topup1") == "validation_topup1"


def test_topup_set_launches_in_app(root, monkeypatch):
    shutil.copy(root / "data" / "samples" / "practice.csv", root / "data" / "samples" / "validation_topup1.csv")
    at = start(monkeypatch, "aj", "validation_topup1", check=False)
    assert not at.error, [e.value for e in at.error]
    assert any("Doe v. Example Logistics" in m.value for m in at.markdown)


@pytest.mark.parametrize("bad", ["pilot21", "validation_topup0", "validation_topup", "../benji",
                                 "PRACTICE", "practice ", ""])
def test_unknown_set_names_rejected_clearly(bad):
    assert not S.is_known_set(bad)
    with pytest.raises(CS.StoreError, match="unknown set"):
        CS.validate_set(bad)


def test_unknown_set_name_rejected_in_app(root, monkeypatch):
    at = start(monkeypatch, "aj", "pilot21", check=False)
    msgs = [e.value for e in at.error]
    assert any("Cannot start" in m and "unknown set 'pilot21'" in m and "practice" in m for m in msgs), msgs
    assert not (root / "coding" / "local" / "aj").exists()


# ---------------------------------------------------------------------------
# 7. Keyword highlighting
# ---------------------------------------------------------------------------


def _marked_spans(html_body: str) -> list[str]:
    """Text of each keyword hit (segments of one hit share a data-hit index)."""
    out: dict[int, str] = {}
    for m in re.finditer(r'<mark class="kw" data-hit="(\d+)"[^>]*>(.*?)</mark>', html_body, re.S):
        out[int(m.group(1))] = out.get(int(m.group(1)), "") + m.group(2)
    return [out[k] for k in sorted(out)]


def test_verification_keywords_highlighted(root, monkeypatch):
    at = start(monkeypatch, "aj")
    hits = [h.lower() for h in _marked_spans(at.get("html")[0].proto.body)]
    for kw in ("rule 11", "reasonable inquiry", "read", "confirm"):
        assert kw in hits, (kw, hits)


def test_error_keywords_highlighted(root, monkeypatch):
    at = start(monkeypatch, "aj")
    hits = [h.lower() for h in _marked_spans(at.get("html")[0].proto.body)]
    assert any("does not exist" in h for h in hits), hits


def test_extra_highlight_terms_box(root, monkeypatch):
    at = start(monkeypatch, "aj")
    at.text_input(key="find_terms").input("Gamma v. Delta, sanction").run()
    hits = [h.lower() for h in _marked_spans(at.get("html")[0].proto.body)]
    assert "gamma v. delta" in hits and "sanction" in hits
