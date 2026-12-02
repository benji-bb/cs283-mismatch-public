"""Simple coding form (D-041; docs/rulebook.md) and the 3-level Variable B gate.

Covers: answers -> labels mapping, validation, form <-> record round trip, auto Notes
tags read by reconcile, the store keeping the extra fields, the agreement gate switch,
and the app driving the simple form end to end (on the synthetic app fixture).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))

import coding_helpers as H  # noqa: E402
import synth  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import reconcile as R  # noqa: E402
from mismatch import schemas as S  # noqa: E402
from mismatch.coding_store import normalize_step1  # noqa: E402


def form(**kw) -> dict:
    d = H.empty_simple_form()
    for q in tuple(S.SIMPLE_A_QUESTIONS) + S.SIMPLE_B_QUESTIONS:
        if q in kw:
            d[H.s_q_key(q)] = kw.pop(q)
    d.update(kw)
    return d


# ---------------------------------------------------------------------------
# Mapping and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("answers, excluded, cats, checks", [
    ({}, True, ["cannot_determine"], ["none_stated"]),
    ({"a_fabricated": "no", "a_misrepresented": "no", "a_false_quote": "no", "b_duty": "no"}, False,
     ["cannot_determine"], ["none_stated"]),
    ({"a_fabricated": "yes", "a_false_quote": "yes", "b_duty": "yes", "b_read": "no", "b_quote": "no"}, False,
     ["fabricated", "false_quote"], ["existence"]),
    ({"a_misrepresented": "yes", "b_duty": "yes", "b_read": "yes", "b_quote": "yes"}, False,
     ["misrepresented"], ["existence", "support", "quotation"]),
    ({"a_misrepresented": "yes", "b_duty": "no", "b_read": "yes"}, False, ["misrepresented"], ["none_stated"]),
])
def test_answers_to_labels(answers, excluded, cats, checks):
    assert S.simple_answers_to_labels(answers, excluded) == (cats, checks)


def test_b_level_3_scale():
    assert [S.b_level_3(x) for x in S.VARIABLE_B_LEVELS] == ["none", "check", "check", "read_or_quote", "read_or_quote"]
    with pytest.raises(ValueError):
        S.b_level_3("bogus")


def test_unanswered_and_missing_evidence_are_reported():
    p = S.validate_step1(normalize_step1(H.simple_form_to_step1(form())))
    assert {"answer required: a_fabricated", "answer required: a_misrepresented",
            "answer required: a_false_quote", "answer required: b_duty"} <= set(p)
    f = form(a_fabricated="yes", a_misrepresented="no", a_false_quote="no", b_duty="yes")
    p = S.validate_step1(normalize_step1(H.simple_form_to_step1(f)))
    assert "variable_a.evidence missing for fabricated" in p
    assert "evidence required: b_duty" in p
    assert "answer required: b_read" in p and "answer required: b_quote" in p


def test_complete_simple_record_is_valid_and_fills_usual_fields():
    f = form(a_fabricated="no", a_misrepresented="yes", a_false_quote="no", b_duty="yes", b_read="yes", b_quote="no")
    f[H.a_ev_key("misrepresented")] = "Alpha does not support the proposition"
    f[H.s_bev_key("b_duty")] = "counsel failed to verify the citations"
    f[H.s_bev_key("b_read")] = "counsel must read the cases cited"
    rec = normalize_step1(H.simple_form_to_step1(f))
    assert S.validate_step1(rec) == []
    assert rec["variable_a"]["categories"] == ["misrepresented"]
    assert rec["variable_b"]["checks"] == ["existence", "support"] and rec["variable_b"]["max_level"] == "support"
    assert rec["variable_b"]["imposed_or_mentioned"] == "imposed"
    assert "counsel must read the cases cited" in rec["variable_b"]["evidence"]
    assert rec["other"]["form"] == S.FORM_SIMPLE and rec["other"]["answers"]["b_read"] == "yes"
    # mismatch logic downstream sees a 'read' duty -> not a mismatch
    assert S.is_mismatch(rec["variable_a"]["categories"], rec["variable_b"]["max_level"]) is False


def test_excluded_needs_nothing_else_and_is_tagged():
    rec = normalize_step1(H.simple_form_to_step1(form(**{H.S_EXCLUDED: True, H.S_NOTES: "a lawyer's declaration"})))
    assert S.validate_step1(rec) == []
    assert rec["other"]["notes"] == "[not_a_decision] a lawyer's declaration"
    assert rec["variable_b"]["checks"] == ["none_stated"]


def test_auto_tags_round_trip_and_reach_reconcile():
    f = form(a_fabricated="yes", a_misrepresented="no", a_false_quote="no", b_duty="no",
             **{H.S_DERIVATIVE: True, H.S_NOTES: "appeal of fee award"})
    f[H.a_ev_key("fabricated")] = "no such case exists"
    rec = normalize_step1(H.simple_form_to_step1(f))
    assert rec["other"]["notes"] == "[derivative_decision] [duty_implied_only] appeal of fee award"
    assert R.notes_tags(rec["other"]["notes"]) == {"derivative_decision": True, "duty_implied_only": True}
    back = H.step1_to_simple_form(rec)
    assert back[H.S_NOTES] == "appeal of fee award" and back[H.S_DERIVATIVE] is True
    assert back[H.s_q_key("b_duty")] == "no" and back[H.a_ev_key("fabricated")] == "no such case exists"
    # saving again does not duplicate the tags
    again = normalize_step1(H.simple_form_to_step1(back))
    assert again["other"]["notes"] == rec["other"]["notes"]


def test_full_form_records_still_validate_the_old_way():
    old = synth.step1(cats=["fabricated"], checks=["existence"])
    assert S.validate_step1(old) == []
    assert not H.is_simple(old)


# ---------------------------------------------------------------------------
# Agreement: 3-level gate (D-041)
# ---------------------------------------------------------------------------


def _table(rows):
    return pd.DataFrame([A.step1_to_row(d, body) for d, body in rows])


def test_three_level_gate_merges_existence_and_citation():
    # 5-level disagreement only between existence and citation: 3-level agreement is perfect.
    levels_1 = (["existence"], ["support"], ["none_stated"], ["quotation"]) * 5
    levels_2 = (["citation"], ["quotation"], ["none_stated"], ["support"]) * 5
    r1 = [(f"D{i:02d}", synth.step1(cats=["fabricated"], checks=c)) for i, c in enumerate(levels_1)]
    r2 = [(f"D{i:02d}", synth.step1(cats=["fabricated"], checks=c)) for i, c in enumerate(levels_2)]
    res3 = A.compare_labels(_table(r1), _table(r2), n_boot=50, seed=1,
                            gate_config=A.GateConfig(b_gate_scale="three_level"))
    g3 = res3.gate.set_index("statistic")
    assert g3.loc[A.B3_GATE_ROW, "value"] == pytest.approx(1.0)
    assert g3.loc[A.B3_GATE_ROW, "result"] == "PASS"
    assert "Variable B max level" not in g3.index
    five_1 = [S.max_b_level(c) for c in levels_1]
    five_2 = [S.max_b_level(c) for c in levels_2]
    assert res3.metrics["variable_b_max"]["kappa"] == pytest.approx(cohen_kappa_score(five_1, five_2))
    # Default config keeps the original 5-level gate row.
    res5 = A.compare_labels(_table(r1), _table(r2), n_boot=50, seed=1)
    g5 = res5.gate.set_index("statistic")
    assert g5.loc["Variable B max level", "result"] == "FAIL"
    assert A.B3_GATE_ROW not in g5.index
    assert "variable_b_3level" in res5.confusion


def test_gate_scale_validated_and_read_from_config():
    assert A.GateConfig.from_config({"agreement": {"b_gate_scale": "three_level"}}).b_gate_scale == "three_level"
    with pytest.raises(ValueError):
        A.GateConfig(b_gate_scale="nonsense")


# ---------------------------------------------------------------------------
# App: simple form end to end
# ---------------------------------------------------------------------------


def test_app_simple_form_save_and_resume(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    sys.path.insert(0, str(ROOT / "tests"))
    from test_coding_app import APP, build_data_root, jsonl  # noqa: E402

    root = build_data_root(tmp_path / "root")
    monkeypatch.setenv("MISMATCH_DATA_ROOT", str(root))
    monkeypatch.setenv("MISMATCH_CODER", "aj")
    monkeypatch.setenv("MISMATCH_SET", "practice")
    monkeypatch.delenv("MISMATCH_CONFIG", raising=False)
    monkeypatch.setenv("MISMATCH_FORM", "simple_v1")

    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    keys = {w.key for w in at.radio}
    assert {"s_a_fabricated", "s_a_misrepresented", "s_a_false_quote", "s_b_duty"} <= keys
    assert "a_cats" not in {w.key for w in at.multiselect}          # old form not shown
    assert "s_b_read" not in keys                                    # B2/B3 only after B1 = yes

    at.radio(key="s_a_fabricated").set_value("yes").run()
    at.text_area(key="a_ev_fabricated").input("the case does not exist")
    at.radio(key="s_a_misrepresented").set_value("no")
    at.radio(key="s_a_false_quote").set_value("no")
    at.radio(key="s_b_duty").set_value("yes").run()
    at.text_area(key="s_ev_b_duty").input("counsel was obligated to read each case cited")
    at.radio(key="s_b_read").set_value("yes").run()
    at.text_area(key="s_ev_b_read").input("counsel was obligated to read each case cited")
    at.radio(key="s_b_quote").set_value("no").run()
    assert "Derived duty level: **read**" in "\n".join(m.value for m in at.markdown)
    at.button(key="save_step1").click().run()
    assert not at.exception, at.exception

    rec = jsonl(root)[-1]
    assert rec["complete"] is True, rec
    assert rec["other"]["form"] == "simple_v1"
    assert rec["variable_a"]["categories"] == ["fabricated"]
    assert rec["variable_b"]["max_level"] == "support"
    assert rec["codebook_version"]                                   # recorded from config

    at2 = AppTest.from_file(str(APP), default_timeout=60)
    at2.run()
    assert at2.radio(key="s_b_read").value == "yes"
    assert at2.text_area(key="a_ev_fabricated").value == "the case does not exist"
    assert "reveal" in {b.key for b in at2.button}
