"""D-045: excluded decisions (rulebook S1) and the full-text LLM input."""
from __future__ import annotations

import pandas as pd

from mismatch import analysis as AN
from mismatch import reconcile as R
from mismatch.config import load_config


def test_project_config_reads_full_text():
    assert load_config()["llm"]["input_mode"] == "fulltext"


def test_excluded_only_when_both_coders_say_so():
    t1 = pd.DataFrame({"notes": ["[not_a_decision] declaration", "[not_a_decision]", ""]}, index=["1", "2", "3"])
    t2 = pd.DataFrame({"notes": ["[not_a_decision]", "", ""]}, index=["1", "2", "3"])
    assert R._excluded_by("1", (t1, t2)) == [True, True]
    assert R._excluded_by("2", (t1, t2)) == [True, False]
    assert not any(R._excluded_by("3", (t1, t2)))


def test_attrition_has_in_scope_step_and_excluded_never_enter_rates():
    settings = AN.AnalysisSettings.from_config(load_config())
    t = pd.DataFrame({"b_max_level": ["support", "none_stated"], "mentioned_only": [False, False],
                      "states_duty": [True, False]})
    att = AN.attrition_table(t, None, settings, n_excluded=3)
    rows = att.set_index("step")
    assert list(att.step) == ["coded", "in_scope", "states_duty"]
    assert int(rows.loc["coded", "n_out"]) == 5
    assert (int(rows.loc["in_scope", "n_removed"]), int(rows.loc["in_scope", "n_out"])) == (3, 2)
    assert int(rows.loc["states_duty", "n_in"]) == 2


def test_a_source_charlotin_takes_variable_a_from_frame_and_b_from_llm():
    """D-048: LLM rows take Variable A from Charlotin's labels, Variable B from the LLM."""
    frame = pd.DataFrame({
        "decision_id": ["1", "2"], "date": ["2025-01-01", "2025-06-01"], "court_raw": ["X", "Y"],
        "court_level": ["trial", "trial"], "court_category": ["f", "f"], "party_mixed": [False, False],
        "charlotin_fabricated": [True, False], "charlotin_misrepresented": [False, True],
        "charlotin_false_quote": [False, False], "charlotin_other": [False, False],
    })
    llm = pd.DataFrame({
        "decision_id": ["1", "2"],
        "a_fabricated": [False, True], "a_misrepresented": [True, False], "a_false_quote": [True, True],
        "a_other": [False, False], "a_cannot_determine": [False, False],
        "b_checks": ['["existence"]', '["none_stated"]'], "b_explicitness": [None, None],
        "b_imposed_or_mentioned": ["imposed", None], "a_fabricated_unresolved": [True, False],
    })
    t = AN.assemble_analysis_table(frame, llm=llm, a_source="charlotin").set_index("decision_id")
    assert (t.loc["1", "a_fabricated"], t.loc["1", "a_misrepresented"], t.loc["1", "a_false_quote"]) == (True, False, False)
    assert (t.loc["2", "a_fabricated"], t.loc["2", "a_misrepresented"]) == (False, True)
    assert t.loc["1", "b_checks"] == '["existence"]' and not t.loc["1", "a_unresolved"]
    t_llm = AN.assemble_analysis_table(frame, llm=llm, a_source="llm").set_index("decision_id")
    assert t_llm.loc["1", "a_misrepresented"] and t_llm.loc["1", "a_unresolved"]


def test_project_config_uses_llm_variable_a():
    assert load_config()["analysis"]["a_source"] == "llm"


def test_project_config_does_not_flag_llm_vs_charlotin_differences():
    """D-050: flagged review only for unresolved evidence and invalid outputs."""
    assert load_config()["llm"]["flag_llm_differs"] is False


def test_keep_readable_drops_texts_removed_by_attrition():
    """D-053: labelled decisions whose text was removed at steps 4/4b leave the analysis."""
    t = pd.DataFrame({"decision_id": ["1", "2", "3"]})
    ts = pd.DataFrame({"decision_id": ["1", "2"], "text_status": ["readable", "not_readable"]})
    kept, dropped = AN.keep_readable(t, ts)
    assert list(kept.decision_id) == ["1", "3"] and dropped == ["2"]
