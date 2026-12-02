"""D-046: rulebook clarifications after validation30, and the reconcile changes they needed."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from mismatch import reconcile as R

RULEBOOK = Path(__file__).resolve().parents[1] / "docs" / "rulebook.md"
MARKER = "<!-- END OF SHARED INSTRUMENT"


def _shared_instrument() -> str:
    text = RULEBOOK.read_text(encoding="utf-8")
    assert MARKER in text
    return text.split(MARKER, 1)[0]


def test_clarifications_are_in_the_shared_instrument():
    """The LLM sees only the text above the marker, so every D-046 rule must be there."""
    shared = _shared_instrument()
    for phrase in (
        "AI doesn't matter",                      # general rule 3
        "parenthetical describing another case",  # B-Q5 / general rule 1
        "A heading",                              # code sentences, not headings
        "Near-miss citations",                    # A2 near-miss rule
        "There is no real source for it",         # fake-case quote = A1 only
        "Correct law that doesn't fit the facts", # A-Q4
        "Briefing rules",                         # B-Q2
        "Failure to fix errors after notice",     # B-Q3
        "an affirmative duty to investigate",     # B-Q1
        "ensure / make sure",                     # B-Q7
        "only recommends",                        # B-Q6
        "names the legal propositions",           # B-Q4
        "answer A and B across all of them",      # several criticised lawyers
    ):
        assert phrase in shared, phrase


def test_simple_form_gold_does_not_need_old_form_fields():
    row = {"b_checks": ["existence"], "b_explicitness": None, "b_imposed_or_mentioned": "imposed",
           "b_duty_source": [], "sanction_type": []}
    assert R._gold_consistency(row, simple_form=True) == []
    full = R._gold_consistency(row, simple_form=False)
    assert any("b_explicitness" in p for p in full) and any("sanction_type" in p for p in full)


def test_simple_form_detected_when_no_coder_recorded_a_sanction_type():
    t1 = pd.DataFrame({"sanction_type": [[], ["monetary"]]}, index=["1", "2"])
    t2 = pd.DataFrame({"sanction_type": [[], []]}, index=["1", "2"])
    assert R._simple_form_decision("1", (t1, t2))
    assert not R._simple_form_decision("2", (t1, t2))


def test_s1_override_field_name():
    assert R.S1_OVERRIDE_FIELD == "s1_excluded"


def test_rerunning_agreement_keeps_hand_added_resolution_rows():
    """Rows added by hand (e.g. the s1_excluded override) survive a re-run of scripts/08."""
    from mismatch import agreement as A
    new = pd.DataFrame([{"decision_id": "1", "set": "v", "field": "b_checks", "reason": "blind_disagreement",
                         "resolution_required": True, "resolution": "", "resolution_rationale": ""}])
    existing = pd.DataFrame([
        {"decision_id": "1", "set": "v", "field": "b_checks", "reason": "blind_disagreement",
         "resolution_required": "True", "resolution": "=aj", "resolution_rationale": "rule R1a"},
        {"decision_id": "9", "set": "v", "field": "s1_excluded", "reason": "s1_override",
         "resolution_required": "False", "resolution": "false", "resolution_rationale": "in scope"},
    ])
    out, orphans = A.merge_existing_resolutions(new, existing)
    assert orphans == []
    assert out.set_index("field").loc["b_checks", "resolution"] == "=aj"
    assert out.set_index("field").loc["s1_excluded", "resolution"] == "false"
