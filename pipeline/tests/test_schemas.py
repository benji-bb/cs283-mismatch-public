"""Tests for the shared data contracts in mismatch.schemas."""
import itertools

import pytest

from mismatch import schemas as S


def test_max_b_level_order():
    assert S.max_b_level([]) == "none_stated"
    assert S.max_b_level(["none_stated"]) == "none_stated"
    assert S.max_b_level(["citation", "existence"]) == "citation"
    assert S.max_b_level(["support", "quotation", "existence"]) == "quotation"
    with pytest.raises(ValueError):
        S.max_b_level(["read_it"])


@pytest.mark.parametrize(
    "cats,max_b,expected",
    [
        (["fabricated"], "existence", False),
        (["misrepresented"], "existence", True),
        (["false_quote"], "citation", True),
        (["misrepresented"], "support", False),
        (["false_quote"], "quotation", False),
        (["misrepresented"], "none_stated", None),
    ],
)
def test_is_mismatch(cats, max_b, expected):
    assert S.is_mismatch(cats, max_b) is expected


def test_catch_matrix_quotation_does_not_catch_misrepresentation():
    assert S.is_mismatch_catch_matrix(["misrepresented"], ["quotation"]) is True
    assert S.is_mismatch_catch_matrix(["fabricated"], ["existence"]) is False
    assert S.is_mismatch_catch_matrix(["fabricated"], ["none_stated"]) is None


def test_overrule_truth_table():
    for value, j1, j2 in itertools.product([True, False], S.CHARLOTIN_JUDGMENTS, S.CHARLOTIN_JUDGMENTS):
        expected = (not value) if (j1 == j2 == "reject") else value
        assert S.overrule(value, j1, j2) is expected
    with pytest.raises(ValueError):
        S.overrule(True, "maybe", "accept")


def _valid_step1():
    return {
        "variable_a": {"categories": ["misrepresented"], "evidence": {"misrepresented": "x"}, "other_description": ""},
        "variable_b": {"checks": ["existence"], "max_level": "existence", "explicitness": "explicit",
                       "imposed_or_mentioned": "imposed", "duty_source": ["judge_words"], "evidence": "y"},
        "other": {"sanction_type": ["monetary"], "coder_confidence": "high", "ai_disclosure_flag": False},
    }


def test_validate_step1_ok_and_errors():
    assert S.validate_step1(_valid_step1()) == []
    r = _valid_step1(); r["variable_b"]["checks"] = ["none_stated", "existence"]
    assert any("none_stated" in p for p in S.validate_step1(r))
    r = _valid_step1(); r["variable_a"]["evidence"] = {}
    assert any("evidence missing" in p for p in S.validate_step1(r))
    r = _valid_step1(); r["variable_b"] = {"checks": ["none_stated"], "max_level": "none_stated"}
    assert S.validate_step1(r) == []


def test_validate_step2_requires_rationale_for_reject():
    rec = {"charlotin": {c: {"charlotin_value": True, "judgment": "accept", "rationale": ""} for c in S.CORE_CATEGORIES}}
    assert S.validate_step2(rec) == []
    rec["charlotin"]["fabricated"]["judgment"] = "reject"
    assert S.validate_step2(rec) == ["charlotin.fabricated.rationale required for reject"]


def test_effective_max_b_mentioned_only_rule():
    from mismatch.schemas import effective_max_b

    assert effective_max_b(["citation"], "mentioned") == "none_stated"
    assert effective_max_b(["citation"], "mentioned", mentioned_counts_as_duty=True) == "citation"
    assert effective_max_b(["existence", "support"], "imposed") == "support"
    assert effective_max_b(["none_stated"], None) == "none_stated"
