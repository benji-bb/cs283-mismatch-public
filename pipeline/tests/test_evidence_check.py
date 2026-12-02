"""Tests for mismatch.evidence_check: normalisation, exact / fuzzy / not-found matching."""
from __future__ import annotations

from mismatch import evidence_check as E

TEXT = ("MEMORANDUM ORDER. The Court finds that the case cited as Smith v. Jones does not exist in any "
        "reporter. Counsel’s brief quoted “material” language. Rule 11 required counsel to veri-\n"
        "fy that every cited authority exists and to read each case to confirm that it supports the "
        "proposition for which it is cited. It is so ordered.")


def test_uses_shared_normaliser():
    assert E.NORMALISE_SOURCE == "mismatch.text_extract.normalise"
    assert E.normalise("a“b”  c\n d") == 'a"b" c d'


def test_exact_after_normalisation():
    t = E.NormalisedText(TEXT)
    r = t.find("Counsel's brief quoted \"material\" language.")
    assert r.method == "exact" and r.score == 1.0
    r = t.find("Rule 11 required counsel to verify that every cited authority exists")  # de-hyphenated
    assert r.method == "exact"


def test_ellipsis_segments_must_all_match_in_order():
    t = E.NormalisedText(TEXT)
    assert t.find("Rule 11 required counsel ... to read each case").method == "exact"
    assert t.find("to read each case … Rule 11 required counsel").method != "exact"


def test_fuzzy_long_quote_with_one_changed_word():
    t = E.NormalisedText(TEXT)
    q = ("Rule 11 required counsel to verify that every cited authority exists and to read each case to "
         "confirm that it supports the argument for which it is cited.")  # 'proposition' -> 'argument'
    r = t.find(q, threshold=0.95)
    assert r.method == "fuzzy" and r.score >= 0.95
    assert "proposition" in r.matched_text  # the stored quote is not replaced; matched text is for audit only


def test_short_quote_with_changed_word_is_not_found():
    t = E.NormalisedText(TEXT)
    r = t.find("The Court finds that the case cited as Smith v. Brown does not exist", threshold=0.95)
    assert r.method == "not_found"
    assert t.find("A sentence that the court never wrote at all, anywhere.").method == "not_found"


def test_evidence_items_and_check_labels():
    labels = {
        "variable_a": {"categories": ["fabricated", "misrepresented"],
                       "evidence": {"fabricated": "Smith v. Jones does not exist in any reporter.",
                                    "misrepresented": "", "false_quote": "", "other": ""}},
        "variable_b": {"checks": ["existence"], "evidence": "It is so ordered."},   # exactly 4 tokens: allowed
        "other": {"evidence": {"sanction_type": "", "ai_disclosure_flag": "", "ai_tool_confirmed": "nope quote"}},
    }
    paths = [p for p, _ in E.evidence_items(labels)]
    assert paths == ["variable_a.evidence.fabricated", "variable_a.evidence.misrepresented",
                     "variable_b.evidence", "other.evidence.ai_tool_confirmed"]
    res = E.check_labels(labels, E.NormalisedText(TEXT), 0.95)
    assert res["variable_a.evidence.fabricated"].method == "exact"
    assert res["variable_a.evidence.misrepresented"].method == "not_found"  # empty required quote
    assert res["variable_b.evidence"].method == "exact"
    assert res["other.evidence.ai_tool_confirmed"].method == "too_short"    # 2 tokens < 4 (D-030d)
    assert E.failed_paths(res) == ["variable_a.evidence.misrepresented", "other.evidence.ai_tool_confirmed"]
    none_b = {"variable_a": {"categories": ["cannot_determine"]}, "variable_b": {"checks": ["none_stated"]}}
    assert E.evidence_items(none_b) == []


def test_llm_quotes_with_ellipsis_fail_even_if_segments_exist():
    """D-030d: any ellipsis in LLM evidence fails as `ellipsis` (re-queued), although every
    segment is in the text; the segment matcher itself still exists for audit."""
    t = E.NormalisedText(TEXT)
    for q in ("Rule 11 required counsel ... to read each case", "Rule 11 required counsel … to read each case",
              "Rule 11 required counsel. . . to read each case"):
        r = E.check_quote(q, t, 0.95)
        assert r.method == "ellipsis", q
    assert E.check_quote("Rule 11 required counsel to verify", t, 0.95).method == "exact"
    # the screen can be switched off in config (llm.evidence_reject_ellipsis: false)
    assert E.check_quote("Rule 11 required counsel ... to read each case", t, 0.95,
                         reject_ellipsis=False).method == "exact"
    assert {"ellipsis", "too_short", "not_found"} == set(E.FAILED_METHODS)


def test_too_short_threshold_is_configurable():
    t = E.NormalisedText(TEXT)
    assert E.check_quote("It is ordered", t, 0.95).method == "too_short"        # 3 tokens
    assert E.check_quote("It is so ordered.", t, 0.95).method == "exact"        # 4 tokens
    assert E.check_quote("It is so ordered.", t, 0.95, min_tokens=5).method == "too_short"
    assert E.check_quote("   ", t, 0.95).method == "not_found"
    counts = E.summarise(["exact", "ellipsis", "too_short", "too_short"])
    assert counts["ellipsis"] == 1 and counts["too_short"] == 2


def test_no_fallback_normaliser():
    import inspect
    src = inspect.getsource(E)
    assert "except Exception" not in src and "FALLBACK" not in src
    assert len(E.normaliser_identity()) == 64


def test_court_written_ellipsis_accepted_only_as_one_contiguous_substring():
    """D-033a: a quote with an ellipsis passes only if the whole quote, dots included, is in the text."""
    text = ("The rule requires that counsel . . . read every case cited in the brief before filing. "
            "Nothing more is said.")
    t = E.NormalisedText(text)
    ok = E.check_quote("requires that counsel . . . read every case cited", t, 0.95)
    assert ok.method == "exact" and ". . ." in ok.matched_text
    t2 = E.NormalisedText("The rule requires that counsel... read every case cited. Nothing more.")
    assert E.check_quote("requires that counsel... read every case cited", t2, 0.95).method == "exact"
    # gap-joined segments (each present, not contiguous) are still rejected
    assert E.check_quote("The rule requires that counsel ... Nothing more is said.", t, 0.95).method == "ellipsis"
    # a short quote is too_short even if it contains a court-written ellipsis
    assert E.check_quote("counsel . . . read", t, 0.95).method == "too_short"
