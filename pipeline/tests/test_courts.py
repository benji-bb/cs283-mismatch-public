"""Tests for mismatch.courts rule-based classification."""
from __future__ import annotations

import pytest

from mismatch.courts import classify


@pytest.mark.parametrize("raw,category,level", [
    ("S.D. New York", "federal_trial", "trial"),
    ("D. Colorado", "federal_trial", "trial"),
    ("N.D Mississippi", "federal_trial", "trial"),
    ("D. Kan.", "federal_trial", "trial"),
    ("D. D.C.", "federal_trial", "trial"),
    ("D. Hawai‘i", "federal_trial", "trial"),
    ("SDNY", "federal_trial", "trial"),
    ("10th Cir. CA", "federal_appellate", "appellate"),
    ("CA 10th Cir.", "federal_appellate", "appellate"),
    ("CA Fifth Circuit", "federal_appellate", "appellate"),
    ("2nd. Cir. CA", "federal_appellate", "appellate"),
    ("Fed. Cir.", "federal_appellate", "appellate"),
    ("D. Colorado (Bankruptcy)", "bankruptcy", "trial"),
    ("8th Cir. CA (Bankruptcy)", "bankruptcy", "appellate"),
    ("CA California (4d)", "state_appellate", "appellate"),
    ("Texas CA", "state_appellate", "appellate"),
    ("App. NY (2d)", "state_appellate", "appellate"),
    ("Hawaii ICA", "state_appellate", "appellate"),
    ("Pa. Super.", "state_appellate", "appellate"),
    ("SC Pennsylvania", "state_appellate", "appellate"),
    ("SC North Dakota", "state_appellate", "appellate"),
    ("SC Hawaiʻi", "state_appellate", "appellate"),
    ("SC New York", "state_trial", "trial"),
    ("Supreme Court, NY", "state_trial", "trial"),
    ("Delaware Ch.", "state_trial", "trial"),
    ("CC Illinois", "state_trial", "trial"),
    ("DC Minnesotta", "state_trial", "trial"),
    ("19th JD, Louisiana", "state_trial", "trial"),
    ("Superior Court of Guam", "state_trial", "trial"),
    ("US Tax Court", "specialty", "unknown"),
    ("Indiana Tax Court", "specialty", "unknown"),
    ("GAO", "specialty", "unknown"),
    ("JAMS", "specialty", "unknown"),
    ("Iowa SC Attorney Disciplinary Board", "specialty", "unknown"),
])
def test_known_patterns(raw, category, level):
    c = classify(raw)
    assert (c.court_category, c.court_level) == (category, level), c


@pytest.mark.parametrize("raw,rule_prefix", [
    ("SC California", "ambiguous:SC"),
    ("California SC", "ambiguous:SC"),
    ("SC Massachussetts", "ambiguous:SC"),
    ("CC Pennsylvania", "ambiguous:CC"),
    ("Massachusetts", "ambiguous:bare_state_name"),
    ("3d Dist", "unmatched"),
    ("C. Pennsylvania", "unmatched"),
    ("", "unmatched"),
    (None, "unmatched"),
    ("Ontario SCJ", "unmatched"),
])
def test_never_guesses(raw, rule_prefix):
    c = classify(raw)
    assert c.court_category == "unknown"
    assert c.court_rule.startswith(rule_prefix)


def test_state_extracted():
    assert classify("CA Florida (4d)").state == "Florida"
    assert classify("SC Massachussetts").state == "Massachusetts"


# ------------------------------------------------------------------ overrides and header hints
from mismatch import courts as _courts  # noqa: E402


@pytest.mark.parametrize("text,system,level", [
    ("SUPERIOR COURT OF THE STATE OF CALIFORNIA\nCOUNTY OF LOS ANGELES", "state", "trial"),
    ("IN THE SUPREME COURT OF THE STATE OF CALIFORNIA", "state", "appellate"),
    ("SUPREME COURT OF THE STATE OF NEW YORK\nCOUNTY OF KINGS", "state", "trial"),
    ("SUPREME COURT OF THE STATE OF NEW YORK\nAPPELLATE DIVISION: SECOND DEPARTMENT", "state", "appellate"),
    ("Superior Court of New Jersey, Appellate Division", "state", "appellate"),
    ("SUPERIOR COURT OF PENNSYLVANIA", "state", "appellate"),
    ("Commonwealth Court of Pennsylvania", "state", "appellate"),
    ("COURT OF COMMON PLEAS OF BUCKS COUNTY", "state", "trial"),
    ("UNITED STATES DISTRICT COURT FOR THE DISTRICT OF KANSAS", "federal", "trial"),
    ("TRIBUNAL DE PRIMERA INSTANCIA SALA SUPERIOR DE SAN JUAN", "territorial", "trial"),
])
def test_header_hint(text, system, level):
    h = _courts.header_hint("Case No. 1\n" + text + "\nORDER")
    assert h is not None and (h["hint_system"], h["hint_level"]) == (system, level)


def test_header_hint_none():
    assert _courts.header_hint("ORDER granting motion. Counsel shall verify citations.") is None


def test_apply_and_validate_override():
    cc = classify("SC California")
    assert cc.court_category == "unknown"
    ov = {"court_system": "state", "court_level": "trial", "court_category": "state_trial", "basis": "decision header p.1"}
    _courts.validate_override("1", ov)
    out = _courts.apply_override(cc, ov)
    assert (out.court_level, out.court_category, out.court_rule) == ("trial", "state_trial", "override:decision header p.1")
    assert out.court_raw == "SC California" and out.state == "California"
    assert _courts.apply_override(cc, None) is cc
    for bad in ({**ov, "basis": ""}, {**ov, "court_system": "galactic"}, {**ov, "court_category": "trial"}):
        with pytest.raises(_courts.OverrideError):
            _courts.validate_override("1", bad)
