"""Tests for mismatch.charlotin on a synthetic CSV (tests/fixtures/charlotin_sample.csv)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from mismatch import charlotin as ch
from mismatch.config import load_config


@pytest.fixture
def cfg():
    # Real project config: column map, item mapping and lawyer roles under test.
    return load_config()


@pytest.fixture
def raw(fixtures_dir):
    return ch.read_snapshot(fixtures_dir / "charlotin_sample.csv")


def test_parse_items_patterns():
    items = ch.parse_items("Fabricated: Case Law | desc one || Misrepresented: Legal Norm | a | b ||False Quotes: Other")
    assert [(i.type, i.subtype) for i in items] == [
        ("Fabricated", "Case Law"), ("Misrepresented", "Legal Norm"), ("False Quotes", "Other")]
    assert items[0].description == "desc one"
    assert items[1].description == "a | b"  # only the first '|' splits
    assert items[2].description == ""
    assert ch.parse_items(None) == [] and ch.parse_items("  ") == []


def test_categorise_and_unmapped():
    m = {"Fabricated: Case Law": "fabricated", "Outdated Advice: Repealed Law": "other"}
    f = ch.categorise(ch.parse_items("Fabricated: Case Law | x || Outdated Advice: Repealed Law"), m)
    assert f == {"fabricated": True, "misrepresented": False, "false_quote": False, "other": True}
    with pytest.raises(ch.UnmappedItemType):
        ch.categorise(ch.parse_items("Invented: Thing | x"), m)


@pytest.mark.parametrize("raw,lawyer,mixed", [
    ("Lawyer", True, False),
    ("Lawyer; Pro Se Litigant", True, True),
    ("Pro Se Litigant; Lawyer", True, True),
    ("Judge; Lawyer", True, True),
    ("Governement Lawyer", True, False),
    ("Prosecutor", True, False),
    ("Paralegal", False, False),
    ("Pro Se Litigant", False, False),
    ("Judge", False, False),
    (None, False, False),
])
def test_party_rule(raw, lawyer, mixed):
    roles = ["Lawyer", "Governement Lawyer", "Prosecutor", "Federal Defender"]
    f = ch.party_flags(raw, roles)
    assert f["is_lawyer"] is lawyer and f["party_mixed"] is mixed


def test_country_flags():
    assert ch.country_flags("USA", "USA") == {"is_us": True, "country_mixed": False}
    assert ch.country_flags("Domestic Arbitration; USA", "USA") == {"is_us": True, "country_mixed": True}
    assert ch.country_flags("Canada", "USA")["is_us"] is False
    assert ch.country_flags("USAF", "USA")["is_us"] is False  # token match, not substring


def test_resolve_source():
    root = "https://www.damiencharlotin.com"
    assert ch.resolve_source("/documents/1/a.pdf", root) == (root + "/documents/1/a.pdf", "charlotin_pdf")
    assert ch.resolve_source("https://x.org/a.PDF", root)[1] == "external_pdf"
    assert ch.resolve_source(root + "/documents/2/b.pdf", root)[1] == "charlotin_pdf"  # absolute Charlotin URL
    assert ch.resolve_source("https://x.org/story", root)[1] == "external_other"
    assert ch.resolve_source(None, root) == (None, "missing")
    assert ch.resolve_source("Jesse Schaefer", root) == (None, "unparseable")


def test_build_rows_and_filters(raw, cfg):
    rows = ch.build_rows(raw, cfg)
    assert len(rows) == 7
    idx = rows.set_index("decision_id")
    r3 = idx.loc["3"]
    assert not r3["date_valid"]                     # malformed date kept, flagged
    assert pd.isna(r3["date"]) and pd.isna(r3["year"])
    assert str(rows["date"].dtype).startswith("datetime64") and str(rows["year"].dtype) == "Int64"
    assert r3["source_url"] == "" and r3["source_kind"] == "missing"
    r1 = idx.loc["1"]
    assert r1["charlotin_fabricated"] and r1["charlotin_misrepresented"] and not r1["charlotin_false_quote"]
    items = json.loads(r1["items_json"])
    assert len(items) == 2 and set(items[0]) == {"type", "subtype", "description", "raw", "category"}
    assert items[0]["category"] == "fabricated" and items[0]["raw"].startswith("Fabricated: Case Law | ")
    assert r1["court_category"] == "federal_trial" and r1["alleged"] == "No"
    frame, att = ch.apply_filters(rows, cfg)
    assert [a["step"] for a in att] == ["1_us", "2_lawyer", "3_court_scope"]
    assert att[0] == {**att[0], "n_in": 7, "n_removed": 1, "n_out": 6}
    # lawyer step removes pro se (3) and paralegal-only (7)
    assert att[1]["n_in"] == 6 and att[1]["n_out"] == 4
    # court scope removes the AAA Tribunal arbitration row (5), D-012
    assert att[2]["n_removed"] == 1 and "non_judicial: 1" in att[2]["reason"]
    assert sorted(frame["decision_id"]) == ["1", "2", "6"]
    assert set(frame.loc[frame.party_mixed, "decision_id"]) == {"2", "6"}
    r6 = frame.set_index("decision_id").loc["6"]
    assert r6["n_items"] == 0 and r6["court_category"] == "bankruptcy"


def test_frame_has_contract_columns(raw, cfg):
    from mismatch.schemas import FRAME_COLUMNS

    rows = ch.build_rows(raw, cfg)
    assert [c for c in FRAME_COLUMNS if c not in rows.columns] == []


def test_court_overrides_applied_and_validated(raw, cfg):
    cfg2 = {**cfg, "court_overrides": {"7": {"court_system": "state", "court_level": "appellate",
                                             "court_category": "state_appellate", "basis": "decision header p.1"}}}
    r7 = ch.build_rows(raw, cfg2).set_index("decision_id").loc["7"]
    assert r7["court_category"] == "state_appellate" and r7["court_rule"] == "override:decision header p.1"
    bad = {**cfg, "court_overrides": {"7": {"court_system": "state", "court_level": "high",
                                            "court_category": "state_appellate", "basis": "x"}}}
    from mismatch.courts import OverrideError
    with pytest.raises(OverrideError):
        ch.build_rows(raw, bad)


def test_attrition_with_text_step(raw, cfg):
    rows = ch.build_rows(raw, cfg)
    frame, att = ch.build_attrition(rows, cfg, None)
    assert list(att["step"]) == ["1_us", "2_lawyer", "3_court_scope", "4_text_retrievable", "4b_english_text",
                                 "5_states_duty"]
    assert "PENDING" in att.iloc[3]["reason"] and pd.isna(att.iloc[3]["n_out"])
    avail = pd.DataFrame({"decision_id": ["1", "2", "6"], "source_kind": ["charlotin_pdf"] * 3,
                          "text_status": ["readable", "not_readable", "pending"],
                          "text_reason": ["readable", "fetch failed: http_error", "pending: not yet fetched"]})
    _, att2 = ch.build_attrition(rows, cfg, avail)
    s4 = att2.iloc[3]
    assert (s4["n_in"], s4["n_removed"], s4["n_out"]) == (3, 2, 1)
    assert s4["reason"].startswith("PROVISIONAL (1 ") and "fetch failed: http_error: 1" in s4["reason"]
    assert att2.iloc[4]["step"] == "4b_english_text" and att2.iloc[4]["n_removed"] == 0
    assert "analysis time" in att2.iloc[5]["reason"]


def test_missing_column_raises(raw, cfg):
    with pytest.raises(ch.SchemaError):
        ch.build_rows(raw.drop(columns=["Source"]), cfg)


def test_unmapped_item_type_in_data_raises(raw, cfg):
    raw.loc[0, "Hallucination Items"] = "Brand New: Type | x"
    with pytest.raises(ch.UnmappedItemType):
        ch.build_rows(raw, cfg)


def test_schema_summary(raw, cfg):
    s = ch.schema_summary(raw, cfg)
    assert s["rows"] == 7
    assert s["item_types"]["type_subtype"]["Fabricated: Case Law"] == 2
    assert s["party_tokens"]["Lawyer"] == 4
    assert "rows: 7" in ch.format_summary(s)


# ------------------------------------------------------------------ fix round 1
# D-013 (CONFIRMED by user): the full mapping, pinned. If config changes, this test must be
# changed deliberately (and docs/design_decisions.md updated).
D013 = {
    "Fabricated: Case Law": "fabricated", "Fabricated: Legal Norm": "fabricated",
    "Fabricated: Doctrinal Work": "fabricated", "Fabricated: Exhibits & Submissions": "other",
    "Fabricated: Other": "other",
    "Misrepresented: Case Law": "misrepresented", "Misrepresented: Legal Norm": "misrepresented",
    "Misrepresented: Doctrinal Work": "misrepresented", "Misrepresented: Exhibits & Submissions": "other",
    "Misrepresented: Other": "other",
    "False Quotes: Case Law": "false_quote", "False Quotes: Legal Norm": "false_quote",
    "False Quotes: Doctrinal Work": "false_quote", "False Quotes: Exhibits & Submissions": "other",
    "False Quotes: Other": "other",
    "Outdated Advice: Overturned Case Law": "other", "Outdated Advice: Repealed Law": "other",
}


def test_d013_mapping_has_exactly_17_strings(cfg):
    assert len(D013) == 17
    assert dict(cfg["charlotin"]["item_category_mapping"]) == D013


@pytest.mark.parametrize("type_string,category", sorted(D013.items()))
def test_d013_mapping_pinned(cfg, type_string, category):
    assert cfg["charlotin"]["item_category_mapping"][type_string] == category
    flags = ch.categorise(ch.parse_items(f"{type_string} | some description"), cfg["charlotin"]["item_category_mapping"])
    assert flags == {k: (k == category) for k in ("fabricated", "misrepresented", "false_quote", "other")}


def test_attrition_non_english_own_row(raw, cfg):
    rows = ch.build_rows(raw, cfg)
    frame, _ = ch.build_attrition(rows, cfg, None)
    ids = list(frame["decision_id"])
    assert len(ids) == 3
    avail = pd.DataFrame({"decision_id": ids, "source_kind": ["charlotin_pdf"] * 3,
                          "text_status": ["readable", "not_readable", "not_readable"],
                          "text_reason": ["readable", ch.NON_ENGLISH_REASON,
                                          "extraction quality_flag=low (chars/page rule only; D-029d)"]})
    _, att = ch.build_attrition(rows, cfg, avail)
    assert list(att["step"]) == ["1_us", "2_lawyer", "3_court_scope", "4_text_retrievable", "4b_english_text",
                                 "5_states_duty"]
    s4, s4b = att.iloc[3], att.iloc[4]
    assert (s4["n_in"], s4["n_removed"], s4["n_out"]) == (3, 1, 2)
    assert "chars/page rule only; D-029d): 1" in s4["reason"] and "likely_non_english" not in s4["reason"]
    assert (s4b["n_in"], s4b["n_removed"], s4b["n_out"]) == (2, 1, 1)
    assert "rules include likely_non_english" in s4b["reason"] and "PROVISIONAL" not in s4b["reason"]
    pend = avail.copy()
    pend.loc[0, ["text_status", "text_reason"]] = ["pending", "pending: not yet fetched"]
    _, att2 = ch.build_attrition(rows, cfg, pend)
    assert att2.iloc[4]["reason"].startswith("PROVISIONAL (1 not yet fetched/extracted). ")


# ------------------------------------------------------------------ script 01 (no network)
def _load01():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("t01_snapshot", Path(__file__).resolve().parents[1]
                                                  / "scripts" / "01_snapshot_charlotin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _snap_cfg(tmp_path, base_cfg):
    return {**base_cfg, "charlotin": {"raw_dir": str(tmp_path / "raw"), "csv_url": "https://slow.example/dl.csv",
                                      "page_url": "https://slow.example/", "licence": "CC BY 4.0", "attribution": "x"}}


def test_s01_meta_filters_sensitive_headers_and_refuses_overwrite(tmp_path, base_cfg, fixtures_dir):
    from test_http import ROBOTS_ALLOW, FakeResp, make_client

    mod = _load01()
    cfg = _snap_cfg(tmp_path, base_cfg)
    body = (fixtures_dir / "charlotin_sample.csv").read_bytes()
    c, sess, _ = make_client(cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW,
                                   "https://slow.example/dl.csv": FakeResp(200, body, {
                                       "Content-Type": "text/csv", "Set-Cookie": "session=abc",
                                       "X-License": "CC BY 4.0"})})
    d = mod.take_snapshot(cfg, "2099-01-01", client=c)
    meta = json.loads((d / "meta.json").read_text())
    assert "Set-Cookie" not in meta["http_headers"] and meta["http_headers"]["X-License"] == "CC BY 4.0"
    assert "session=abc" not in (d / "meta.json").read_text()
    assert meta["sha256"] == ch_sha(body) and (d / "download.csv").read_bytes() == body
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    n = len(sess.calls)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        mod.take_snapshot(cfg, "2099-01-01", client=c)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before and len(sess.calls) == n


def test_s01_refuses_when_only_meta_exists(tmp_path, base_cfg):
    mod = _load01()
    cfg = _snap_cfg(tmp_path, base_cfg)
    d = tmp_path / "raw" / "2099-01-02"
    d.mkdir(parents=True)
    (d / "meta.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        mod.take_snapshot(cfg, "2099-01-02", client=object())   # never reaches the client


def ch_sha(b: bytes) -> str:
    import hashlib

    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ reproducibility audit (m1, m2, m9)
def test_script_02_does_not_read_decision_texts():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "02_build_frame.py").read_text()
    assert "text_dir" not in src and "unmatched_table" not in src and "read_text(" not in src


def test_rel_and_ensure_read_only(tmp_path):
    import stat

    from mismatch.config import PROJECT_ROOT, ensure_read_only, rel

    assert rel(PROJECT_ROOT / "data" / "interim" / "frame.parquet") == "data/interim/frame.parquet"
    assert rel("data/x.csv") == "data/x.csv"
    assert rel(tmp_path / "a.csv") == str(tmp_path / "a.csv")     # outside the repo: unchanged
    f = tmp_path / "raw.csv"
    f.write_bytes(b"abc")
    f.chmod(0o644)
    assert ensure_read_only([f, tmp_path / "missing.csv"]) == [f]
    assert not f.stat().st_mode & stat.S_IWUSR and f.read_bytes() == b"abc"
    assert ensure_read_only([f]) == []
