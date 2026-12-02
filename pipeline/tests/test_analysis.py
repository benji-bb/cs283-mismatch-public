"""Tests for mismatch.analysis and scripts/14 (spec 8). All data are synthetic."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mismatch import analysis as AN
from mismatch import schemas as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
from test_agreement import _load_script, write_cfg  # noqa: E402

SET = AN.AnalysisSettings()


def synthetic_table(n: int = 300, seed: int = 0, slope: float = 0.08) -> pd.DataFrame:
    """Synthetic analysis table with a known positive time trend in mismatch."""
    rng = np.random.default_rng(seed)
    q0 = pd.Period("2023Q1", "Q")
    rows = []
    courts = ["S.D. New York", "C.D. California", "SC New York", "N.D. Texas", "5th Cir."]
    for i in range(n):
        # more decisions later in the period, like the real frame
        t = int(min(15, np.floor(16 * rng.random() ** 0.4)))
        q = q0 + t
        date = q.start_time + pd.Timedelta(days=int(rng.integers(0, 80)))
        level = "appellate" if rng.random() < 0.25 else "trial"
        cats = {c: False for c in S.VARIABLE_A_OPTIONS}
        cats["fabricated"] = rng.random() < 0.8
        p_sup = 1 / (1 + np.exp(-(-1.0 + slope * t)))
        cats["misrepresented"] = rng.random() < p_sup
        cats["false_quote"] = rng.random() < 0.2
        if not any(cats.values()):
            cats["cannot_determine"] = True
        checks = rng.choice(["none_stated", "existence", "citation", "support", "quotation", "existence+support"],
                            p=[0.25, 0.3, 0.15, 0.15, 0.05, 0.1]).split("+")
        none = checks == ["none_stated"]
        rows.append({
            "decision_id": f"X{i:04d}", "source": "gold" if i < 60 else "llm", "date": date,
            "court_raw": courts[i % len(courts)], "court_level": level, "court_category": f"federal_{level}",
            "party_mixed": i % 37 == 0,
            **{f"a_{c}": v for c, v in cats.items()},
            "b_checks": json.dumps(checks), "b_max_level": S.max_b_level(checks),
            "b_explicitness": None if none else ("explicit" if rng.random() < 0.7 else "inferred"),
            "b_imposed_or_mentioned": None if none else ("imposed" if rng.random() < 0.95 else "mentioned"),
        })
    return pd.DataFrame(rows)


# --- Wilson ------------------------------------------------------------------


def test_wilson_known_values():
    lo, hi = AN.wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = AN.wilson_ci(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(3.8415 / 23.8415, abs=1e-4)  # 0.1611
    lo, hi = AN.wilson_ci(81, 263)  # Wilson 1927-style check computed by hand: centre (81+1.92)/266.84
    z = 1.959963984540054
    centre = (81 + z * z / 2) / (263 + z * z)
    half = z * np.sqrt(81 * 182 / 263 + z * z / 4) / (263 + z * z)
    assert lo == pytest.approx(centre - half, abs=1e-9) and hi == pytest.approx(centre + half, abs=1e-9)
    assert all(np.isnan(AN.wilson_ci(0, 0)))


# --- period merging ------------------------------------------------------------


def test_period_bins_merge_rule():
    P = lambda s: pd.Period(s, "Q")  # noqa: E731
    counts = {P("2023Q3"): 2, P("2024Q1"): 25, P("2024Q2"): 5, P("2025Q1"): 30, P("2025Q2"): 40,
              P("2025Q3"): 19, P("2025Q4"): 50, P("2026Q1"): 20, P("2026Q2"): 20}
    b = AN.period_bins(counts, "2023-01-01", "2026-12-31", 20)
    assert b[P("2023Q3")] == "2023H2" and b[P("2023Q1")] == "2023H1"
    assert b[P("2024Q1")] == b[P("2024Q2")] == "2024H1"      # partner under 20 -> whole half merged
    assert b[P("2025Q1")] == "2025Q1" and b[P("2025Q2")] == "2025Q2"
    assert b[P("2025Q3")] == b[P("2025Q4")] == "2025H2"      # 19 < 20
    assert b[P("2026Q1")] == "2026Q1" and b[P("2026Q2")] == "2026Q2"  # exactly 20 is kept
    assert len(b) == 16


def test_trend_table_flags_low_n():
    t = AN.prepare_table(synthetic_table(300), SET)
    tr = AN.trend_table(t, SET)
    assert tr["n"].sum() == int((t.states_duty & t.t.notna()).sum())
    assert (tr.loc[tr["n"] < 20, "low_n"]).all()
    assert any(p.endswith("H1") or p.endswith("H2") for p in tr["period"])  # early periods are sparse
    assert ((tr.share_mismatch >= 0) & (tr.share_mismatch <= 1)).all()


# --- definitions -------------------------------------------------------------------


def test_effective_b_rules():
    row = {"b_checks": ["existence", "support"], "b_imposed_or_mentioned": "mentioned", "b_explicitness": "explicit"}
    assert AN.effective_b(row, mentioned_counts=False, strict=False) == ("none_stated", [])
    assert AN.effective_b(row, mentioned_counts=True, strict=False) == ("support", ["existence", "support"])
    row2 = {"b_checks": ["citation"], "b_imposed_or_mentioned": "imposed", "b_explicitness": "inferred"}
    assert AN.effective_b(row2, False, strict=True)[0] == "none_stated"
    assert AN.effective_b(row2, False, strict=False)[0] == "citation"
    assert AN.effective_b({"b_checks": ["none_stated"]}, True, False) == ("none_stated", [])


def test_main_and_restricted_rates_hand_check():
    base = synthetic_table(6, seed=1).iloc[:0]
    rows = []
    spec = [  # (misrep, checks) all fabricated
        (True, ["existence"]),    # mismatch
        (True, ["support"]),      # match
        (False, ["citation"]),    # no support error -> not mismatch
        (True, ["none_stated"]),  # excluded from main
        (False, ["quotation"]),
    ]
    for i, (mis, chk) in enumerate(spec):
        rows.append({"decision_id": f"H{i}", "source": "gold", "date": "2025-05-01", "court_raw": "X",
                     "court_level": "trial", "court_category": "federal_trial", "party_mixed": False,
                     "a_fabricated": True, "a_misrepresented": mis, "a_false_quote": False, "a_other": False,
                     "a_cannot_determine": False, "b_checks": json.dumps(chk), "b_max_level": S.max_b_level(chk),
                     "b_explicitness": None if chk == ["none_stated"] else "explicit",
                     "b_imposed_or_mentioned": None if chk == ["none_stated"] else "imposed"})
    res = AN.run_analysis(pd.concat([base, pd.DataFrame(rows)]), SET, stretch=True)
    assert (res.main["k"], res.main["n"]) == (1, 4)
    assert (res.restricted["k"], res.restricted["n"]) == (1, 2)
    rb = res.robustness.set_index("variant")
    assert (rb.loc["stretch: none_stated as mismatch", "k"], rb.loc["stretch: none_stated as mismatch", "n"]) == (2, 5)
    # catch-matrix: fabricated always caught; misrep caught only by support -> H0 mismatch; H1 match; H2/H4 match
    assert rb.loc["stretch: catch-matrix", "k"] == 1
    att = res.attrition.set_index("step")
    assert att.loc["states_duty", "n_in"] == 5 and att.loc["states_duty", "n_out"] == 4
    ct = res.crosstab.set_index("error_category")
    assert ct.loc["misrepresented", "existence"] == 1 and ct.loc["all decisions", "total"] == 5


# --- regression ----------------------------------------------------------------------


def test_logit_recovers_positive_trend():
    t = AN.prepare_table(synthetic_table(1500, seed=4, slope=0.15), SET)
    r = AN.logit_trend(t, SET)
    assert r["status"] == "ok", r["message"]
    coef = {c["term"]: c for c in r["coefficients"]}
    assert "C(court_level_ctl" in r["formula"]
    assert coef["t"]["coef"] > 0 and coef["t"]["ci_low"] < coef["t"]["coef"] < coef["t"]["ci_high"]
    assert r["n"] == int(t.states_duty.sum())


def test_logit_not_estimable_is_graceful():
    t = AN.prepare_table(synthetic_table(80, seed=2), SET)
    t0 = t.assign(mismatch=False)  # no events
    r = AN.logit_trend(t0, SET)
    assert r["status"] == "not_estimable" and "events=0" in r["message"]
    # perfect separation on time: mismatch iff t >= 10
    t1 = t.assign(mismatch=t["t"] >= 10)
    r1 = AN.logit_trend(t1, SET)
    assert r1["status"] == "not_estimable"
    assert "not estimable" in r1["message"]


# --- assembling and end to end -------------------------------------------------------


def test_assemble_precedence():
    frame = pd.DataFrame({"decision_id": ["A", "B", "C"], "date": ["2025-01-01"] * 3, "court_raw": ["X"] * 3,
                          "court_level": ["trial"] * 3, "court_category": ["federal_trial"] * 3, "party_mixed": [False] * 3})
    lab = lambda d, mis, chk: {"decision_id": d, "a_fabricated": True, "a_misrepresented": mis, "a_false_quote": False,  # noqa: E731
                               "a_other": False, "a_cannot_determine": False, "b_checks": json.dumps(chk),
                               "b_max_level": S.max_b_level(chk), "b_explicitness": "explicit", "b_imposed_or_mentioned": "imposed"}
    gold = pd.DataFrame([lab("A", True, ["support"])])
    llm = pd.DataFrame([lab("A", False, ["existence"]), lab("B", False, ["existence"]), lab("C", False, ["citation"])])
    flagged = pd.DataFrame([{**lab("B", True, ["existence"]), "b_checks": None}])  # A-only flagged gold
    t = AN.assemble_analysis_table(frame, [gold], llm=llm, flagged=flagged).set_index("decision_id")
    assert t.loc["A", "source"] == "gold" and json.loads(t.loc["A", "b_checks"]) == ["support"]
    assert t.loc["B", "source"] == "flagged_review" and bool(t.loc["B", "a_misrepresented"]) is True
    assert json.loads(t.loc["B", "b_checks"]) == ["existence"]  # B from LLM
    assert t.loc["C", "source"] == "llm"
    with pytest.raises(ValueError, match="more than one gold set"):
        AN.assemble_analysis_table(frame, [gold, gold])


def test_run_analysis_end_to_end_and_outputs(tmp_path):
    prior = pd.DataFrame([{"step": "1_us", "rule": "r", "n_in": 1000, "n_removed": 500, "n_out": 500, "reason": "x"}])
    res = AN.run_analysis(synthetic_table(300, seed=3), SET, prior_attrition=prior, stretch=True)
    assert res.main["n"] > 0 and 0 <= res.main["rate"] <= 1
    assert list(res.attrition.step) == ["1_us", "coded", "in_scope", "states_duty"]
    variants = set(res.robustness.variant)
    for v in ("main", "restricted", "hand-coded only", "trial courts", "appellate courts", "courts present throughout",
              "stretch: none_stated as mismatch", "stretch: strict (explicit duties only)", "stretch: catch-matrix",
              "stretch: mixed-party rows excluded"):
        assert v in variants
    assert {r["model"] for r in res.regression} == {"main", "hand-coded only", "courts present throughout"}
    paths = AN.write_outputs(res, tmp_path, SET, stretch=True)
    names = {p.name for p in paths}
    assert {"summary.md", "attrition.csv", "crosstab.csv", "trend.csv", "regression.csv", "robustness.csv",
            "trend.png", "crosstab.png", "rates.png", "rates.csv"} <= names
    for png in ("trend", "crosstab", "rates"):
        assert (tmp_path / "figures" / f"{png}.png").exists() and (tmp_path / "figures" / f"{png}.csv").exists()
    summary = (tmp_path / "summary.md").read_text()
    assert "n = " in summary and "Wilson" in summary


def test_run_analysis_rejects_bad_table():
    t = synthetic_table(10).drop(columns=["court_level"])
    with pytest.raises(ValueError, match="missing columns"):
        AN.run_analysis(t, SET)
    t2 = synthetic_table(10).assign(source="human")
    with pytest.raises(ValueError, match="unknown source"):
        AN.run_analysis(t2, SET)


def test_script_14_end_to_end(tmp_path, monkeypatch):
    mod = _load_script("14_analysis.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    tp = tmp_path / "table.parquet"
    synthetic_table(200, seed=9).to_parquet(tp, index=False)
    assert mod.main(["--table", str(tp), "--stretch", "--config", str(cfgp)]) == 0
    assert (tmp_path / "analysis" / "summary.md").exists()
    # without gold or LLM labels the script refuses clearly
    pd.DataFrame({"decision_id": ["A"]}).to_parquet(tmp_path / "frame.parquet")
    assert mod.main(["--config", str(cfgp)]) == 1


# --- fix round 1 ----------------------------------------------------------------


def _one_row_table():
    return pd.DataFrame([{"decision_id": "1", "source": "gold", "date": "2025-03-01", "court_raw": "X",
                          "court_level": "trial", "court_category": "federal_trial", "party_mixed": False,
                          "a_fabricated": True, "a_misrepresented": True, "a_false_quote": False, "a_other": False,
                          "a_cannot_determine": False, "b_checks": '["existence"]', "b_max_level": "existence",
                          "b_explicitness": "explicit", "b_imposed_or_mentioned": "imposed"}])


def test_attrition_drops_placeholder_and_fills_states_duty(tmp_path):
    prior = pd.DataFrame([
        {"step": "1_us", "rule": "r", "n_in": 100, "n_removed": 40, "n_out": 60, "reason": "x"},
        {"step": "4_text_retrievable", "rule": "r", "n_in": 60, "n_removed": 10, "n_out": 50, "reason": "y"},
        {"step": "5_states_duty", "rule": "Variable B max level != none_stated", "n_in": None, "n_removed": None,
         "n_out": None, "reason": "not applied here: requires coding; applied and reported at analysis time (scripts/14)"},
    ])
    p = tmp_path / "attrition.csv"
    prior.to_csv(p, index=False)
    res = AN.run_analysis(_one_row_table(), SET, prior_attrition=pd.read_csv(p))
    att = res.attrition
    assert list(att.step) == ["1_us", "4_text_retrievable", "coded", "in_scope", "states_duty"]
    coded = att.set_index("step").loc["coded"]
    assert (coded.n_in, coded.n_out) == (50, 1)
    sd = att.set_index("step").loc["states_duty"]
    assert (sd.n_in, sd.n_out) == (1, 1)


def test_resolve_gold_sets_globs(tmp_path):
    for n in ("validation50", "validation30", "validation_topup1", "validation_topup2", "pilot20", "flagged_review"):
        pd.DataFrame({"decision_id": [n]}).to_parquet(tmp_path / f"gold_{n}.parquet")
    found, notes = AN.resolve_gold_sets(tmp_path)          # code default (D-042: validation30 + top-ups; not pilot20)
    assert [n for n, _ in found] == ["validation30", "validation_topup1", "validation_topup2"]
    assert notes == []
    found, notes = AN.resolve_gold_sets(tmp_path, ["validation50", "practice", "validation_topup9*", "*"])
    names = [n for n, _ in found]
    assert "flagged_review" not in names and "pilot20" in names
    assert any("gold_practice.parquet not found" in x for x in notes)


def test_script_14_includes_topup_gold_as_gold(tmp_path, monkeypatch):
    import yaml
    mod = _load_script("14_analysis.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    cfg = yaml.safe_load(cfgp.read_text())
    del cfg["analysis"]["gold_sets"]                         # use the code default (D-042: validation30 + top-ups)
    cfgp.write_text(yaml.safe_dump(cfg))
    tab = synthetic_table(30, seed=1)
    frame = tab[["decision_id", "date", "court_raw", "court_level", "court_category", "party_mixed"]].copy()
    frame["alleged"] = ["Yes" if i == 0 else "No" for i in range(len(frame))]
    frame.to_parquet(tmp_path / "frame.parquet", index=False)
    (tmp_path / "processed").mkdir(exist_ok=True)
    gcols = [c for c in AN.ANALYSIS_COLUMNS if c.startswith(("a_", "b_"))]
    tab.iloc[:20][["decision_id", *gcols]].to_parquet(tmp_path / "processed" / "gold_validation30.parquet", index=False)
    tab.iloc[20:][["decision_id", *gcols]].to_parquet(tmp_path / "processed" / "gold_validation_topup1.parquet", index=False)
    assert mod.main(["--config", str(cfgp)]) == 0
    res = json.loads((tmp_path / "analysis" / "results.json").read_text())
    assert res["n_by_source"]["gold"] == 30
    rob = pd.read_csv(tmp_path / "analysis" / "robustness.csv").set_index("variant")
    assert "Charlotin 'Alleged' rows excluded" in rob.index
    assert "not available" not in str(rob.loc["Charlotin 'Alleged' rows excluded", "note"])


def test_alleged_variant_not_available_without_flag():
    res = AN.run_analysis(synthetic_table(60, seed=2), SET)
    row = res.robustness.set_index("variant").loc["Charlotin 'Alleged' rows excluded"]
    assert row["n"] == 0 and row["note"] == "not available: frame lacks Alleged flag"


def test_alleged_variant_excludes_alleged_rows():
    t = synthetic_table(80, seed=5)
    t["alleged"] = ["Yes" if i % 10 == 0 else "No" for i in range(len(t))]
    res = AN.run_analysis(t, SET)
    p = AN.prepare_table(t, SET)
    duty = p[p.states_duty]
    keep = duty[duty.alleged != "Yes"]
    row = res.robustness.set_index("variant").loc["Charlotin 'Alleged' rows excluded"]
    assert (row["n"], row["k"]) == (len(keep), int(keep.mismatch.sum()))


def test_none_stated_as_mismatch_restricted_variant():
    t = synthetic_table(120, seed=6)
    res = AN.run_analysis(t, SET, stretch=True)
    p = AN.prepare_table(t, SET)
    sub = p[p.support_error]
    exp_k = int((sub.mismatch | ~sub.states_duty).sum())
    row = res.robustness.set_index("variant").loc["stretch: none_stated as mismatch, restricted"]
    assert (row["n"], row["k"]) == (len(sub), exp_k)


def test_regression_reference_is_trial():
    t = AN.prepare_table(synthetic_table(1500, seed=4, slope=0.15), SET)
    r = AN.logit_trend(t, SET)
    assert "reference='trial'" in r["formula"] and r["reference_court_level"] == "trial"
    assert not r["court_control_dropped"]
    # appellate made the majority: reference stays trial
    t2 = t.assign(court_level_ctl=np.where(t.court_level_ctl == "trial", "appellate", "trial"))
    r2 = AN.logit_trend(t2, SET)
    assert "reference='trial'" in r2["formula"]


def test_regression_falls_back_when_court_level_separates(tmp_path):
    t = AN.prepare_table(synthetic_table(800, seed=8, slope=0.15), SET)
    # appellate decisions never mismatch -> court-level model separates; trial keeps both outcomes
    t = t.assign(mismatch=t["mismatch"] & (t["court_level_ctl"] == "trial"))
    r = AN.logit_trend(t, SET)
    assert r["status"] == "ok" and r["formula"] == "y ~ t"
    assert r["court_control_dropped"] is True and r["court_control_drop_reason"]
    assert "not estimable" in r["message"]
    res = AN.AnalysisResult(attrition=pd.DataFrame(columns=["step"]), main=AN.rate_row("main", [True, False]),
                            restricted=AN.rate_row("r", []), crosstab=pd.DataFrame(), trend=pd.DataFrame(),
                            regression=[r], robustness=pd.DataFrame(columns=["variant", "definition", "rate", "ci_low",
                                                                             "ci_high", "k", "n", "note"]),
                            trend_present=pd.DataFrame(), n_by_source={"gold": 2})
    md = AN.render_summary(res, SET, stretch=False)
    assert "WARNING: court-level control dropped" in md.split("## Attrition")[0]


def test_single_court_level_flags_control_dropped():
    t = AN.prepare_table(synthetic_table(600, seed=3, slope=0.15), SET).assign(court_level_ctl="trial")
    r = AN.logit_trend(t, SET)
    assert r["status"] == "ok" and r["court_control_dropped"] and "only one court level" in r["court_control_drop_reason"]


def test_summary_documents_quarter_merging(tmp_path):
    res = AN.run_analysis(synthetic_table(200, seed=3), SET)
    md = AN.render_summary(res, SET, stretch=False)
    assert "D-028b" in md and "BOTH quarters" in md
    assert "D-028b" in AN.period_bins.__doc__


# --- fix round 2 ----------------------------------------------------------------


def test_attrition_counts_are_ints_and_never_negative():
    prior = pd.DataFrame([{"step": "4_text_retrievable", "rule": "r", "n_in": 60.0, "n_removed": 59.0, "n_out": 1.0,
                           "reason": "PROVISIONAL"}])
    t = synthetic_table(5, seed=1)
    att = AN.run_analysis(t, SET, prior_attrition=prior).attrition.set_index("step")
    assert str(att["n_out"].dtype) == "Int64"
    assert att.loc["4_text_retrievable", "n_out"] == 1
    assert pd.isna(att.loc["coded", "n_removed"]) and "provisional" in att.loc["coded", "reason"]
    assert (att["n_removed"].dropna() >= 0).all()
    md = AN.md_table(att.reset_index())
    assert "60.0" not in md and "<NA>" not in md


def test_summary_states_each_models_reference_level():
    t = synthetic_table(1500, seed=4, slope=0.15)
    res = AN.run_analysis(t, SET)
    md = AN.render_summary(res, SET, stretch=False)
    assert "(reference court level: `trial`)" in md
    no_trial = t.assign(court_level=np.where(t.court_level == "trial", "unknown", t.court_level))
    md2 = AN.render_summary(AN.run_analysis(no_trial, SET), SET, stretch=False)
    assert "(reference court level: `unknown`)" in md2 or "(reference court level: `appellate`)" in md2
    assert "absent from the data" in md2


def test_mentioned_duties_raw_b_robustness_row():
    t = synthetic_table(200, seed=7)
    res = AN.run_analysis(t, SET)
    p = AN.prepare_table(t, SET)
    raw = p[p.b_max_level != "none_stated"]
    exp_k = sum(bool(S.is_mismatch(c, m)) for c, m in zip(raw.cats, raw.b_max_level))
    row = res.robustness.set_index("variant").loc["mentioned duties count as duties (raw B)"]
    assert (row["n"], row["k"]) == (len(raw), exp_k)
    assert row["n"] >= res.main["n"]


# --- round 3: unresolved LLM evidence (D-030c) and llm_labels_path -------------------


def _frame_and_labels(n=40, seed=3):
    tab = synthetic_table(n, seed=seed)
    frame = tab[["decision_id", "date", "court_raw", "court_level", "court_category", "party_mixed"]].copy()
    gcols = [c for c in AN.ANALYSIS_COLUMNS if c.startswith(("a_", "b_"))]
    return tab, frame, gcols


def test_assemble_carries_unresolved_flags():
    tab, frame, gcols = _frame_and_labels()
    gold = tab.iloc[:10][["decision_id", *gcols]]
    llm = tab.iloc[5:][["decision_id", *gcols]].copy()     # overlaps gold for 5 decisions
    llm["b_unresolved"] = [i % 4 == 0 for i in range(len(llm))]
    llm["a_misrepresented_unresolved"] = [i == 7 for i in range(len(llm))]
    for c in ("a_fabricated_unresolved", "a_false_quote_unresolved", "a_other_unresolved"):
        llm[c] = False
    out = AN.assemble_analysis_table(frame, [gold], llm=llm).set_index("decision_id")
    assert {"b_unresolved", "a_unresolved"} <= set(out.columns)
    g = out[out.source == "gold"]
    assert not g.b_unresolved.any() and not g.a_unresolved.any()       # gold overrides the LLM's flags
    l = out[out.source == "llm"]
    exp = llm.set_index("decision_id").loc[l.index]
    assert (l.b_unresolved == exp.b_unresolved).all()
    assert int(l.a_unresolved.sum()) == 1
    # LLM table without the flags (older runs): all False
    out2 = AN.assemble_analysis_table(frame, [gold], llm=tab.iloc[10:][["decision_id", *gcols]])
    assert not out2.b_unresolved.any()


def test_unresolved_b_robustness_row_and_a_warning():
    t = synthetic_table(200, seed=5)
    t["b_unresolved"] = [(src == "llm" and i % 5 == 0) for i, src in enumerate(t.source)]
    t["a_unresolved"] = [(src == "llm" and i in (100, 101)) for i, src in enumerate(t.source)]
    res = AN.run_analysis(t, SET)
    p = AN.prepare_table(t, SET)
    duty = p[p.states_duty]
    keep = duty[~(duty.b_unresolved & (duty.source != "gold"))]
    row = res.robustness.set_index("variant").loc["excluding LLM labels with unresolved Variable B evidence"]
    assert (row["n"], row["k"]) == (len(keep), int(keep.mismatch.sum()))
    md = AN.render_summary(res, SET, stretch=False)
    assert "FLAGGED REVIEW INCOMPLETE: 2 LLM-labelled decision(s)" in md.split("## Attrition")[0]
    # without flags: row equals main, no warning
    res0 = AN.run_analysis(synthetic_table(200, seed=5), SET)
    r0 = res0.robustness.set_index("variant").loc["excluding LLM labels with unresolved Variable B evidence"]
    assert r0["n"] == res0.main["n"]
    assert "FLAGGED REVIEW INCOMPLETE" not in AN.render_summary(res0, SET, stretch=False)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_script_14_null_llm_labels_path_means_none_yet(tmp_path, monkeypatch, capsys, value):
    import yaml
    mod = _load_script("14_analysis.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    cfg = yaml.safe_load(cfgp.read_text())
    cfg["analysis"]["llm_labels_path"] = value
    cfgp.write_text(yaml.safe_dump(cfg))
    tab, frame, gcols = _frame_and_labels(20)
    frame.to_parquet(tmp_path / "frame.parquet", index=False)
    (tmp_path / "processed").mkdir(exist_ok=True)
    tab[["decision_id", *gcols]].to_parquet(tmp_path / "processed" / "gold_validation30.parquet", index=False)
    assert mod.main(["--config", str(cfgp)]) == 0
    assert "llm_labels_path is not set" in capsys.readouterr().err
    res = json.loads((tmp_path / "analysis" / "results.json").read_text())
    assert res["n_by_source"] == {"gold": 20, "llm": 0, "flagged_review": 0}
    # still refuses clearly when there is nothing at all
    (tmp_path / "processed" / "gold_validation30.parquet").unlink()
    assert mod.main(["--config", str(cfgp)]) == 1


def test_script_14_reads_llm_labels_from_configured_path(tmp_path, monkeypatch):
    import yaml
    mod = _load_script("14_analysis.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    tab, frame, gcols = _frame_and_labels(20)
    frame.to_parquet(tmp_path / "frame.parquet", index=False)
    lp = tmp_path / "llm_runs" / "FULL1" / "llm_labels.parquet"
    lp.parent.mkdir(parents=True)
    llm = tab[["decision_id", *gcols]].assign(b_unresolved=False)
    llm.to_parquet(lp, index=False)
    cfg = yaml.safe_load(cfgp.read_text())
    cfg["analysis"]["llm_labels_path"] = str(lp)
    cfgp.write_text(yaml.safe_dump(cfg))
    assert mod.main(["--config", str(cfgp)]) == 0
    res = json.loads((tmp_path / "analysis" / "results.json").read_text())
    assert res["n_by_source"]["llm"] == 20


def test_flagged_row_carries_llm_b_unresolved_when_b_is_from_llm():
    tab, frame, gcols = _frame_and_labels(12)
    gold = tab.iloc[:2][["decision_id", *gcols]]
    llm = tab[["decision_id", *gcols]].copy()
    llm["b_unresolved"] = True                                   # every LLM label has unresolved B
    ids = tab.decision_id.tolist()
    a_only = tab.iloc[2:4][["decision_id", *gcols]].assign(b_checks=None)       # A-only flagged gold: B from LLM
    with_b = tab.iloc[4:6][["decision_id", *gcols]]                             # flagged gold with its own B
    flagged = pd.concat([a_only, with_b, tab.iloc[:1][["decision_id", *gcols]]], ignore_index=True)
    out = AN.assemble_analysis_table(frame, [gold], llm=llm, flagged=flagged).set_index("decision_id")
    assert not out.loc[ids[:2], "b_unresolved"].any()                           # gold stays False
    assert (out.loc[ids[2:4], "source"] == "flagged_review").all() and out.loc[ids[2:4], "b_unresolved"].all()
    assert (out.loc[ids[4:6], "source"] == "flagged_review").all() and not out.loc[ids[4:6], "b_unresolved"].any()
    assert out.loc[ids[6:], "b_unresolved"].all()
    res = AN.run_analysis(out.reset_index(), SET)
    p = AN.prepare_table(out.reset_index(), SET)
    duty = p[p.states_duty]
    keep = duty[~duty.b_unresolved]
    row = res.robustness.set_index("variant").loc["excluding LLM labels with unresolved Variable B evidence"]
    assert row["n"] == len(keep) and set(keep.source) <= {"gold", "flagged_review"}


# --- D-036 notes tags ----------------------------------------------------------

DERIV_VARIANT = "excluding derivative decisions ([derivative_decision], D-036)"


def test_assemble_carries_tag_flags_from_each_source():
    tab, frame, gcols = _frame_and_labels(12)
    ids = tab.decision_id.tolist()
    gold = tab.iloc[:2][["decision_id", *gcols]].assign(derivative_decision=[True, False],
                                                         duty_implied_only=[False, True])
    llm = tab[["decision_id", *gcols]].copy()
    llm["derivative_decision"] = [i in (0, 3, 8) for i in range(12)]
    llm["duty_implied_only"] = [i in (1, 2, 9) for i in range(12)]
    # flagged: ids[2:4] A-only (B from LLM), ids[4:6] with own B
    a_only = tab.iloc[2:4][["decision_id", *gcols]].assign(b_checks=None, derivative_decision=[True, False],
                                                           duty_implied_only=[False, True])
    with_b = tab.iloc[4:6][["decision_id", *gcols]].assign(derivative_decision=[False, False],
                                                           duty_implied_only=[True, False])
    out = AN.assemble_analysis_table(frame, [gold], llm=llm, flagged=pd.concat([a_only, with_b])).set_index("decision_id")
    d, i = out["derivative_decision"], out["duty_implied_only"]
    # gold: its own tags, the LLM's are ignored
    assert d[ids[0]] and not d[ids[1]] and not i[ids[0]] and i[ids[1]]
    # flagged A-only: derivative from either source (ids[2] flagged, ids[3] LLM); implied follows B (LLM)
    assert d[ids[2]] and d[ids[3]]
    assert i[ids[2]] and not i[ids[3]]
    # flagged with own B: implied from flagged gold
    assert i[ids[4]] and not i[ids[5]] and not d[ids[4]] and not d[ids[5]]
    # LLM rows
    assert d[ids[8]] and i[ids[9]] and not d[ids[7]] and not i[ids[7]]
    # LLM and gold tables without the columns: all False
    out2 = AN.assemble_analysis_table(frame, [tab.iloc[:2][["decision_id", *gcols]]],
                                      llm=tab.iloc[2:][["decision_id", *gcols]])
    assert not out2.derivative_decision.any() and not out2.duty_implied_only.any()


def test_derivative_robustness_row_and_implied_count():
    t = synthetic_table(200, seed=7)
    t["derivative_decision"] = [i % 6 == 0 for i in range(len(t))]
    none = t["b_checks"].map(lambda v: json.loads(v) == ["none_stated"])
    t["duty_implied_only"] = none & (np.arange(len(t)) % 3 == 0)
    res = AN.run_analysis(t, SET)
    p = AN.prepare_table(t, SET)
    duty = p[p.states_duty]
    keep = duty[~duty.derivative_decision]
    row = res.robustness.set_index("variant").loc[DERIV_VARIANT]
    assert (row["n"], row["k"]) == (len(keep), int(keep.mismatch.sum()))
    assert row["note"] == f"{int(duty.derivative_decision.sum())} duty-stating decision(s) dropped"
    exp_imp, exp_none = int(t.duty_implied_only.sum()), int(none.sum())
    assert res.tags["n_duty_implied_only_among_none_stated"] == exp_imp and res.tags["n_none_stated"] == exp_none
    md = AN.render_summary(res, SET, stretch=False)
    assert (f"{exp_imp} of n = {exp_none} decisions coded none_stated are tagged `[duty_implied_only]`") in md
    assert DERIV_VARIANT in md


def test_tags_absent_default_false_and_mistag_note():
    t = synthetic_table(100, seed=2)
    res = AN.run_analysis(t, SET)
    row = res.robustness.set_index("variant").loc[DERIV_VARIANT]
    assert row["n"] == res.main["n"] and res.tags["n_duty_implied_only_among_none_stated"] == 0
    # a duty_implied_only tag on a duty-stating decision is counted separately and noted
    t["duty_implied_only"] = t["b_checks"].map(lambda v: json.loads(v) != ["none_stated"])
    res2 = AN.run_analysis(t, SET)
    assert res2.tags["n_duty_implied_only_among_none_stated"] == 0
    assert any("[duty_implied_only] but their final Variable B is not none_stated" in x for x in res2.notes)
