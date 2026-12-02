"""Tests for mismatch.agreement (spec 6.1, 10). All data are synthetic."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from mismatch import agreement as A
from mismatch import schemas as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
import synth  # noqa: E402


def _from_counts(table: list[list[int]], labels=(1, 0)) -> tuple[list, list]:
    """Expand a 2-D contingency table (rows rater 1, cols rater 2) into two label lists."""
    y1, y2 = [], []
    for i, row in enumerate(table):
        for j, c in enumerate(row):
            y1 += [labels[i]] * c
            y2 += [labels[j]] * c
    return y1, y2


# --- textbook examples -------------------------------------------------------


@pytest.mark.parametrize("counts,expected", [
    ([[20, 5], [10, 15]], 0.4),               # po = .70, pe = .50
    ([[45, 15], [25, 15]], 0.06 / 0.46),      # po = .60, pe = .54 -> 0.1304
    ([[25, 35], [5, 35]], 0.14 / 0.54),       # po = .60, pe = .46 -> 0.2593
])
def test_kappa_textbook(counts, expected):
    y1, y2 = _from_counts(counts)
    assert A.cohen_kappa(y1, y2) == pytest.approx(expected, abs=1e-9)
    assert A.cohen_kappa(y1, y2) == pytest.approx(cohen_kappa_score(y1, y2), abs=1e-12)


def test_weighted_kappa_hand_computed():
    # Observed cells (0,0),(0,1),(1,1),(1,2),(2,2),(2,0); uniform marginals (2,2,2).
    # Linear weights |i-j|/2: observed weighted disagreement = (0.5+0.5+1)/6 = 1/3;
    # expected = (1/9) * (0.5*4 + 1*2) = 4/9; kappa_w = 1 - (1/3)/(4/9) = 0.25.
    y1 = [0, 0, 1, 1, 2, 2]
    y2 = [0, 1, 1, 2, 2, 0]
    assert A.cohen_kappa(y1, y2, labels=[0, 1, 2], weights="linear") == pytest.approx(0.25)
    assert A.cohen_kappa(y1, y2) == pytest.approx(0.25)  # (0.5 - 1/3) / (2/3)


@pytest.mark.parametrize("seed", range(10))
def test_kappa_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    labs = list(S.VARIABLE_B_LEVELS)
    y1 = rng.choice(labs, size=60).tolist()
    y2 = [v if rng.random() < 0.6 else rng.choice(labs) for v in y1]
    assert A.cohen_kappa(y1, y2) == pytest.approx(cohen_kappa_score(y1, y2), abs=1e-12)
    ours = A.cohen_kappa(y1, y2, labels=labs, weights="linear")
    assert ours == pytest.approx(cohen_kappa_score(y1, y2, labels=labs, weights="linear"), abs=1e-12)
    ours_q = A.cohen_kappa(y1, y2, labels=labs, weights="quadratic")
    assert ours_q == pytest.approx(cohen_kappa_score(y1, y2, labels=labs, weights="quadratic"), abs=1e-12)


# --- edge cases --------------------------------------------------------------


def test_perfect_agreement():
    y = [True, False, True, True, False]
    assert A.cohen_kappa(y, y) == pytest.approx(1.0)
    assert A.pabak(y, y) == pytest.approx(1.0)
    assert A.raw_agreement(y, y) == 1.0


def test_constant_category_is_undefined():
    y = [False] * 10
    assert math.isnan(A.cohen_kappa(y, y))
    assert A.pabak(y, y) == pytest.approx(1.0)
    assert A.prevalence(y, y) == 0.0


def test_one_rater_constant_gives_zero():
    y1 = [False] * 10
    y2 = [False] * 8 + [True] * 2
    assert A.cohen_kappa(y1, y2) == pytest.approx(0.0)
    assert A.cohen_kappa(y1, y2) == pytest.approx(cohen_kappa_score(y1, y2))


def test_empty_and_length_mismatch():
    assert math.isnan(A.cohen_kappa([], []))
    with pytest.raises(ValueError):
        A.cohen_kappa([1, 2], [1])


def test_pabak_and_prevalence():
    y1, y2 = _from_counts([[2, 1], [1, 16]], labels=(True, False))
    assert A.raw_agreement(y1, y2) == pytest.approx(0.9)
    assert A.pabak(y1, y2) == pytest.approx(0.8)
    assert A.prevalence(y1, y2) == pytest.approx(6 / 40)
    assert A.pabak([0, 1, 2, 0], [0, 1, 2, 1], k=3) == pytest.approx((3 * 0.75 - 1) / 2)


def test_simulated_coders_known_kappa():
    """With prob r both coders copy one draw from pi, else draw independently: kappa = r."""
    r_true, pi = 0.6, [0.5, 0.3, 0.2]
    est = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n = 200
        same = rng.random(n) < r_true
        base = rng.choice(3, size=n, p=pi)
        y1 = np.where(same, base, rng.choice(3, size=n, p=pi))
        y2 = np.where(same, base, rng.choice(3, size=n, p=pi))
        est.append(A.cohen_kappa(y1.tolist(), y2.tolist()))
    assert np.mean(est) == pytest.approx(r_true, abs=0.02)


def test_bootstrap_deterministic_and_seed_dependent():
    y1, y2 = _from_counts([[20, 5], [10, 15]])
    a, b, labs = A._encode(y1, y2, None)
    w = A._weight_matrix(len(labs), None)
    stats = {"k": lambda idx: A._kappa_codes(a[idx], b[idx], len(labs), w)}
    r1 = A.bootstrap_ci(stats, len(y1), reps=2000, seed=7)
    r2 = A.bootstrap_ci(stats, len(y1), reps=2000, seed=7)
    r3 = A.bootstrap_ci(stats, len(y1), reps=2000, seed=8)
    assert r1 == r2
    assert r1 != r3
    assert r1["k"]["ci_low"] < 0.4 < r1["k"]["ci_high"]


# --- label tables and compare_labels ----------------------------------------


def _table(rows: list[tuple[str, dict]]) -> pd.DataFrame:
    return pd.DataFrame([A.step1_to_row(d, body) for d, body in rows])


def test_records_use_latest_blind_not_amend():
    recs = [
        synth.record("aj", "pilot20", "D1", "blind", "2026-11-17T10:00:00Z", synth.step1(checks=["existence"])),
        synth.record("aj", "pilot20", "D1", "blind", "2026-11-17T10:05:00Z", synth.step1(checks=["citation"])),
        synth.record("aj", "pilot20", "D1", "amend", "2026-11-17T12:00:00Z", synth.step1(checks=["quotation"])),
    ]
    t = A.records_to_table(recs, "blind")
    assert t.loc[0, "b_max_level"] == "citation"
    assert A.records_to_table(recs, "amend").loc[0, "b_max_level"] == "quotation"


def test_compare_labels_mismatched_ids():
    t1 = _table([("D1", synth.step1()), ("D2", synth.step1())])
    t2 = _table([("D1", synth.step1()), ("D3", synth.step1())])
    with pytest.raises(A.LabelSetMismatch) as ei:
        A.compare_labels(t1, t2, n_boot=10)
    assert "D2" in str(ei.value) and "D3" in str(ei.value)


def test_compare_labels_gate_rules():
    # 20 decisions. misrepresented is rare (1 positive per coder, different decisions -> kappa < 0,
    # prevalence 5%), so PABAK is used. false_quote is constant False -> rare (prev 0) -> PABAK 1.0.
    # fabricated always True -> kappa undefined, prevalence 100%; both sides constant and identical,
    # so it is routed to PABAK (1.0, PASS) whatever the prevalence definition (D-028 note).
    rows1, rows2 = [], []
    for i in range(20):
        c1 = ["fabricated"] + (["misrepresented"] if i == 0 else [])
        c2 = ["fabricated"] + (["misrepresented"] if i == 1 else [])
        chk = ["existence"] if i % 2 else ["support"]
        rows1.append((f"D{i:02d}", synth.step1(cats=c1, checks=chk)))
        rows2.append((f"D{i:02d}", synth.step1(cats=c2, checks=chk)))
    res = A.compare_labels(_table(rows1), _table(rows2), name_1="aj", name_2="benji", n_boot=200, seed=1)
    g = res.gate.set_index("statistic")
    assert g.loc["Variable B max level", "result"] == "PASS"
    assert g.loc["Variable B max level", "value"] == pytest.approx(1.0)
    assert g.loc["Variable A: misrepresented", "measure"] == "PABAK"
    assert g.loc["Variable A: misrepresented", "value"] == pytest.approx(0.8)
    assert g.loc["Variable A: misrepresented", "result"] == "PASS"
    assert "review all 2 raw disagreement" in g.loc["Variable A: misrepresented", "note"]
    assert g.loc["Variable A: false_quote", "measure"] == "PABAK"
    assert g.loc["Variable A: fabricated", "measure"] == "PABAK"
    assert g.loc["Variable A: fabricated", "result"] == "PASS"
    assert "constant and identical" in g.loc["Variable A: fabricated", "note"]
    assert any("a_fabricated: kappa undefined" in w for w in res.warnings)
    # minority definition treats 100% prevalence as rare -> PABAK 1.0 PASS
    res2 = A.compare_labels(_table(rows1), _table(rows2), n_boot=50,
                            gate_config=A.GateConfig(prevalence_definition="minority"))
    g2 = res2.gate.set_index("statistic")
    assert g2.loc["Variable A: fabricated", "measure"] == "PABAK"
    assert g2.loc["Variable A: fabricated", "result"] == "PASS"
    json.dumps(res.metrics)  # serialisable


def test_compare_labels_matches_sklearn_and_derived():
    r1, r2, _ = synth.simulated_pair(40, seed=3)
    t1, t2 = A.records_to_table(r1), A.records_to_table(r2)
    res = A.compare_labels(t1, t2, n_boot=100)
    m = res.metrics
    assert m["variable_b_max"]["kappa"] == pytest.approx(cohen_kappa_score(t1.b_max_level, t2.b_max_level))
    assert m["variable_b_max"]["kappa_linear"] == pytest.approx(
        cohen_kappa_score(t1.b_max_level, t2.b_max_level, labels=list(S.VARIABLE_B_LEVELS), weights="linear"))
    for c in S.CORE_CATEGORIES:
        assert m["variable_a"][c]["kappa"] == pytest.approx(cohen_kappa_score(t1[f"a_{c}"], t2[f"a_{c}"]))
    duty = t1.states_duty & t2.states_duty
    assert m["mismatch"]["n"] == int(duty.sum())
    assert m["states_duty"]["kappa"] == pytest.approx(cohen_kappa_score(t1.states_duty, t2.states_duty))
    assert m["duty_stating_subset"]["n"] == int(duty.sum())
    assert m["variable_b_max"]["kappa_ci_low"] <= m["variable_b_max"]["kappa"] <= m["variable_b_max"]["kappa_ci_high"]
    assert set(res.confusion) >= {"variable_b_max", "a_fabricated", "states_duty"}
    assert res.confusion["variable_b_max"].loc["total", "total"] == 40


def test_gold_table_accepted_by_compare_labels():
    """The gold parquet layout (JSON-string lists, extra columns) is a valid label table."""
    t = _table([("D1", synth.step1(checks=["existence", "support"])), ("D2", synth.step1(checks=["none_stated"]))])
    g = t.copy()
    for c in ("b_checks", "b_duty_source", "sanction_type"):
        g[c] = [json.dumps(v) for v in g[c]]
    g["set"] = "validation30"
    res = A.compare_labels(t, g, n_boot=20)
    assert res.metrics["variable_b_max"]["raw_agreement"] == 1.0


def test_llm_outputs_to_table():
    outs = [{"decision_id": "D1", "valid_json": True, "labels": synth.step1(cats=["misrepresented"], checks=["citation"])}]
    t = A.llm_outputs_to_table(outs)
    assert bool(t.loc[0, "mismatch"]) is True


# --- Charlotin step 2 ----------------------------------------------------------


def test_compare_charlotin_counts():
    ch = {"fabricated": True, "misrepresented": False, "false_quote": True}
    r1 = [synth.record("aj", "s", "D1", "reveal", "t", synth.reveal_body(ch, {"misrepresented": "reject"})),
          synth.record("aj", "s", "D2", "reveal", "t", synth.reveal_body(ch, {"false_quote": "reject"}))]
    r2 = [synth.record("benji", "s", "D1", "reveal", "t", synth.reveal_body(ch, {"misrepresented": "reject"})),
          synth.record("benji", "s", "D2", "reveal", "t", synth.reveal_body(ch, {}))]
    out = A.compare_charlotin(A.charlotin_table(r1), A.charlotin_table(r2), n_boot=20)
    assert out["misrepresented"]["both_reject"] == 1 and out["misrepresented"]["both_accept"] == 1
    assert out["false_quote"]["one_reject"] == 1
    assert out["fabricated"]["both_accept"] == 2
    assert out["overall"]["both_reject"] == 1 and out["overall"]["pairs"] == 6


# --- submissions -------------------------------------------------------------


def test_load_double_coded_set_checks(tmp_path):
    r1, r2, _ = synth.simulated_pair(5, seed=1, set_name="pilot20")
    synth.write_submission(tmp_path / "aj_pilot20.jsonl", r1)
    synth.write_submission(tmp_path / "benji_pilot20.jsonl", r2)
    ls = A.load_double_coded_set(tmp_path, ["aj", "benji"], "pilot20")
    assert len(ls.blind["aj"]) == 5

    # missing items for one coder
    synth.write_submission(tmp_path / "benji_pilot20.jsonl", [r for r in r2 if r["decision_id"] != "D004"])
    with pytest.raises(A.SubmissionError) as ei:
        A.load_double_coded_set(tmp_path, ["aj", "benji"], "pilot20")
    assert "D004" in str(ei.value)

    # expected IDs from the sample file: an extra expected decision is missing for both
    synth.write_submission(tmp_path / "benji_pilot20.jsonl", r2)
    with pytest.raises(A.SubmissionError) as ei:
        A.load_double_coded_set(tmp_path, ["aj", "benji"], "pilot20", expected_ids=[f"D{i:03d}" for i in range(6)])
    assert "D005" in str(ei.value)

    # tampered file -> hash mismatch
    p = tmp_path / "aj_pilot20.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(A.SubmissionError, match="hash"):
        A.load_double_coded_set(tmp_path, ["aj", "benji"], "pilot20")


def test_incomplete_reveal_detected(tmp_path):
    r1, r2, _ = synth.simulated_pair(3, seed=2, set_name="pilot20")
    r2 = [r for r in r2 if not (r["decision_id"] == "D001" and r["step"] == "reveal")]
    synth.write_submission(tmp_path / "aj_pilot20.jsonl", r1)
    synth.write_submission(tmp_path / "benji_pilot20.jsonl", r2)
    with pytest.raises(A.SubmissionError, match="reveal"):
        A.load_double_coded_set(tmp_path, ["aj", "benji"], "pilot20")


# --- disagreements -------------------------------------------------------------


def test_build_disagreements_reasons():
    t1 = _table([("D1", synth.step1(cats=["fabricated"], checks=["existence"], sanction=["monetary"])),
                 ("D2", synth.step1(checks=["citation"]))])
    t2 = _table([("D1", synth.step1(cats=["fabricated", "misrepresented"], checks=["support"], sanction=["monetary"])),
                 ("D2", synth.step1(checks=["citation"]))])
    am2 = _table([("D2", synth.step1(checks=["citation"], sanction=["fee_award"]))])
    d = A.build_disagreements(t1, t2, name_1="aj", name_2="benji", amend_2=am2)
    got = {(r.decision_id, r.field): (r.reason, r.resolution_required) for r in d.itertuples()}
    assert got[("D1", "a_misrepresented")] == ("variable_a_for_review", False)
    assert got[("D1", "b_checks")] == ("blind_disagreement", True)
    assert got[("D2", "sanction_type")] == ("amended_after_reveal", True)
    assert ("D2", "b_checks") not in got
    row = d[(d.decision_id == "D1") & (d.field == "b_checks")].iloc[0]
    assert row.coder1_value == '["existence"]' and row.coder2_value == '["support"]'
    assert row.coder1_evidence and row.resolution == ""


def test_merge_existing_resolutions():
    new = pd.DataFrame([{c: "" for c in A.DISAGREEMENT_COLUMNS} | {"decision_id": "D1", "field": "b_checks"}])
    old = new.copy()
    old.loc[0, "resolution"] = '["support"]'
    old = pd.concat([old, old.assign(decision_id="D9")])
    merged, orphans = A.merge_existing_resolutions(new, old)
    assert merged.loc[0, "resolution"] == '["support"]'
    assert orphans == ["D9 / b_checks"]


# --- script 08 end to end ------------------------------------------------------


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_cfg(tmp_path: Path) -> Path:
    import yaml
    cfg = {
        "project": {"coders": ["aj", "benji"]},
        "frame": {"path": str(tmp_path / "frame.parquet"), "attrition_path": str(tmp_path / "attrition.csv")},
        "agreement": {"submissions_dir": str(tmp_path / "subs"), "samples_dir": str(tmp_path / "samples"),
                      "output_dir": str(tmp_path / "agreement"), "gold_dir": str(tmp_path / "processed"),
                      "override_log_path": str(tmp_path / "results" / "override_log.csv"),
                      "bootstrap_reps": 200, "bootstrap_seed": 1},
        "analysis": {"output_dir": str(tmp_path / "analysis"), "table_path": str(tmp_path / "processed" / "table.parquet"),
                     "gold_sets": ["validation30"], "llm_labels_path": str(tmp_path / "none.parquet")},
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_script_08_end_to_end(tmp_path, monkeypatch):
    mod = _load_script("08_agreement.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    r1, r2, _ = synth.simulated_pair(12, seed=5)
    synth.write_submission(tmp_path / "subs" / "aj_validation30.jsonl", r1)
    # missing submission -> exit 1
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 1
    synth.write_submission(tmp_path / "subs" / "benji_validation30.jsonl", r2)
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    out = tmp_path / "agreement" / "validation30"
    for f in ("report.md", "metrics.json", "gate_table.csv", "disagreements.csv", "confusion_variable_b_max.csv"):
        assert (out / f).exists(), f
    gate = pd.read_csv(out / "gate_table.csv")
    assert list(gate["statistic"])[0] == "Variable B max level"
    assert set(gate["result"]) <= {"PASS", "FAIL", "UNDEFINED"}
    # resolutions survive a re-run
    dis = pd.read_csv(out / "disagreements.csv", dtype=str, keep_default_na=False)
    req = dis[dis.resolution_required == "True"]
    if len(req):
        dis.loc[req.index[0], "resolution"] = "=aj"
        dis.to_csv(out / "disagreements.csv", index=False)
        assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0
        dis2 = pd.read_csv(out / "disagreements.csv", dtype=str, keep_default_na=False)
        assert (dis2.resolution == "=aj").sum() == 1


# --- fix round 1 ----------------------------------------------------------------


def _const_rows(n: int, fab: bool, other_flip: bool = False):
    rows1, rows2 = [], []
    for i in range(n):
        c = (["fabricated"] if fab else []) + (["misrepresented"] if i % 3 == 0 else [])
        c = c or ["false_quote"]
        rows1.append((f"D{i:02d}", synth.step1(cats=c, checks=["existence"] if i % 2 else ["support"])))
        rows2.append((f"D{i:02d}", synth.step1(cats=c, checks=["existence"] if i % 2 else ["support"])))
    return _table(rows1), _table(rows2)


@pytest.mark.parametrize("definition", ["positive", "minority"])
def test_gate_prevalence_one_perfect_agreement_passes(definition):
    t1, t2 = _const_rows(12, fab=True)
    res = A.compare_labels(t1, t2, n_boot=50, gate_config=A.GateConfig(prevalence_definition=definition))
    row = res.gate.set_index("statistic").loc["Variable A: fabricated"]
    assert row["prevalence"] == pytest.approx(1.0)
    assert row["measure"] == "PABAK" and row["value"] == pytest.approx(1.0) and row["result"] == "PASS"


@pytest.mark.parametrize("definition", ["positive", "minority"])
def test_gate_prevalence_zero_perfect_agreement_passes(definition):
    t1, t2 = _const_rows(12, fab=False)
    res = A.compare_labels(t1, t2, n_boot=50, gate_config=A.GateConfig(prevalence_definition=definition))
    row = res.gate.set_index("statistic").loc["Variable A: fabricated"]
    assert row["prevalence"] == pytest.approx(0.0)
    assert row["measure"] == "PABAK" and row["value"] == pytest.approx(1.0) and row["result"] == "PASS"


def test_gate_prevalence_one_with_one_disagreement_is_not_constant():
    # one coder drops fabricated once: not constant-identical; prevalence 23/24 under "positive" is not rare
    t1, t2 = _const_rows(12, fab=True)
    t2.loc[0, "a_fabricated"] = False
    if not any(t2.loc[0, c] for c in A.A_COLS):
        t2.loc[0, "a_cannot_determine"] = True
    res = A.compare_labels(t1, t2, n_boot=50)
    row = res.gate.set_index("statistic").loc["Variable A: fabricated"]
    assert row["measure"] == "kappa" and row["value"] == pytest.approx(0.0) and row["result"] == "FAIL"


def test_prevalence_from_reference_uses_side_two():
    # side 2 (gold): misrepresented in 2 of 16 (12.5%, not rare); side 1 (LLM): never -> pooled 6.25% (rare)
    rows1, rows2 = [], []
    for i in range(16):
        rows1.append((f"D{i:02d}", synth.step1(cats=["fabricated"])))
        rows2.append((f"D{i:02d}", synth.step1(cats=["fabricated"] + (["misrepresented"] if i < 2 else []))))
    t1, t2 = _table(rows1), _table(rows2)
    pooled = A.compare_labels(t1, t2, n_boot=20).gate.set_index("statistic").loc["Variable A: misrepresented"]
    assert pooled["measure"] == "PABAK" and pooled["prevalence"] == pytest.approx(0.0625)
    ref = A.compare_labels(t1, t2, n_boot=20, name_1="llm", name_2="gold",
                           prevalence_from="reference").gate.set_index("statistic").loc["Variable A: misrepresented"]
    assert ref["measure"] == "kappa" and ref["prevalence"] == pytest.approx(0.125)
    assert "gold (reference)" not in str(ref["note"])  # kappa row: no rarity note
    with pytest.raises(ValueError):
        A.compare_labels(t1, t2, n_boot=5, prevalence_from="gold")


def test_effective_max_b_drives_states_duty_and_mismatch():
    body = synth.step1(cats=["misrepresented"], checks=["existence"], imposed="mentioned")
    t = A.normalize_label_table(pd.DataFrame([A.step1_to_row("D1", body)]))
    assert t.loc[0, "b_max_level"] == "existence"           # raw coded max kept
    assert t.loc[0, "b_effective_max_level"] == "none_stated"
    assert not bool(t.loc[0, "states_duty"]) and t.loc[0, "mismatch"] is None
    assert bool(t.loc[0, "states_duty_raw"]) and t.loc[0, "mismatch_raw"] is True
    t2 = A.normalize_label_table(pd.DataFrame([A.step1_to_row("D1", body)]), mentioned_counts_as_duty=True)
    assert bool(t2.loc[0, "states_duty"]) and t2.loc[0, "mismatch"] is True


def test_compare_labels_reports_raw_mismatch_as_secondary():
    rows1, rows2 = [], []
    for i in range(10):
        imp = "mentioned" if i < 4 else "imposed"
        b = synth.step1(cats=["fabricated", "misrepresented"] if i % 2 else ["fabricated"], checks=["citation"], imposed=imp)
        rows1.append((f"D{i}", b))
        rows2.append((f"D{i}", b))
    res = A.compare_labels(_table(rows1), _table(rows2), n_boot=20)
    m = res.metrics
    assert m["n_both_state_duty"] == 6 and m["n_both_code_duty_raw"] == 10
    assert m["mismatch"]["n"] == 6 and m["mismatch_raw"]["n"] == 10
    assert m["secondary"]["b_imposed_or_mentioned"]["n"] == 10   # duty fields use raw coded duty
    assert "mismatch_raw" in A.render_report("s", res, None, 0, 0)


def test_skipped_flag_ignored_only_on_incomplete_records():
    b1 = synth.step1(checks=["citation"])
    b2 = synth.step1(checks=["support"])
    r_old = synth.record("aj", "s", "D1", "blind", "2026-01-01T00:00:00Z", b1)
    r_new = synth.record("aj", "s", "D1", "blind", "2026-01-02T00:00:00Z", b2) | {"skipped": True}
    assert A.latest_records([r_old, r_new], "blind")["D1"] is r_new          # complete + skipped: used
    r_draft = r_new | {"complete": False}
    assert A.latest_records([r_old, r_draft], "blind")["D1"] is r_old        # incomplete + skipped: ignored


def test_check_submission_requires_coder_and_set():
    r1, _, _ = synth.simulated_pair(2, seed=1, set_name="pilot20")
    assert A.check_submission(r1, "aj", "pilot20") == []
    no_coder = [dict(r) for r in r1]
    del no_coder[0]["coder_id"]
    assert any("coder_id" in p for p in A.check_submission(no_coder, "aj", "pilot20"))
    no_set = [dict(r) for r in r1]
    del no_set[1]["set"]
    assert any("set != 'pilot20'" in p for p in A.check_submission(no_set, "aj", "pilot20"))
    wrong = [dict(r) | {"set": "validation30"} for r in r1]
    probs = A.check_submission(wrong, "aj", "pilot20")
    assert any(f"{len(r1)} record(s) have set" in p for p in probs)


def test_bootstrap_ci_matches_direct_quantile():
    rng = np.random.default_rng(7)
    y1 = rng.integers(0, 3, 40)
    y2 = np.where(rng.random(40) < 0.7, y1, rng.integers(0, 3, 40))
    stat = {"kappa": lambda idx: A.cohen_kappa(y1[idx].tolist(), y2[idx].tolist(), labels=[0, 1, 2])}
    got = A.bootstrap_ci(stat, 40, reps=500, seed=11)["kappa"]
    # direct implementation: same generator stream, same resamples
    g = np.random.default_rng(11)
    vals = []
    for _ in range(500):
        idx = g.integers(0, 40, size=40)
        vals.append(cohen_kappa_score(y1[idx], y2[idx], labels=[0, 1, 2]))
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    assert got["ci_low"] == pytest.approx(lo, abs=1e-12) and got["ci_high"] == pytest.approx(hi, abs=1e-12)


def test_gate_reports_undefined_bootstrap_resamples():
    # B max almost constant: many resamples have kappa undefined -> count + note above 5%
    rows1, rows2 = [], []
    for i in range(20):
        chk = ["support"] if i == 0 else ["existence"]
        rows1.append((f"D{i:02d}", synth.step1(checks=chk)))
        rows2.append((f"D{i:02d}", synth.step1(checks=chk)))
    res = A.compare_labels(_table(rows1), _table(rows2), n_boot=400, seed=3)
    row = res.gate.set_index("statistic").loc["Variable B max level"]
    assert row["n_boot"] == 400 and row["n_boot_undefined"] > 20
    assert "bootstrap resamples" in row["note"]
    rep = A.render_report("s", res, None, 0, 0)
    assert "undefined resamples" in rep and f"{row['n_boot_undefined']} of 400" in rep
    assert any("bootstrap resamples" in w for w in res.warnings)


def test_discover_topups_and_pooled_names(tmp_path):
    (tmp_path / "samples").mkdir()
    for n in ("validation30", "validation_topup2", "validation_topup1", "validation_topupX"):
        (tmp_path / "samples" / f"{n}.csv").write_text("decision_id\n")
    (tmp_path / "subs").mkdir()
    (tmp_path / "subs" / "aj_validation_topup3.jsonl").write_text("")
    tops = A.discover_topup_sets(tmp_path / "samples", tmp_path / "subs", ["aj", "benji"])
    assert tops == ["validation_topup1", "validation_topup2", "validation_topup3"]
    # D-042: validation30 always covers every top-up; any other set is itself (pilot20 is not pooled)
    assert A.member_sets("validation30", tmp_path / "samples") == ["validation30", "validation_topup1",
                                                                   "validation_topup2"]
    assert A.member_sets("validation30") == ["validation30"]
    assert A.member_sets("pilot20", tmp_path / "samples") == ["pilot20"]
    assert A.member_sets("validation_topup1", tmp_path / "samples") == ["validation_topup1"]
    with pytest.raises(ValueError):
        A.member_sets("validation_topup")


def _write_pair(subs: Path, set_name: str, n: int, seed: int, prefix: str):
    r1, r2, _ = synth.simulated_pair(n, seed=seed, set_name=set_name)
    for recs in (r1, r2):
        for r in recs:
            r["decision_id"] = prefix + r["decision_id"]
    synth.write_submission(subs / f"aj_{set_name}.jsonl", r1)
    synth.write_submission(subs / f"benji_{set_name}.jsonl", r2)
    return r1, r2


def test_script_08_accepts_topup_names_and_pools(tmp_path, monkeypatch):
    mod = _load_script("08_agreement.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "validation30", 10, 5, "V")
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0      # no top-up yet
    m = json.loads((tmp_path / "agreement" / "validation30" / "metrics.json").read_text())
    assert m["sets_pooled"] == ["validation30"] and m["step1"]["n_decisions"] == 10
    _write_pair(tmp_path / "subs", "validation_topup1", 6, 6, "T")
    assert mod.main(["--set", "validation_topup1", "--config", str(cfgp)]) == 0
    assert (tmp_path / "agreement" / "validation_topup1" / "gate_table.csv").exists()
    # D-042: --set validation30 now includes the top-up (no flag needed)
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    out = tmp_path / "agreement" / "validation30"
    m = json.loads((out / "metrics.json").read_text())
    assert m["sets_pooled"] == ["validation30", "validation_topup1"] and m["step1"]["n_decisions"] == 16
    assert m["topup_indicated"] is True                       # fewer than 25 duty-stated decisions in 16
    dis = pd.read_csv(out / "disagreements.csv", dtype=str, keep_default_na=False)
    assert set(dis["set"]) <= {"validation30", "validation_topup1"}
    assert dis.loc[dis.decision_id.str.startswith("T"), "set"].eq("validation_topup1").all()
    rep = (out / "report.md").read_text()
    assert "D-011c top-up rule" in rep and "D-042" in rep
    # the pooled gate statistic equals compare_labels on the concatenated tables
    ls, _ = A.load_pooled_sets(tmp_path / "subs", ["aj", "benji"], ["validation30", "validation_topup1"])
    res = A.compare_labels(ls.blind["aj"], ls.blind["benji"], n_boot=0)
    assert m["gate"][0]["value"] == pytest.approx(res.gate.iloc[0]["value"])


@pytest.mark.parametrize("bad", ["validation_topup", "validation_topup0", "topup1", "validation51"])
def test_script_08_rejects_unknown_set_names(tmp_path, bad):
    mod = _load_script("08_agreement.py")
    with pytest.raises(SystemExit) as ei:
        mod.main(["--set", bad, "--config", str(tmp_path / "missing.yaml")])
    assert ei.value.code == 2


def test_script_08_pilot20_is_calibration_only(tmp_path, monkeypatch):
    """D-042: --set pilot20 reports pilot20 alone (calibration), even when validation30 and top-ups exist."""
    mod = _load_script("08_agreement.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "pilot20", 6, 1, "P")
    _write_pair(tmp_path / "subs", "validation30", 6, 2, "V")
    _write_pair(tmp_path / "subs", "validation_topup1", 4, 3, "T")
    assert mod.main(["--set", "pilot20", "--config", str(cfgp)]) == 0
    m = json.loads((tmp_path / "agreement" / "pilot20" / "metrics.json").read_text())
    assert m["sets_pooled"] == ["pilot20"] and m["step1"]["n_decisions"] == 6
    assert "calibration only" in (tmp_path / "agreement" / "pilot20" / "report.md").read_text()
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    m = json.loads((tmp_path / "agreement" / "validation30" / "metrics.json").read_text())
    assert m["sets_pooled"] == ["validation30", "validation_topup1"]   # pilot20 is never pooled


def test_script_08_reads_only_submissions(tmp_path, monkeypatch):
    """scripts/08 opens files only under coding/submissions (never coding/local or llm_runs)."""
    mod = _load_script("08_agreement.py")
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "validation30", 6, 5, "V")
    # decoys a buggy loader might pick up
    for decoy in (tmp_path / "coding" / "local" / "aj" / "validation30.jsonl", tmp_path / "llm_runs" / "r" / "outputs.jsonl"):
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_text("not json\n")
    opened: list[str] = []
    real_open = open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)
    monkeypatch.setattr("builtins.open", spy)
    real_read_bytes, real_read_text = Path.read_bytes, Path.read_text
    monkeypatch.setattr(Path, "read_bytes", lambda self: (opened.append(str(self)), real_read_bytes(self))[1])
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (opened.append(str(self)), real_read_text(self, *a, **k))[1])
    assert mod.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    reads = [p for p in opened if p.endswith((".jsonl", ".sha256"))]
    assert reads and all(str(tmp_path / "subs") in p for p in reads), reads
    assert not any(("coding/local" in p or "llm_runs" in p) for p in opened)


def test_compare_charlotin_attaches_undefined_resamples():
    ch = {"fabricated": True, "misrepresented": False, "false_quote": True}
    r1, r2 = [], []
    for i in range(10):
        j = {"misrepresented": "reject"} if i == 0 else {}
        r1.append(synth.record("aj", "s", f"D{i}", "reveal", "t", synth.reveal_body(ch, j)))
        r2.append(synth.record("benji", "s", f"D{i}", "reveal", "t", synth.reveal_body(ch, j)))
    out = A.compare_charlotin(A.charlotin_table(r1), A.charlotin_table(r2), n_boot=300, seed=1)
    assert out["fabricated"]["kappa_bootstrap_undefined_reps"] == 300          # constant accept: always undefined
    assert 0 < out["misrepresented"]["kappa_bootstrap_undefined_reps"] < 300
    assert out["bootstrap"]["reps"] == 300
