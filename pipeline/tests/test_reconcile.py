"""Tests for mismatch.reconcile and scripts/09 (spec 6.2). The per-call overrule truth table
is in tests/test_schemas.py; here we test that the pipeline applies it per decision x category."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from mismatch import agreement as A
from mismatch import reconcile as R
from mismatch import schemas as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
import synth  # noqa: E402
from test_agreement import _load_script, write_cfg  # noqa: E402

COMBOS = list(itertools.product([True, False], ["accept", "reject"], ["accept", "reject"]))  # 8


def _combo_set():
    """8 decisions; decision i uses combination i for every core category."""
    r1, r2 = [], []
    for i, (cv, j1, j2) in enumerate(COMBOS):
        d = f"D{i}"
        ch = {c: cv for c in S.CORE_CATEGORIES}
        body = synth.step1(cats=["fabricated"], checks=["existence"])
        r1.append(synth.record("aj", "validation30", d, "blind", "t1", body))
        r2.append(synth.record("benji", "validation30", d, "blind", "t1", body))
        r1.append(synth.record("aj", "validation30", d, "reveal", "t2", synth.reveal_body(ch, {c: j1 for c in S.CORE_CATEGORIES})))
        r2.append(synth.record("benji", "validation30", d, "reveal", "t2", synth.reveal_body(ch, {c: j2 for c in S.CORE_CATEGORIES})))
    return r1, r2


def _run(r1, r2, resolutions=None, **kw):
    return R.reconcile("validation30", A.records_to_table(r1), A.records_to_table(r2),
                       A.charlotin_table(r1), A.charlotin_table(r2), resolutions,
                       coder_1="aj", coder_2="benji",
                       amend_1=A.records_to_table(r1, "amend"), amend_2=A.records_to_table(r2, "amend"), **kw)


def test_pipeline_applies_overrule_to_every_combination():
    r1, r2 = _combo_set()
    out = _run(r1, r2)
    gold = out.gold.set_index("decision_id")
    log = out.override_log
    for i, (cv, j1, j2) in enumerate(COMBOS):
        expected = (not cv) if (j1 == j2 == "reject") else cv
        for c in S.CORE_CATEGORIES:
            assert bool(gold.loc[f"D{i}", f"a_{c}"]) is expected
            row = log[(log.decision_id == f"D{i}") & (log.category == c)].iloc[0]
            assert bool(row.final_value) is expected and bool(row.overruled) is (expected != cv)
            assert row.n_reject == (j1 == "reject") + (j2 == "reject")
    s = out.summary["overall"]
    assert s["pairs"] == 24
    assert s["both_reject_overruled"] == 6 and s["one_reject_retained"] == 12 and s["both_accept"] == 6
    assert s["overrule_rate"] == pytest.approx(0.25) and s["trigger_exceeded"] is True
    assert out.summary["per_category"]["fabricated"]["flipped_true_to_false"] == 1
    assert list(out.gold.columns) == list(S.GOLD_COLUMNS)
    assert list(log.columns) == list(S.OVERRIDE_LOG_COLUMNS)


def test_blind_a_labels_do_not_change_gold_a():
    """D-010: even if both coders' blind A omits a category, gold A follows the overrule rule."""
    ch = {"fabricated": True, "misrepresented": True, "false_quote": False}
    r1 = [synth.record("aj", "s", "D1", "blind", "t", synth.step1(cats=["fabricated"])),
          synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {"misrepresented": "reject"}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t", synth.step1(cats=["fabricated"])),
          synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    g = _run(r1, r2).gold.iloc[0]
    assert bool(g.a_misrepresented) is True  # one reject -> Charlotin's True retained


def _disagreeing_pair():
    ch = {"fabricated": True, "misrepresented": True, "false_quote": False}
    r1 = [synth.record("aj", "s", "D1", "blind", "t", synth.step1(cats=["misrepresented"], checks=["existence"])),
          synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t", synth.step1(cats=["misrepresented"], checks=["support"])),
          synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    return r1, r2


def _res(rows):
    return pd.DataFrame([{"decision_id": d, "field": f, "resolution": v, "resolution_rationale": "discussed"} for d, f, v in rows])


def test_refuses_while_unresolved_then_uses_resolution():
    r1, r2 = _disagreeing_pair()
    with pytest.raises(R.UnresolvedDisagreements, match="D1 / b_checks"):
        _run(r1, r2)
    with pytest.raises(R.UnresolvedDisagreements, match="D1 / b_checks"):
        _run(r1, r2, _res([("D1", "b_checks", "")]))
    out = _run(r1, r2, _res([("D1", "b_checks", '["existence"]')]))
    g = out.gold.iloc[0]
    assert g.b_max_level == "existence" and g.resolution_source == "discussion"
    assert bool(g.mismatch) is True and bool(g.restricted_eligible) is True
    out2 = _run(r1, r2, _res([("D1", "b_checks", "=benji")]))
    assert out2.gold.iloc[0].b_max_level == "support" and bool(out2.gold.iloc[0].mismatch) is False


def test_invalid_resolution_refused():
    r1, r2 = _disagreeing_pair()
    with pytest.raises(R.UnresolvedDisagreements, match="invalid resolution"):
        _run(r1, r2, _res([("D1", "b_checks", '["read_it"]')]))
    with pytest.raises(R.UnresolvedDisagreements, match="unknown coder"):
        _run(r1, r2, _res([("D1", "b_checks", "=carol")]))


def test_inconsistent_resolution_refused():
    r1, r2 = _disagreeing_pair()
    # resolving to none_stated while explicitness etc. remain set is inconsistent
    with pytest.raises(R.UnresolvedDisagreements, match="none_stated"):
        _run(r1, r2, _res([("D1", "b_checks", "NA")]))


def test_amended_field_requires_confirmation():
    r1, r2 = _combo_set()
    r1 = r1 + [synth.record("aj", "validation30", "D0", "amend", "t9",
                            synth.step1(cats=["fabricated"], checks=["existence"], sanction=["referral_to_bar"]))]
    with pytest.raises(R.UnresolvedDisagreements, match="D0 / sanction_type"):
        _run(r1, r2)
    out = _run(r1, r2, _res([("D0", "sanction_type", '["monetary", "referral_to_bar"]')]))
    assert json.loads(out.gold.set_index("decision_id").loc["D0", "sanction_type"]) == ["monetary", "referral_to_bar"]


def test_charlotin_inconsistency_and_frame_check():
    r1, r2 = _combo_set()
    frame = pd.DataFrame([{"decision_id": f"D{i}", **{f"charlotin_{c}": cv for c in S.CORE_CATEGORIES}}
                          for i, (cv, _, _) in enumerate(COMBOS)])
    _run(r1, r2, frame_charlotin=frame)  # consistent
    frame.loc[0, "charlotin_fabricated"] = not frame.loc[0, "charlotin_fabricated"]
    with pytest.raises(R.UnresolvedDisagreements, match="frame"):
        _run(r1, r2, frame_charlotin=frame)
    r2b = [dict(r) for r in r2]
    for r in r2b:
        if r["decision_id"] == "D1" and r["step"] == "reveal":
            r["charlotin"] = json.loads(json.dumps(r["charlotin"]))
            r["charlotin"]["fabricated"]["charlotin_value"] = not r["charlotin"]["fabricated"]["charlotin_value"]
    with pytest.raises(R.UnresolvedDisagreements, match="differs between coders"):
        _run(r1, r2b)


def test_a_only_mode():
    r1, r2 = _disagreeing_pair()
    out = R.reconcile("flagged_review", None, None, A.charlotin_table(r1), A.charlotin_table(r2), None,
                      coder_1="aj", coder_2="benji", a_only=True)
    g = out.gold.iloc[0]
    assert g.resolution_source == "a_only" and g.b_checks is None
    assert bool(g.a_misrepresented) is True


def test_merge_override_log_replaces_set_rows():
    r1, r2 = _combo_set()
    log = _run(r1, r2).override_log
    other = log.assign(set="pilot20")
    merged = R.merge_override_log(pd.concat([other, log]), log, "validation30")
    assert (merged.set == "pilot20").sum() == len(log) and (merged.set == "validation30").sum() == len(log)


def test_script_09_end_to_end(tmp_path, monkeypatch):
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    r1, r2, charl = synth.simulated_pair(10, seed=11)
    synth.write_submission(tmp_path / "subs" / "aj_validation30.jsonl", r1)
    synth.write_submission(tmp_path / "subs" / "benji_validation30.jsonl", r2)
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    dis_path = tmp_path / "agreement" / "validation30" / "disagreements.csv"
    dis = pd.read_csv(dis_path, dtype=str, keep_default_na=False)
    req = dis.resolution_required == "True"
    assert req.any()
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 2  # refuses
    assert not (tmp_path / "processed" / "gold_validation30.parquet").exists()
    dis.loc[req, "resolution"] = "=aj"
    dis.loc[req, "resolution_rationale"] = "agreed after discussion"
    dis.to_csv(dis_path, index=False)
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    gold = pd.read_parquet(tmp_path / "processed" / "gold_validation30.parquet")
    assert len(gold) == 10 and list(gold.columns) == list(S.GOLD_COLUMNS)
    log = pd.read_csv(tmp_path / "results" / "override_log.csv")
    assert len(log) == 30
    assert (tmp_path / "results" / "override_summary_validation30.md").exists()
    # idempotent: re-run does not duplicate log rows
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    assert len(pd.read_csv(tmp_path / "results" / "override_log.csv")) == 30


# --- fix round 1 ----------------------------------------------------------------


def test_gold_uses_effective_max_b():
    body = synth.step1(cats=["fabricated", "misrepresented"], checks=["citation"], imposed="mentioned")
    ch = {"fabricated": True, "misrepresented": True, "false_quote": False}
    r1 = [synth.record("aj", "s", "D1", "blind", "t", body), synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t", body), synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    g = _run(r1, r2).gold.iloc[0]
    assert g.b_max_level == "citation" and not bool(g.states_duty) and g.mismatch is None
    g2 = _run(r1, r2, mentioned_counts_as_duty=True).gold.iloc[0]
    assert bool(g2.states_duty) and bool(g2.mismatch) is True


def test_core_a_resolutions_are_ignored_and_listed():
    r1, r2 = _disagreeing_pair()
    res = _res([("D1", "b_checks", '["existence"]'), ("D1", "a_misrepresented", "false")])
    out = _run(r1, r2, res)
    assert bool(out.gold.iloc[0].a_misrepresented) is True          # overrule rule, not the resolution
    assert out.summary["ignored_core_a_resolutions"] == ["D1 / a_misrepresented"]
    assert any("IGNORED" in w for w in out.summary["warnings"])
    assert "D1 / a_misrepresented" in R.render_summary_md(out.summary)


def test_a_only_fills_supporting_sentence_from_blind_tables():
    r1, r2 = _disagreeing_pair()
    out = R.reconcile("flagged_review", A.records_to_table(r1), A.records_to_table(r2), A.charlotin_table(r1),
                      A.charlotin_table(r2), None, coder_1="aj", coder_2="benji", a_only=True)
    row = out.override_log[out.override_log.category == "misrepresented"].iloc[0]
    assert "aj: court sentence about misrepresented" in row.supporting_sentence
    assert "benji: court sentence about misrepresented" in row.supporting_sentence
    assert out.gold.iloc[0].resolution_source == "a_only"
    # without Step-1 tables the sentence is simply empty
    out2 = R.reconcile("flagged_review", None, None, A.charlotin_table(r1), A.charlotin_table(r2), None,
                       coder_1="aj", coder_2="benji", a_only=True)
    assert out2.override_log.supporting_sentence.eq("").all()


def test_cannot_determine_with_core_category_is_reported_not_blocking():
    ch = {"fabricated": True, "misrepresented": False, "false_quote": False}
    body = synth.step1(cats=["cannot_determine"])
    r1 = [synth.record("aj", "s", "D1", "blind", "t", body), synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t", body), synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))]
    out = _run(r1, r2)
    g = out.gold.iloc[0]
    assert bool(g.a_cannot_determine) and bool(g.a_fabricated)
    assert out.summary["cannot_determine_with_core_a"] == ["D1"]
    assert any("cannot_determine" in w for w in out.summary["warnings"])


def test_a_by_discussion_refused_below_trigger_and_used_above():
    # below trigger: _disagreeing_pair has no rejects
    r1, r2 = _disagreeing_pair()
    with pytest.raises(R.FallbackNotAllowed):
        _run(r1, r2, _res([("D1", "b_checks", '["existence"]')]), a_by_discussion=True)
    # an explicit pooled trigger result overrides the set's own
    with pytest.raises(R.FallbackNotAllowed):
        r1c, r2c = _combo_set()
        _run(r1c, r2c, a_by_discussion=True, trigger_exceeded=False)
    # above trigger (combo set: 25% overruled); coders' blind A agree (fabricated only) -> gold A from blind A
    r1c, r2c = _combo_set()
    out = _run(r1c, r2c, a_by_discussion=True)
    gold = out.gold.set_index("decision_id")
    for i in range(len(COMBOS)):
        assert bool(gold.loc[f"D{i}", "a_fabricated"]) is True
        assert bool(gold.loc[f"D{i}", "a_misrepresented"]) is False and bool(gold.loc[f"D{i}", "a_false_quote"]) is False
    assert "discussion" in out.summary["a_source"]
    assert out.summary["n_gold_a_differs_from_overrule"] > 0
    assert out.override_log["overruled"].sum() == 6       # log still shows the overrule rule


def test_a_by_discussion_requires_core_a_resolutions():
    ch = {"fabricated": True, "misrepresented": True, "false_quote": True}
    r1 = [synth.record("aj", "s", "D1", "blind", "t", synth.step1(cats=["fabricated"])),
          synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {"misrepresented": "reject", "false_quote": "reject"}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t", synth.step1(cats=["fabricated", "misrepresented"])),
          synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {"misrepresented": "reject", "false_quote": "reject"}))]
    with pytest.raises(R.UnresolvedDisagreements, match="D1 / a_misrepresented"):
        _run(r1, r2, a_by_discussion=True)
    out = _run(r1, r2, _res([("D1", "a_misrepresented", "true")]), a_by_discussion=True)
    g = out.gold.iloc[0]
    assert bool(g.a_misrepresented) is True and bool(g.a_false_quote) is False and g.resolution_source == "discussion"
    assert out.summary["ignored_core_a_resolutions"] == []


def _write_pair(subs: Path, set_name: str, n: int, seed: int, prefix: str):
    r1, r2, _ = synth.simulated_pair(n, seed=seed, set_name=set_name)
    for recs in (r1, r2):
        for r in recs:
            r["decision_id"] = prefix + r["decision_id"]
    synth.write_submission(subs / f"aj_{set_name}.jsonl", r1)
    synth.write_submission(subs / f"benji_{set_name}.jsonl", r2)


def _resolve_all(path: Path):
    dis = pd.read_csv(path, dtype=str, keep_default_na=False)
    req = dis.resolution_required == "True"
    dis.loc[req, "resolution"] = "=aj"
    dis.loc[req, "resolution_rationale"] = "agreed after discussion"
    dis.to_csv(path, index=False)


def test_script_09_topups_pooled(tmp_path, monkeypatch):
    """D-042: --set validation30 covers validation30 + every top-up, one gold file per set."""
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "validation30", 8, 11, "V")
    _write_pair(tmp_path / "subs", "validation_topup1", 5, 12, "T")
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    pooled = tmp_path / "agreement" / "validation30" / "disagreements.csv"
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 2
    _resolve_all(pooled)
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    g30 = pd.read_parquet(tmp_path / "processed" / "gold_validation30.parquet")
    gt1 = pd.read_parquet(tmp_path / "processed" / "gold_validation_topup1.parquet")
    assert len(g30) == 8 and len(gt1) == 5 and set(gt1["set"]) == {"validation_topup1"}
    log = pd.read_csv(tmp_path / "results" / "override_log.csv")
    assert len(log) == 13 * 3 and set(log["set"]) == {"validation30", "validation_topup1"}
    ps = json.loads((tmp_path / "results" / "override_summary_validation30.json").read_text())
    assert ps["overall"]["pairs"] == 39 and ps["sets_pooled"] == ["validation30", "validation_topup1"]
    assert "rate_is_informational" not in ps["overall"]
    assert (tmp_path / "results" / "override_summary_validation_topup1.json").exists()
    # a single top-up set can also be reconciled on its own (after scripts/08 for it)
    assert m08.main(["--set", "validation_topup1", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation_topup1" / "disagreements.csv")
    assert m09.main(["--set", "validation_topup1", "--config", str(cfgp)]) == 0


def test_script_09_pilot20_is_not_pooled(tmp_path, monkeypatch):
    """D-042: pilot20 is calibration only; validation30's gold never includes it."""
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "pilot20", 5, 3, "P")
    _write_pair(tmp_path / "subs", "validation30", 7, 4, "V")
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation30" / "disagreements.csv")
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    assert not (tmp_path / "processed" / "gold_pilot20.parquet").exists()
    summ = json.loads((tmp_path / "results" / "override_summary_validation30.json").read_text())
    assert summ["overall"]["pairs"] == 7 * 3
    for retired in (["--set", "validation30", "--include-topups"], ["--set", "validation30", "--no-topups"]):
        with pytest.raises(SystemExit):
            m09.main(retired + ["--config", str(cfgp)])


@pytest.mark.parametrize("bad", ["validation_topup", "validation_topup0", "topup1", "gold"])
def test_script_09_rejects_unknown_set_names(tmp_path, bad):
    m09 = _load_script("09_reconcile.py")
    with pytest.raises(SystemExit) as ei:
        m09.main(["--set", bad, "--config", str(tmp_path / "missing.yaml")])
    assert ei.value.code == 2


def test_script_09_a_by_discussion_refused_below_trigger(tmp_path, monkeypatch):
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    r1, r2 = _disagreeing_pair()
    for recs, c in ((r1, "aj"), (r2, "benji")):
        for r in recs:
            r["set"] = "validation30"
        synth.write_submission(tmp_path / "subs" / f"{c}_validation30.jsonl", recs)
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation30" / "disagreements.csv")
    assert m09.main(["--set", "validation30", "--a-by-discussion", "--config", str(cfgp)]) == 2
    assert not (tmp_path / "processed" / "gold_validation30.parquet").exists()
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0


def test_script_09_reads_only_submissions(tmp_path, monkeypatch):
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "validation30", 6, 3, "V")
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation30" / "disagreements.csv")
    for decoy in (tmp_path / "coding" / "local" / "aj" / "validation30.jsonl", tmp_path / "llm_runs" / "r" / "outputs.jsonl"):
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_text("not json\n")
    opened: list[str] = []
    real_open = open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)
    monkeypatch.setattr("builtins.open", spy)
    real_read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (opened.append(str(self)), real_read_bytes(self))[1])
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    reads = [p for p in opened if p.endswith((".jsonl", ".sha256"))]
    assert reads and all(str(tmp_path / "subs") in p for p in reads), reads
    assert not any(("coding/local" in p or "llm_runs" in p) for p in opened)


# --- fix round 2 ----------------------------------------------------------------


def _setup_v30_and_topup(tmp_path, monkeypatch):
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)
    cfgp = write_cfg(tmp_path)
    _write_pair(tmp_path / "subs", "validation30", 8, 11, "V")
    return m08, m09, cfgp


def test_per_set_resolutions_carry_into_pooled_file(tmp_path, monkeypatch):
    m08, m09, cfgp = _setup_v30_and_topup(tmp_path, monkeypatch)
    # workflow: resolve validation30 first ...
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    v30 = tmp_path / "agreement" / "validation30" / "disagreements.csv"
    _resolve_all(v30)
    n_res = int((pd.read_csv(v30, dtype=str, keep_default_na=False).resolution != "").sum())
    assert n_res > 0
    # ... then a top-up arrives; its own report is resolved too ...
    _write_pair(tmp_path / "subs", "validation_topup1", 5, 12, "T")
    assert m08.main(["--set", "validation_topup1", "--config", str(cfgp)]) == 0
    t1 = tmp_path / "agreement" / "validation_topup1" / "disagreements.csv"
    _resolve_all(t1)
    n_t1 = int((pd.read_csv(t1, dtype=str, keep_default_na=False).resolution != "").sum())
    # ... and re-running validation30 (now with the top-up) keeps both sets' resolutions
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    pooled = pd.read_csv(v30, dtype=str, keep_default_na=False)
    assert int((pooled.loc[pooled.set == "validation30", "resolution"] != "").sum()) == n_res
    assert int((pooled.loc[pooled.set == "validation_topup1", "resolution"] != "").sum()) == n_t1
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0


def test_conflicting_resolutions_refused_in_08_and_09(tmp_path, monkeypatch):
    m08, m09, cfgp = _setup_v30_and_topup(tmp_path, monkeypatch)
    _write_pair(tmp_path / "subs", "validation_topup1", 5, 12, "T")
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    pooled_p = tmp_path / "agreement" / "validation30" / "disagreements.csv"
    _resolve_all(pooled_p)
    pooled = pd.read_csv(pooled_p, dtype=str, keep_default_na=False)
    row = pooled[(pooled.set == "validation_topup1") & (pooled.resolution_required == "True")].iloc[0]
    # a different resolution for the same decision/field in the top-up's own file
    t1 = tmp_path / "agreement" / "validation_topup1"
    t1.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"decision_id": row.decision_id, "field": row.field, "resolution": "=benji",
                   "resolution_rationale": "other"}]).to_csv(t1 / "disagreements.csv", index=False)
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 2
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 1
    # identical resolution is fine
    pd.DataFrame([{"decision_id": row.decision_id, "field": row.field, "resolution": "=aj",
                   "resolution_rationale": "same"}]).to_csv(t1 / "disagreements.csv", index=False)
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0


def test_combine_resolution_sources():
    a = pd.DataFrame([{"decision_id": "D1", "field": "b_checks", "resolution": "=aj", "resolution_rationale": "x"},
                      {"decision_id": "D2", "field": "b_checks", "resolution": "", "resolution_rationale": ""}])
    b = pd.DataFrame([{"decision_id": "D1", "field": "b_checks", "resolution": "=aj", "resolution_rationale": "y"},
                      {"decision_id": "D2", "field": "b_checks", "resolution": "NA", "resolution_rationale": "z"}])
    out = A.combine_resolution_sources({"a": a, "b": b, "none": None})
    assert dict(zip(out.decision_id, out.resolution)) == {"D1": "=aj", "D2": "NA"}
    assert A.combine_resolution_sources({"a": None}) is None
    with pytest.raises(A.ResolutionConflict, match="D1 / b_checks"):
        A.combine_resolution_sources({"a": a, "c": b.assign(resolution="=benji")})


def test_09_validation30_includes_topups_once_they_exist(tmp_path, monkeypatch):
    """The gold set cannot depend on which command ran last: --set validation30 always covers the top-ups."""
    m08, m09, cfgp = _setup_v30_and_topup(tmp_path, monkeypatch)
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation30" / "disagreements.csv")
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0      # no top-ups yet
    assert not (tmp_path / "processed" / "gold_validation_topup1.parquet").exists()
    _write_pair(tmp_path / "subs", "validation_topup1", 5, 12, "T")
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 2      # top-up rows not resolved yet
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    _resolve_all(tmp_path / "agreement" / "validation30" / "disagreements.csv")
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    assert len(pd.read_parquet(tmp_path / "processed" / "gold_validation_topup1.parquet")) == 5
    with pytest.raises(SystemExit):
        m09.main(["--set", "validation_topup1", "--a-by-discussion", "--config", str(cfgp)])


def test_pooled_trigger_on_validation30_and_topups():
    """D-042: the D-011a trigger is decided on validation30 + top-ups together."""
    r1, r2 = _combo_set()                     # 25% overruled
    v30 = _run(r1, r2)
    assert v30.summary["overall"]["trigger_exceeded"] is True
    clean = pd.DataFrame([dict(r, set="validation_topup1", overruled=False, n_reject=0, final_value=r["charlotin_value"],
                               decision_id="T" + r["decision_id"]) for r in v30.override_log.to_dict("records")] * 3)
    pooled_log = pd.concat([v30.override_log, clean], ignore_index=True)    # pooled rate 6.25%
    ps = R.override_summary(pooled_log, "validation30", 0.20)
    assert ps["overall"]["overrule_rate"] == pytest.approx(6 / 96)
    assert ps["overall"]["trigger_exceeded"] is False
    md = R.render_summary_md(dict(ps, n_decisions=32, sets_pooled=["validation30", "validation_topup1"]))
    assert "validation30 + validation_topup1" in md and "not exceeded" in md and "for information only" not in md


def test_08_report_trigger_on_validation30_and_topups(tmp_path, monkeypatch):
    m08, m09, cfgp = _setup_v30_and_topup(tmp_path, monkeypatch)
    _write_pair(tmp_path / "subs", "validation_topup1", 5, 12, "T")
    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    m = json.loads((tmp_path / "agreement" / "validation30" / "metrics.json").read_text())
    assert "trigger" not in m["step2_charlotin"] and m["step2_charlotin"]["overall"]["pairs"] == 13 * 3
    rep = (tmp_path / "agreement" / "validation30" / "report.md").read_text()
    assert f"of {13 * 3} decision-category pairs" in rep and "for information only" not in rep
    assert "kappa undefined (of 200)" in rep
    for c in S.CORE_CATEGORIES:
        assert "kappa_bootstrap_undefined_reps" in m["step2_charlotin"][c]


# --- D-036 notes tags ----------------------------------------------------------


@pytest.mark.parametrize("notes, exp", [
    ("", (False, False)),
    (None, (False, False)),
    ("[derivative_decision] appeal of a 2024 sanction", (True, False)),
    ("see A10 [DERIVATIVE_DECISION]", (True, False)),
    ("[Duty_Implied_Only] court only describes errors", (False, True)),
    ("[duty_implied_only][derivative_decision]", (True, True)),
    ("x [ derivative_decision ] y [duty_implied_only]", (True, True)),
    ("derivative_decision without brackets; duty implied only", (False, False)),
])
def test_notes_tags_matching(notes, exp):
    t = R.notes_tags(notes)
    assert (t["derivative_decision"], t["duty_implied_only"]) == exp


def _tag_set(n1: dict[str, str], n2: dict[str, str], ids=("D1", "D2", "D3", "D4")):
    r1, r2 = [], []
    ch = {c: c == "fabricated" for c in S.CORE_CATEGORIES}
    for d in ids:
        for coder, notes, out in (("aj", n1, r1), ("benji", n2, r2)):
            body = synth.step1(cats=["fabricated"], checks=["none_stated"])
            body["other"]["notes"] = notes.get(d, "")
            out.append(synth.record(coder, "validation30", d, "blind", "t1", body))
            out.append(synth.record(coder, "validation30", d, "reveal", "t2", synth.reveal_body(ch, {})))
    return r1, r2


def test_gold_tags_true_if_either_coder_tagged():
    n1 = {"D1": "[derivative_decision]", "D3": "[duty_implied_only] and [Derivative_Decision]"}
    n2 = {"D2": "obvious duty [DUTY_IMPLIED_ONLY]", "D3": "[duty_implied_only]"}
    out = _run(*_tag_set(n1, n2))
    g = out.gold.set_index("decision_id")
    assert list(out.gold.columns) == list(S.GOLD_COLUMNS)
    assert g.derivative_decision.to_dict() == {"D1": True, "D2": False, "D3": True, "D4": False}
    assert g.duty_implied_only.to_dict() == {"D1": False, "D2": True, "D3": True, "D4": False}
    assert out.summary["notes_tags"] == {"derivative_decision": 2, "duty_implied_only": 2}
    assert "`[derivative_decision]` n = 2" in R.render_summary_md(out.summary)


def test_gold_tags_use_latest_blind_record():
    r1, r2 = _tag_set({"D1": "[derivative_decision]"}, {})
    # a later blind save by aj removes the tag
    body = synth.step1(cats=["fabricated"], checks=["none_stated"])
    r1.append(synth.record("aj", "validation30", "D1", "blind", "t1b", body))
    g = _run(r1, r2).gold.set_index("decision_id")
    assert bool(g.loc["D1", "derivative_decision"]) is False


def test_gold_tags_a_only_mode():
    r1, r2 = _tag_set({"D1": "[derivative_decision]"}, {"D2": "[duty_implied_only]"})
    out = R.reconcile("flagged_review", A.records_to_table(r1), A.records_to_table(r2), A.charlotin_table(r1),
                      A.charlotin_table(r2), None, coder_1="aj", coder_2="benji", a_only=True)
    g = out.gold.set_index("decision_id")
    assert bool(g.loc["D1", "derivative_decision"]) and bool(g.loc["D2", "duty_implied_only"])
    out2 = R.reconcile("flagged_review", None, None, A.charlotin_table(r1), A.charlotin_table(r2), None,
                       coder_1="aj", coder_2="benji", a_only=True)
    assert not out2.gold.derivative_decision.any() and not out2.gold.duty_implied_only.any()
