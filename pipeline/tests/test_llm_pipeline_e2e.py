"""End-to-end tests of scripts 10-13 with MockClient (spec section 10). No network, no cost.

Covers: valid output; invalid JSON then retry; missing evidence then retry; evidence not
found then re-queue then unresolved; validation-set guard; cost-approval requirement;
budget stop; full-run gate (refusal, PASS, override); never re-sending a logged call;
cost estimation; LLM-vs-gold gate file; flagged-review construction.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "llm"))
import llm_project as P  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import llm_label as L  # noqa: E402
from mismatch.llm_client import ErrorMockClient, MockAPIError, MockClient, SpendLedger, Usage  # noqa: E402
from mismatch.schemas import GOLD_COLUMNS, SAMPLE_COLUMNS, STRATA_COLUMNS  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S10, S11, S12, S13 = (_script(n) for n in ("10_llm_label.py", "11_check_evidence.py", "12_llm_vs_gold.py",
                                            "13_flag_for_review.py"))


@pytest.fixture
def proj(tmp_path):
    cfg = P.build_project(tmp_path)
    return tmp_path, cfg


def run10(root, cfg, argv, client=None, out=None):
    out = out if out is not None else []
    code = S10.main(argv, cfg=cfg, root=root, client=client, echo=out.append, sleep=lambda s: None)
    return code, out


def run_dir_of(root, out):
    for line in out:
        if line.startswith("Run directory: "):
            return Path(line.split("Run directory: ")[1].split(". Next")[0])
    raise AssertionError("no run directory in output:\n" + "\n".join(out))


def outputs(rd):
    return [json.loads(l) for l in (rd / "outputs.jsonl").read_text().splitlines()]


def final(rd):
    return {r["decision_id"]: r for r in (json.loads(l) for l in (rd / "final.jsonl").read_text().splitlines())}


# --------------------------------------------------------------------------- labelling


def test_valid_output_run_dir_frozen_and_no_ledger_for_mock(proj):
    root, cfg = proj
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_t1"], client=mc)
    assert code == 0, out
    rd = root / "llm_runs" / "MOCK_t1"
    outs = outputs(rd)
    assert [o["decision_id"] for o in outs] == ["101", "102", "103"]
    assert all(o["status"] == "ok" and o["valid_json"] and o["attempt"] == 1 for o in outs)
    meta = json.loads((rd / "run.json").read_text())
    hashes = json.loads((rd / "frozen" / "hashes.json").read_text())
    assert meta["rulebook_sha256"] == hashes["rulebook_sha256"] and meta["mock"] is True
    assert meta["prompt_version"] == "label_v3"
    assert (rd / "frozen" / "rulebook.md").read_text() == (root / "docs" / "rulebook.md").read_text()
    assert (rd / "frozen" / "instrument.md").read_text() == L.shared_instrument((root / "docs" / "rulebook.md").read_text())
    # labels are the app's record for the model's answers; the raw answer is kept alongside
    assert all(o["labels"]["other"]["form"] == "simple_v1" and o["answer"]["answers"] for o in outs)
    assert len((rd / "calls.jsonl").read_text().splitlines()) == 3
    assert not (root / "results" / "llm_spend.csv").exists()  # mock runs never touch the ledger
    # resume: nothing re-sent
    mc2 = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_t1"], client=mc2)
    assert code == 0 and mc2.calls == []
    assert any("3 already labelled" in l for l in out)


def test_rulebook_change_after_start_uses_frozen_copy(proj):
    root, cfg = proj
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_f", "--limit", "1"],
          client=MockClient(default=P.charlotin_consistent))
    rb = root / "docs" / "rulebook.md"
    rb.write_text("CHANGED RULEBOOK\n" + rb.read_text())
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_f"], client=mc)
    assert code == 0 and any("frozen copies" in l for l in out), out
    assert all("CHANGED RULEBOOK" not in r.system_blocks[0]["text"] for r in mc.calls)


def test_invalid_json_then_retry_then_invalid_twice(proj):
    root, cfg = proj
    mc = MockClient(script={"101": ["{not json", P.answer(["fabricated"])],
                            "102": ["garbage", "still garbage"]}, default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_j"], client=mc)
    assert code == 0
    outs = {o["decision_id"]: o for o in outputs(root / "llm_runs" / "MOCK_j")}
    assert outs["101"]["status"] == "ok" and outs["101"]["attempt"] == 2
    assert outs["102"]["status"] == "invalid" and outs["102"]["attempt"] == 2 and not outs["102"]["valid_json"]
    assert outs["102"]["labels"] == {} and "invalid JSON" in outs["102"]["problems"][0]
    retry_req = [r for r in mc.calls if r.metadata["decision_id"] == "101"][1]
    assert "Correction required" in retry_req.user_text and "invalid JSON" in retry_req.user_text
    assert len(mc.calls) == 5


def test_missing_required_evidence_triggers_retry(proj):
    root, cfg = proj
    mc = MockClient(script={"101": [P.answer(["fabricated"], fab_quote=""), P.answer(["fabricated"])]},
                    default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_m"], client=mc)
    outs = {o["decision_id"]: o for o in outputs(root / "llm_runs" / "MOCK_m")}
    assert outs["101"]["status"] == "ok" and outs["101"]["attempt"] == 2
    second = [r for r in mc.calls if r.metadata["decision_id"] == "101"][1]
    assert "evidence.a_fabricated is empty" in second.user_text


# --------------------------------------------------------------------------- evidence check


def test_evidence_not_found_requeue_then_resolved_or_unresolved(proj):
    root, cfg = proj
    invented = "The court held that counsel fabricated twelve separate cases from whole cloth."
    mc = MockClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)],
                            "102": [P.answer(["misrepresented"], mis_quote=invented)]},
                    default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_e"], client=mc)
    rd = root / "llm_runs" / "MOCK_e"

    # check only: re-queue pending, no final.jsonl
    out: list[str] = []
    code = S11.main(["--run", "MOCK_e"], cfg=cfg, root=root, echo=out.append)
    assert code == 4 and not (rd / "final.jsonl").exists()
    pend = list(csv.DictReader(open(rd / "requeue_pending.csv")))
    assert {p["decision_id"] for p in pend} == {"101", "102"}

    # re-queue: 101 fixed on the re-queue, 102 invents again -> unresolved
    mc2 = MockClient(script={"101": [P.answer(["fabricated"])],
                             "102": [P.answer(["misrepresented"], mis_quote=invented)]})
    out = []
    code = S11.main(["--run", "MOCK_e"], cfg=cfg, root=root, client=mc2, echo=out.append)
    assert code == 0, out
    assert len(mc2.calls) == 2
    rq = mc2.calls[0]
    assert "could not be accepted" in rq.user_text and invented in rq.user_text and "[not found]" in rq.user_text
    assert "evidence.a_fabricated" in rq.user_text  # named by the question the model answered
    f = final(rd)
    assert f["101"]["requeued"] and f["101"]["evidence_check"]["variable_a.evidence.fabricated"] == "exact"
    assert f["101"]["unresolved_paths"] == [] and f["101"]["attempt"] == 2
    assert f["102"]["evidence_check"]["variable_a.evidence.misrepresented"] == "unresolved"
    assert f["102"]["labels"]["variable_a"]["evidence"]["misrepresented"] == invented  # never silently fixed
    assert f["103"]["requeued"] is False and set(f["103"]["evidence_check"].values()) == {"exact"}
    rep = json.loads((rd / "evidence_report.json").read_text())
    assert rep["n_decisions_requeued"] == 2 and rep["n_unresolved_labels"] == 1
    assert rep["n_decisions_with_unresolved"] == 1 and rep["initial_label_methods"]["not_found"] == 2

    # running 11 again re-queues nothing (each decision is re-queued at most once)
    mc3 = MockClient(default=P.charlotin_consistent)
    assert S11.main(["--run", "MOCK_e"], cfg=cfg, root=root, client=mc3, echo=lambda s: None) == 0
    assert mc3.calls == []


def test_skip_requeue_marks_unresolved_without_calls(proj):
    root, cfg = proj
    mc = MockClient(script={"101": [P.answer(["fabricated"], fab_quote="Never said this at all in the text.")]},
                    default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_s"], client=mc)
    assert S11.main(["--run", "MOCK_s", "--skip-requeue"], cfg=cfg, root=root, echo=lambda s: None) == 0
    f = final(root / "llm_runs" / "MOCK_s")
    assert f["101"]["unresolved_paths"] == ["variable_a.evidence.fabricated"] and not f["101"]["requeued"]


# --------------------------------------------------------------------------- guards and cost


def test_validation_guard_refuses_before_any_call(proj):
    root, cfg = proj
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "validation30", "--mock"], client=mc)
    assert code == 2 and mc.calls == [] and "both human submissions" in out[-1]
    assert not (root / "llm_runs").exists()
    P.add_validation_submissions(root)
    code, out = run10(root, cfg, ["--set", "validation30", "--run-id", "MOCK_v"], client=mc)
    assert code == 0 and len(mc.calls) == 2


def test_paid_run_requires_approval_and_estimate(proj):
    root, cfg = proj
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20"], client=paid)
    assert code == 2 and paid.calls == [] and "--approve-cost" in out[-1]
    code, out = run10(root, cfg, ["--set", "pilot20", "--approve-cost", "0.001"], client=paid)
    assert code == 2 and paid.calls == [] and "below the estimate" in out[-1]
    assert any(l.startswith("Cost estimate for these 3 calls") for l in out)


def test_paid_run_writes_ledger_and_budget_stop_mid_run(proj):
    root, cfg = proj
    # each call costs 5000*2/1e6 + 1500*10/1e6 = $0.025 (fixed fake usage)
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "paid1", "--approve-cost", "0.05"], client=paid)
    assert code == 3, out
    assert len(paid.calls) == 2 and any(l.startswith("STOPPED") for l in out)
    rows = SpendLedger(root / "results" / "llm_spend.csv").rows()
    assert [r["calls"] for r in rows] == ["1", "1"]           # one row per paid call (M2)
    assert sum(float(r["estimated_cost_usd"]) for r in rows) == pytest.approx(0.05)
    assert float(rows[-1]["cumulative_cost_usd"]) == pytest.approx(0.05)
    # resume with a new approval: only the remaining decision is called
    paid2 = P.PaidFakeClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "paid1", "--approve-cost", "0.05"], client=paid2)
    assert code == 0 and len(paid2.calls) == 1
    rows = SpendLedger(root / "results" / "llm_spend.csv").rows()
    assert float(rows[-1]["cumulative_cost_usd"]) == pytest.approx(0.075)


def test_project_budget_exhausted_stops_before_any_call(proj):
    root, cfg = proj
    SpendLedger(root / "results" / "llm_spend.csv").append("old", "label", "claude-sonnet-5-5", 1, Usage(), 29.999, 30.0)
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--approve-cost", "5"], client=paid)
    assert code == 3 and paid.calls == []


def test_batch_mode_mock(proj):
    root, cfg = proj
    mc = MockClient(script={"101": ["{bad"]}, default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--batch", "--run-id", "MOCK_b"], client=mc)
    assert code == 0
    rd = root / "llm_runs" / "MOCK_b"
    assert (rd / "batch_label_round0.json").exists() and (rd / "batch_label_round1.json").exists()
    outs = {o["decision_id"]: o for o in outputs(rd)}
    assert all(o["status"] == "ok" for o in outs.values()) and outs["101"]["attempt"] == 2
    assert json.loads((rd / "batch_label_round0.json").read_text())["status"] == "collected"


def test_full_run_gate_refuses_then_override_then_pass(proj):
    root, cfg = proj
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "full", "--mock"], client=mc)
    assert code == 2 and mc.calls == [] and "gate has not passed" in out[-1]
    code, out = run10(root, cfg, ["--set", "full", "--run-id", "MOCK_full_o", "--override-gate", "test override"],
                      client=mc)
    assert code == 0 and len(mc.calls) == 2
    meta = json.loads((root / "llm_runs" / "MOCK_full_o" / "run.json").read_text())
    assert meta["gate"]["result"] == "OVERRIDDEN" and meta["gate"]["override_reason"] == "test override"
    assert (root / "results" / "llm_gate_overrides.jsonl").exists()
    # a PASS gate for the same model/prompt/rulebook/request settings on the gate set lets the run through
    _write_pass_gate(root, cfg)
    code, out = run10(root, cfg, ["--set", "full", "--run-id", "MOCK_full_p"], client=mc)
    assert code == 0
    assert json.loads((root / "llm_runs" / "MOCK_full_p" / "run.json").read_text())["gate"]["result"] == "PASS"


def test_estimate_cost_makes_no_calls_and_writes_file(proj):
    root, cfg = proj
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--estimate-cost"], client=mc)
    assert code == 0 and mc.calls == []
    text = "\n".join(out)
    assert "ESTIMATE" in text and "| pilot20 | 3 | 3 | interactive" in text and "| full | 2 | 2 | batch" in text
    assert list((root / "results" / "cost").glob("estimate_*.md"))


def test_estimate_from_measured_run(proj):
    root, cfg = proj
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "pilot_real", "--approve-cost", "1"], client=paid)
    est = L.estimate_costs(cfg, L.Paths(root, cfg), from_run="pilot_real")
    rows = {r["set"]: r for r in est["rows"]}
    assert rows["validation30"]["per_call_usd"] == pytest.approx(0.025)  # measured fixed usage
    assert rows["full"]["per_call_usd"] == pytest.approx(0.0125)       # batch discount
    assert est["measured"]["calls_per_decision"] == 1.0
    with pytest.raises(L.GuardError, match="mock"):
        run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_x", "--limit", "1"],
              client=MockClient(default=P.charlotin_consistent))
        L.estimate_costs(cfg, L.Paths(root, cfg), from_run="MOCK_x")


# --------------------------------------------------------------------------- 12 and 13


def _gold(root, ids_labels):
    rows = []
    for did, lab in ids_labels.items():
        r = A.step1_to_row(did, lab)
        rows.append({c: r.get(c) for c in GOLD_COLUMNS if c in r} | {"set": "validation30", "decision_id": did})
    df = pd.DataFrame(rows)
    for c in ("b_checks", "b_duty_source", "sanction_type"):
        df[c] = df[c].map(json.dumps)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / "data" / "processed" / "gold_validation30.parquet", index=False)


def test_llm_vs_gold_writes_gate_but_mock_never_updates_latest(proj):
    root, cfg = proj
    P.add_validation_submissions(root)
    run10(root, cfg, ["--set", "validation30", "--run-id", "MOCK_val"], client=MockClient(default=P.charlotin_consistent))
    S11.main(["--run", "MOCK_val"], cfg=cfg, root=root, echo=lambda s: None)
    _gold(root, {"104": P.record(["fabricated"]), "105": P.record(["misrepresented"])})
    out: list[str] = []
    assert S12.main(["--run", "MOCK_val"], cfg=cfg, root=root, echo=out.append) == 2  # mock refused
    code = S12.main(["--run", "MOCK_val", "--allow-mock"], cfg=cfg, root=root, echo=out.append)
    gd = root / "results" / "llm_vs_gold"
    g = json.loads((gd / "MOCK_val" / "gate.json").read_text())
    assert g["mock"] is True and g["overall"] in ("PASS", "FAIL") and code in (0, 1)
    assert any(r["statistic"] == "LLM coverage of gold set" and r["result"] == "PASS" for r in g["rows"])
    assert (gd / "MOCK_val" / "report.md").exists() and (gd / "MOCK_val" / "metrics.json").exists()
    assert not (gd / L.GATE_LATEST).exists()


def test_write_gate_file_overall_rule(proj, tmp_path):
    root, cfg = proj
    paths = L.Paths(root, cfg)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_g", "--limit", "1"],
          client=MockClient(default=P.charlotin_consistent))
    run = L.Run.open(paths, "MOCK_g")
    run.meta["mock"] = False  # simulate a real run for the file-writing rule only
    g = L.write_gate_file(paths, run, "validation30", [{"result": "PASS"}, {"result": "UNDEFINED"}])
    assert g["overall"] == "FAIL"
    g = L.write_gate_file(paths, run, "validation30", [{"result": "PASS"}, {"result": "PASS"}])
    assert g["overall"] == "PASS"
    assert json.loads((paths.gate_dir / L.GATE_LATEST).read_text())["overall"] == "PASS"


def _write_pass_gate(root, cfg, **over):
    paths = L.Paths(root, cfg)
    b = L.load_current_bundle(paths)
    gd = root / "results" / "llm_vs_gold"
    gd.mkdir(parents=True, exist_ok=True)
    g = {"run_id": "real", "overall": "PASS", "mock": False, "model": cfg["llm"]["model"],
         "prompt_sha256": b.prompt_sha256, "rulebook_sha256": b.rulebook_sha256, "set": "validation30",
         "gate_members": L.gate_member_sets(paths), "n_gold": 2,
         "request_config_sha256": L.request_config_sha256(L.request_config(cfg, cfg["llm"]["model"])), **over}
    (gd / L.GATE_LATEST).write_text(json.dumps(g))


def test_flagged_review_set(proj):
    root, cfg = proj
    # 106 agrees with Charlotin (fabricated); 107: LLM says misrepresented, Charlotin fabricated -> flagged
    mc = MockClient(script={"107": [P.answer(["misrepresented"])]}, default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "full", "--run-id", "MOCK_full", "--override-gate", "test"], client=mc)
    assert S11.main(["--run", "MOCK_full"], cfg=cfg, root=root, echo=lambda s: None) == 0
    assert S13.main(["--run", "MOCK_full"], cfg=cfg, root=root, echo=lambda s: None) == 2  # mock refused
    out: list[str] = []
    assert S13.main(["--run", "MOCK_full", "--allow-mock"], cfg=cfg, root=root, echo=out.append) == 0
    rd = root / "llm_runs" / "MOCK_full"
    df = pd.read_csv(rd / "flagged_review.csv", dtype={"decision_id": str})
    assert list(df.columns) == list(SAMPLE_COLUMNS)                    # decision_id, set, order only
    assert df["decision_id"].tolist() == ["107"] and df["set"].tolist() == ["flagged_review"]
    raw = (rd / "flagged_review.csv").read_text()
    assert "misrepresented" not in raw and "fabricated" not in raw and "llm_differs" not in raw
    st = pd.read_csv(rd / "flagged_review_strata.csv", dtype={"decision_id": str})
    assert list(st.columns) == list(STRATA_COLUMNS) and st.loc[0, "error_profile"] == "fabricated_only"
    man = pd.read_csv(rd / "flagged_review_manifest.csv", dtype={"decision_id": str})
    assert man.loc[0, "reasons"] == "llm_differs"                       # generic reason (D-030f)
    assert not (root / "data" / "samples" / "flagged_review.csv").exists()  # mock never writes real samples
    tab = pd.read_parquet(rd / "llm_labels.parquet")
    assert {"a_fabricated_unresolved", "a_misrepresented_unresolved", "a_false_quote_unresolved",
            "a_other_unresolved", "b_unresolved"} <= set(tab.columns)
    assert any("do not open" in l for l in out)


def test_flagged_review_real_run_blinding_layout(proj):
    """M7: real runs write the coder-facing sample + strata under data/samples and every LLM-derived
    file under llm_runs/<run_id>/, never results/ or data/processed/."""
    root, cfg = proj
    _write_pass_gate(root, cfg)
    paid = P.PaidFakeClient(script={"107": [P.answer(["misrepresented"])]}, default=P.charlotin_consistent)
    assert run10(root, cfg, ["--set", "full", "--run-id", "full_real", "--approve-cost", "1"], client=paid)[0] == 0
    assert S11.main(["--run", "full_real"], cfg=cfg, root=root, echo=lambda s: None) == 0
    out: list[str] = []
    assert S13.main(["--run", "full_real"], cfg=cfg, root=root, echo=out.append) == 0
    sdir, rd = root / "data" / "samples", root / "llm_runs" / "full_real"
    assert list(pd.read_csv(sdir / "flagged_review.csv").columns) == list(SAMPLE_COLUMNS)
    assert list(pd.read_csv(sdir / "flagged_review_strata.csv").columns) == list(STRATA_COLUMNS)
    assert (rd / "flagged_review_manifest.csv").exists() and (rd / "llm_labels.parquet").exists()
    assert not (root / "results" / "flagged_review_manifest.csv").exists()
    assert not (root / "data" / "processed" / "llm_labels.parquet").exists()
    assert any("llm_runs/full_real/llm_labels.parquet" in l for l in out)


def test_flagged_review_refuses_runs_with_different_fingerprints(proj):
    root, cfg = proj
    run10(root, cfg, ["--set", "full", "--run-id", "MOCK_a", "--override-gate", "t"],
          client=MockClient(default=P.charlotin_consistent))
    cfg_h = {**cfg, "llm": {**cfg["llm"], "model": "claude-haiku-5-5"}}
    run10(root, cfg_h, ["--set", "full", "--run-id", "MOCK_b", "--override-gate", "t"],
          client=MockClient(default=P.charlotin_consistent))
    for r in ("MOCK_a", "MOCK_b"):
        assert S11.main(["--run", r, "--skip-requeue"], cfg=cfg, root=root, echo=lambda s: None) == 0
    out: list[str] = []
    assert S13.main(["--run", "MOCK_a", "--run", "MOCK_b", "--allow-mock"], cfg=cfg, root=root, echo=out.append) == 2
    assert "model differs" in out[-1]


def test_build_flagged_review_includes_invalid_and_unresolved(proj):
    root, cfg = proj
    paths = L.Paths(root, cfg)
    finals = [
        {"decision_id": "106", "status": "invalid", "labels": {}, "run_id": "r"},
        {"decision_id": "107", "status": "ok", "labels": P.record(["fabricated"]), "run_id": "r",
         "unresolved_paths": ["variable_a.evidence.fabricated"]},
        {"decision_id": "101", "status": "invalid", "labels": {}, "run_id": "r"},  # hand-coded: never flagged
    ]
    sample, strata, man = L.build_flagged_review(paths, finals, seed=1)
    assert sorted(sample["decision_id"]) == ["106", "107"]
    assert strata["decision_id"].tolist() == sample["decision_id"].tolist()
    reasons = dict(zip(man["decision_id"], man["reasons"]))
    assert reasons["106"] == "invalid_output"
    assert reasons["107"] == "unresolved_evidence"
    assert sorted(sample["order"]) == [1, 2]


def test_llm_label_table_carries_unresolved_flags():
    finals = [{"decision_id": "1", "status": "ok", "labels": P.record(["fabricated", "misrepresented"]),
               "unresolved_paths": ["variable_a.evidence.misrepresented", "variable_b.evidence_parts.b_read"]},
              {"decision_id": "2", "status": "ok", "labels": P.record(["fabricated"]), "unresolved_paths": []},
              {"decision_id": "3", "status": "invalid", "labels": {}}]
    t = L.llm_label_table(finals).set_index("decision_id")
    assert list(t.index) == ["1", "2"]
    assert bool(t.loc["1", "a_misrepresented_unresolved"]) and not bool(t.loc["1", "a_fabricated_unresolved"])
    assert bool(t.loc["1", "b_unresolved"]) and not bool(t.loc["2", "b_unresolved"])


# --------------------------------------------------------------------------- fix round 1: blockers


def test_b1_mock_requeue_on_real_run_refused_and_vice_versa(proj):
    root, cfg = proj
    invented = "The court held that counsel fabricated twelve separate cases from whole cloth."
    paid = P.PaidFakeClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)]},
                            default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "real1", "--approve-cost", "1"], client=paid)
    out: list[str] = []
    assert S11.main(["--run", "real1", "--mock"], cfg=cfg, root=root, echo=out.append) == 2
    assert "fake labels into a real run" in out[-1] and not (root / "llm_runs" / "real1" / "final.jsonl").exists()
    with pytest.raises(L.GuardError, match="fake labels"):
        L.run_evidence_check(cfg, L.Paths(root, cfg), "real1", MockClient(default=P.charlotin_consistent))
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_m1"],
          client=MockClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)]},
                            default=P.charlotin_consistent))
    with pytest.raises(L.GuardError, match="paid calls into a mock run"):
        L.run_evidence_check(cfg, L.Paths(root, cfg), "MOCK_m1", P.PaidFakeClient(default=P.charlotin_consistent),
                             approve_cost=1.0)


def _gold_for(root, set_name, ids_labels):
    rows = []
    for did, lab in ids_labels.items():
        r = A.step1_to_row(did, lab)
        rows.append({c: r.get(c) for c in GOLD_COLUMNS if c in r} | {"set": set_name, "decision_id": did})
    df = pd.DataFrame(rows)
    for c in ("b_checks", "b_duty_source", "sanction_type"):
        df[c] = df[c].map(json.dumps)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / "data" / "processed" / f"gold_{set_name}.parquet", index=False)


def test_b2_only_the_gate_set_writes_gate_latest(proj):
    root, cfg = proj
    # pilot20 real run with a perfect gold: PASS, but never gate_latest
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "pil", "--approve-cost", "1"], client=paid)
    S11.main(["--run", "pil"], cfg=cfg, root=root, echo=lambda s: None)
    _gold_for(root, "pilot20", {"101": P.record(["fabricated"]), "102": P.record(["misrepresented"]),
                                "103": P.answer(["fabricated", "misrepresented"])})
    out: list[str] = []
    S12.main(["--run", "pil", "--set", "pilot20"], cfg=cfg, root=root, echo=out.append)
    gd = root / "results" / "llm_vs_gold"
    assert (gd / "pil" / "gate.json").exists() and not (gd / L.GATE_LATEST).exists()
    assert any("not the configured gate set" in l for l in out)
    # a validation30 run is not part of pilot20, and pilot20 is not part of the gate set
    assert S12.main(["--run", "pil"], cfg=cfg, root=root, echo=out.append) == 2
    # validation30 (the gate set when there are no top-ups): gate_latest written, unlocks the full run
    P.add_validation_submissions(root)
    run10(root, cfg, ["--set", "validation30", "--run-id", "val", "--approve-cost", "1"],
          client=P.PaidFakeClient(default=P.charlotin_consistent))
    S11.main(["--run", "val"], cfg=cfg, root=root, echo=lambda s: None)
    _gold_for(root, "validation30", {"104": P.record(["fabricated"]), "105": P.record(["misrepresented"])})
    S12.main(["--run", "val"], cfg=cfg, root=root, echo=lambda s: None)
    g = json.loads((gd / L.GATE_LATEST).read_text())
    assert g["gate_members"] == ["validation30"] and g["n_gold"] == 2 and g["request_config_sha256"]
    # the configured gate set changes (a top-up is drawn): the old gate no longer unlocks the full run
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        root / "data" / "samples" / "validation_topup1.csv", index=False)
    with pytest.raises(L.GuardError, match="configured gate set"):
        b = L.load_current_bundle(L.Paths(root, cfg))
        L.full_run_gate(L.Paths(root, cfg), cfg["llm"]["model"], b, None, g["request_config_sha256"])


def test_pooled_gate_over_validation30_and_topup(proj):
    root, cfg = proj
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        root / "data" / "samples" / "validation_topup1.csv", index=False)
    for s in ("validation30", "validation_topup1"):
        P.add_validation_submissions(root, s)
    for s, rid in (("validation30", "v30"), ("validation_topup1", "tu1")):
        assert run10(root, cfg, ["--set", s, "--run-id", rid, "--approve-cost", "1"],
                     client=P.PaidFakeClient(default=P.charlotin_consistent))[0] == 0
        S11.main(["--run", rid], cfg=cfg, root=root, echo=lambda x: None)
    _gold_for(root, "validation30", {"104": P.record(["fabricated"]), "105": P.record(["misrepresented"])})
    out: list[str] = []
    assert S12.main(["--run", "v30", "--run", "tu1"], cfg=cfg, root=root, echo=out.append) == 2  # top-up gold missing
    assert "gold_validation_topup1" in out[-1]
    _gold_for(root, "validation_topup1", {"106": P.record(["fabricated"])})
    S12.main(["--run", "v30", "--run", "tu1"], cfg=cfg, root=root, echo=out.append)
    g = json.loads((root / "results" / "llm_vs_gold" / L.GATE_LATEST).read_text())
    assert g["gate_members"] == ["validation30", "validation_topup1"] and g["n_gold"] == 3
    assert g["run_ids"] == ["v30", "tu1"]
    if g["overall"] == "PASS":
        b = L.load_current_bundle(L.Paths(root, cfg))
        assert L.full_run_gate(L.Paths(root, cfg), cfg["llm"]["model"], b, None,
                               g["request_config_sha256"])["result"] == "PASS"
    # the full run excludes the top-up decision
    assert L.set_ids(L.Paths(root, cfg), "full") == ["107"]


def test_script12_no_valid_labels_writes_fail_gate(proj):
    root, cfg = proj
    P.add_validation_submissions(root)
    run10(root, cfg, ["--set", "validation30", "--run-id", "MOCK_bad"],
          client=MockClient(default="{not json"))
    S11.main(["--run", "MOCK_bad"], cfg=cfg, root=root, echo=lambda s: None)
    _gold_for(root, "validation30", {"104": P.record(["fabricated"]), "105": P.record(["misrepresented"])})
    code = S12.main(["--run", "MOCK_bad", "--allow-mock"], cfg=cfg, root=root, echo=lambda s: None)
    g = json.loads((root / "results" / "llm_vs_gold" / "MOCK_bad" / "gate.json").read_text())
    assert code == 1 and g["overall"] == "FAIL" and g["rows"][0]["value"] == 0.0 and g["n_compared"] == 0


# --------------------------------------------------------------------------- fix round 1: majors


def test_m1_model_allow_list_enforced_and_logged(proj):
    root, cfg = proj
    cfg2 = {**cfg, "llm": {**cfg["llm"], "prices_usd_per_mtok": {**cfg["llm"]["prices_usd_per_mtok"],
                                                                 "claude-opus-5-5": {"input": 5, "output": 25}}}}
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg2, ["--set", "pilot20", "--model", "claude-opus-5-5"], client=mc)
    assert code == 2 and mc.calls == [] and "allow-model" in out[-1]
    code, out = run10(root, cfg2, ["--set", "pilot20", "--model", "claude-opus-5-5", "--run-id", "MOCK_op",
                                   "--allow-model", "claude-opus-5-5"], client=mc)
    assert code == 0 and len(mc.calls) == 3
    rd = root / "llm_runs" / "MOCK_op"
    ev = [json.loads(l) for l in (rd / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "model_outside_allow_list" and e["model"] == "claude-opus-5-5" for e in ev)
    assert json.loads((rd / "run.json").read_text())["allowed_model_override"] == "claude-opus-5-5"
    # the re-queue path enforces the allow-list again
    paths = L.Paths(root, cfg2)
    outs = [json.loads(l) for l in (rd / "outputs.jsonl").read_text().splitlines()]
    outs[0]["labels"]["variable_a"]["evidence"]["fabricated"] = "A sentence the court never wrote anywhere."
    (rd / "outputs.jsonl").write_text("".join(json.dumps(o) + "\n" for o in outs))
    with pytest.raises(L.GuardError, match="allow-model"):
        L.run_evidence_check(cfg2, paths, "MOCK_op", MockClient(default=P.charlotin_consistent))
    L.run_evidence_check(cfg2, paths, "MOCK_op", MockClient(default=P.charlotin_consistent),
                         allow_model="claude-opus-5-5", echo=lambda s: None)


def test_m2_interrupted_step_is_counted_by_next_guard(proj):
    root, cfg = proj

    class Interrupt(P.PaidFakeClient):
        def complete(self, req):
            if len(self.calls) >= 2:
                raise KeyboardInterrupt
            return super().complete(req)

    with pytest.raises(KeyboardInterrupt):
        run10(root, cfg, ["--set", "pilot20", "--run-id", "intr", "--approve-cost", "1"],
              client=Interrupt(default=P.charlotin_consistent))
    rows = SpendLedger(root / "results" / "llm_spend.csv").rows()
    assert len(rows) == 2 and sum(float(r["estimated_cost_usd"]) for r in rows) == pytest.approx(0.05)
    (root / "results" / "llm_spend.csv").unlink()   # even if the ledger is lost, calls.jsonl counts
    g = L._guard_for(L.Paths(root, cfg), cfg["llm"], 1.0, False, None)
    assert g.prior == pytest.approx(0.05)


def test_m3_uncollected_batch_reserved_in_next_run(proj):
    root, cfg = proj

    class Slow(P.PaidFakeClient):
        def poll_batch(self, bid):
            raise KeyboardInterrupt

    slow = Slow(default=P.charlotin_consistent)
    with pytest.raises(KeyboardInterrupt):
        run10(root, cfg, ["--set", "pilot20", "--run-id", "bat", "--batch", "--approve-cost", "1"], client=slow)
    st = json.loads((root / "llm_runs" / "bat" / "batch_label_round0.json").read_text())
    assert st["status"] == "submitted" and "poll_interrupted_at" in st
    rows = SpendLedger(root / "results" / "llm_spend.csv").rows()
    assert rows[-1]["step"].startswith("batch_pending:")
    paths = L.Paths(root, cfg)
    other = L._guard_for(paths, cfg["llm"], 1.0, False, None)
    assert other.pending == pytest.approx(st["worst_case_usd"])
    resumed = L._guard_for(paths, cfg["llm"], 1.0, False, paths.run_dir("bat"))
    assert resumed.pending == 0                      # the batch being resumed is not double-counted
    # resuming collects it and frees the reservation
    fresh = P.PaidFakeClient(default=P.charlotin_consistent)
    fresh._batches = slow._batches                   # the provider still holds the submitted batch
    assert run10(root, cfg, ["--set", "pilot20", "--run-id", "bat", "--batch", "--approve-cost", "1"],
                 client=fresh)[0] == 0
    assert fresh.calls and json.loads((root / "llm_runs" / "bat" / "batch_label_round0.json").read_text()
                                      )["status"] == "collected"
    assert L._guard_for(paths, cfg["llm"], 1.0, False, None).pending == 0


def test_m4_api_errors_not_json_retried_fatal_and_consecutive_stop(proj):
    root, cfg = proj
    # a transient API error is not followed by the "fix your JSON" retry; it is re-sent on resume
    mc = ErrorMockClient(errors={"101": [MockAPIError("overloaded", status_code=529)]}, default=P.charlotin_consistent)
    assert run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_api"], client=mc)[0] == 0
    calls_101 = [r for r in mc.calls if r.metadata["decision_id"] == "101"]
    assert len(calls_101) == 1
    outs = {o["decision_id"]: o for o in outputs(root / "llm_runs" / "MOCK_api")}
    assert outs["101"]["status"] == "api_error"
    mc2 = MockClient(default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_api"], client=mc2)
    assert [r.metadata["decision_id"] for r in mc2.calls] == ["101"]
    # refusal: recorded, no retry; max_tokens: retried with the correction note
    mc3 = ErrorMockClient(errors={"101": ["refusal"], "102": ["max_tokens"]}, default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_stop"], client=mc3)
    outs = {o["decision_id"]: o for o in outputs(root / "llm_runs" / "MOCK_stop")}
    assert outs["101"]["status"] == "refused" and outs["101"]["attempt"] == 1
    assert outs["102"]["status"] == "ok" and outs["102"]["attempt"] == 2
    # auth error: stop at once (exit 5), nothing else sent
    paid = type("PaidErr", (ErrorMockClient,), {"is_mock": False, "provider": "fake_paid"})(
        errors={"101": [MockAPIError("invalid x-api-key", status_code=401)]}, default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "pilot20", "--run-id", "auth", "--approve-cost", "1"], client=paid)
    assert code == 5 and len(paid.calls) == 1 and "API errors" in out[-1]
    # K consecutive errors: stop (exit 5)
    cfg_k = {**cfg, "llm": {**cfg["llm"], "max_consecutive_api_errors": 2}}
    errs = ErrorMockClient(errors={d: [MockAPIError("server", status_code=500)] for d in ("101", "102", "103")},
                           default=P.charlotin_consistent)
    code, out = run10(root, cfg_k, ["--set", "pilot20", "--run-id", "MOCK_k"], client=errs)
    assert code == 5 and len(errs.calls) == 2


def test_m5_resume_with_changed_settings_refused(proj):
    root, cfg = proj
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_rc", "--limit", "1"],
          client=MockClient(default=P.charlotin_consistent))
    meta = json.loads((root / "llm_runs" / "MOCK_rc" / "run.json").read_text())
    assert meta["request_config"]["input_mode"] == "passages" and len(meta["request_config_sha256"]) == 64
    cfg2 = {**cfg, "llm": {**cfg["llm"], "effort": "low"}}
    code, out = run10(root, cfg2, ["--set", "pilot20", "--run-id", "MOCK_rc"],
                      client=MockClient(default=P.charlotin_consistent))
    assert code == 2 and "request_config_sha256" in out[-1]


def test_m5_full_run_refused_when_input_mode_changed(proj):
    root, cfg = proj
    _write_pass_gate(root, cfg)
    cfg_ft = {**cfg, "llm": {**cfg["llm"], "input_mode": "fulltext"}}
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg_ft, ["--set", "full"], client=mc)
    assert code == 2 and mc.calls == [] and "request settings" in out[-1]


def test_m9_ellipsis_and_short_quotes_requeued_then_unresolved(proj):
    root, cfg = proj
    ell = "The Court finds that the case cited ... does not exist in any reporter."
    mc = MockClient(script={"101": [P.answer(["fabricated"], fab_quote=ell)],
                            "102": [P.answer(["misrepresented"], mis_quote="Brown v. Board")]},
                    default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_ell"], client=mc)
    mc2 = MockClient(script={"101": [P.answer(["fabricated"])],
                             "102": [P.answer(["misrepresented"], mis_quote="Brown v. Board")]})
    assert S11.main(["--run", "MOCK_ell"], cfg=cfg, root=root, client=mc2, echo=lambda s: None) == 0
    assert "[ellipsis]" in mc2.calls[0].user_text and "[too short]" in mc2.calls[1].user_text
    f = final(root / "llm_runs" / "MOCK_ell")
    assert f["101"]["initial_evidence_check"]["variable_a.evidence.fabricated"] == "ellipsis"
    assert f["101"]["evidence_check"]["variable_a.evidence.fabricated"] == "exact"
    assert f["102"]["evidence_check"]["variable_a.evidence.misrepresented"] == "unresolved"
    assert f["102"]["evidence_detail"]["variable_a.evidence.misrepresented"]["method"] == "too_short"
    rep_ = json.loads((root / "llm_runs" / "MOCK_ell" / "evidence_report.json").read_text())
    assert rep_["final_unresolved_reasons"]["too_short"] == 1


def test_requeue_approval_compared_with_estimate(proj):
    root, cfg = proj
    invented = "The court held that counsel fabricated twelve separate cases from whole cloth."
    run10(root, cfg, ["--set", "pilot20", "--run-id", "rq", "--approve-cost", "1"],
          client=P.PaidFakeClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)]},
                                  default=P.charlotin_consistent))
    paid = P.PaidFakeClient(default=P.charlotin_consistent)
    out: list[str] = []
    assert S11.main(["--run", "rq", "--approve-cost", "0.000001"], cfg=cfg, root=root, client=paid,
                    echo=out.append) == 2
    assert paid.calls == [] and "below the re-queue estimate" in out[-1]
    assert S11.main(["--run", "rq", "--approve-cost", "1"], cfg=cfg, root=root, client=paid, echo=out.append) == 0
    assert len(paid.calls) == 1


def test_topup_set_labelled_after_guard(proj):
    root, cfg = proj
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        root / "data" / "samples" / "validation_topup1.csv", index=False)
    mc = MockClient(default=P.charlotin_consistent)
    code, out = run10(root, cfg, ["--set", "validation_topup1", "--mock"], client=mc)
    assert code == 2 and mc.calls == [] and "both human submissions" in out[-1]
    P.add_validation_submissions(root, "validation_topup1")
    code, out = run10(root, cfg, ["--set", "validation_topup1", "--run-id", "MOCK_tu"], client=mc)
    assert code == 0 and [r.metadata["decision_id"] for r in mc.calls] == ["106"]
    with pytest.raises(SystemExit):
        S10.parse_args(["--set", "flagged_review"])


# --------------------------------------------------------------------------- fix round 2


def test_n1_requeue_api_error_retried_not_unresolved(proj):
    root, cfg = proj
    invented = "The court held that counsel fabricated twelve separate cases from whole cloth."
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_n1"],
          client=MockClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)]},
                            default=P.charlotin_consistent))
    rd = root / "llm_runs" / "MOCK_n1"
    err = ErrorMockClient(errors={"101": [MockAPIError("overloaded", status_code=529)]})
    out: list[str] = []
    assert S11.main(["--run", "MOCK_n1"], cfg=cfg, root=root, client=err, echo=out.append) == 4
    assert not (rd / "final.jsonl").exists() and any("API error" in l for l in out)
    fixed = MockClient(script={"101": [P.answer(["fabricated"])]})
    assert S11.main(["--run", "MOCK_n1"], cfg=cfg, root=root, client=fixed, echo=lambda s: None) == 0
    assert len(fixed.calls) == 1
    f = final(rd)
    assert f["101"]["requeued"] and f["101"]["unresolved_paths"] == []
    assert f["101"]["evidence_check"]["variable_a.evidence.fabricated"] == "exact"


def test_n2_printed_requeue_estimate_includes_margin(proj):
    root, cfg = proj
    invented = "The court held that counsel fabricated twelve separate cases from whole cloth."
    run10(root, cfg, ["--set", "pilot20", "--run-id", "n2", "--approve-cost", "1"],
          client=P.PaidFakeClient(script={"101": [P.answer(["fabricated"], fab_quote=invented)]},
                                  default=P.charlotin_consistent))
    out: list[str] = []
    assert S11.main(["--run", "n2"], cfg=cfg, root=root, echo=out.append) == 4
    run = L.Run.open(L.Paths(root, cfg), "n2")
    base = L._estimate_requeue_cost(run, L.Paths(root, cfg), cfg["llm"], ["101"])
    assert f"${base * 1.15:.4f}" in out[0] and "retry margin" in out[0]


def test_n3_script12_needs_one_run_per_member(proj):
    root, cfg = proj
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        root / "data" / "samples" / "validation_topup1.csv", index=False)
    for s in ("validation30", "validation_topup1"):
        P.add_validation_submissions(root, s)
    for s, rid in (("validation30", "MOCK_v"), ("validation30", "MOCK_v2"), ("validation_topup1", "MOCK_t")):
        run10(root, cfg, ["--set", s, "--run-id", rid], client=MockClient(default=P.charlotin_consistent))
        S11.main(["--run", rid], cfg=cfg, root=root, echo=lambda x: None)
    _gold_for(root, "validation30", {"104": P.record(["fabricated"]), "105": P.record(["misrepresented"])})
    _gold_for(root, "validation_topup1", {"106": P.record(["fabricated"])})
    for runs in (["MOCK_v"], ["MOCK_v", "MOCK_v2", "MOCK_t"], ["MOCK_v", "MOCK_v2"]):
        out: list[str] = []
        argv = [a for r in runs for a in ("--run", r)] + ["--allow-mock"]
        assert S12.main(argv, cfg=cfg, root=root, echo=out.append) == 2, runs
        assert "exactly one --run per member set" in out[-1]
    assert S12.main(["--run", "MOCK_v", "--run", "MOCK_t", "--allow-mock"], cfg=cfg, root=root,
                    echo=lambda s: None) in (0, 1)


def test_instrument_hash_recorded(proj):
    root, cfg = proj
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_n5"], client=MockClient(default=P.charlotin_consistent))
    meta = json.loads((root / "llm_runs" / "MOCK_n5" / "run.json").read_text())
    assert len(meta["instrument_sha256"]) == 64 and meta["instrument_sha256"] != meta["rulebook_sha256"]


def test_d036_notes_tag_columns(proj):
    root, cfg = proj
    ans1 = P.answer(["fabricated"], derivative=True, notes="fee dispute after sanction")
    ans2 = P.answer(["misrepresented"], ["none_stated"], notes="no duty stated")
    ans3 = P.answer(excluded=True, notes="a lawyer's declaration")
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_d036"],
          client=MockClient(script={"101": [ans1], "102": [ans2], "103": [ans3]}, default=P.charlotin_consistent))
    rd = root / "llm_runs" / "MOCK_d036"
    S11.main(["--run", "MOCK_d036"], cfg=cfg, root=root, echo=lambda s: None)
    f = final(rd)
    assert f["101"]["labels"]["other"]["notes"] == "[derivative_decision] fee dispute after sanction"
    assert f["102"]["labels"]["other"]["notes"] == "[duty_implied_only] no duty stated"
    assert f["103"]["labels"]["other"]["notes"] == "[not_a_decision] a lawyer's declaration"
    t = L.llm_label_table(f.values()).set_index("decision_id")
    cols = ["not_a_decision", "derivative_decision", "duty_implied_only"]
    assert [bool(t.loc["101", c]) for c in cols] == [False, True, False]
    assert [bool(t.loc["102", c]) for c in cols] == [False, False, True]
    assert [bool(t.loc["103", c]) for c in cols] == [True, False, False]


def test_stale_passages_marked_unavailable_in_run(proj):
    root, cfg = proj
    tp = root / "data" / "interim" / "text" / "102.txt"
    tp.write_text(tp.read_text() + " Changed.")
    mc = MockClient(default=P.charlotin_consistent)
    run10(root, cfg, ["--set", "pilot20", "--run-id", "MOCK_st"], client=mc)
    assert sorted(r.metadata["decision_id"] for r in mc.calls) == ["101", "103"]
    rows = list(csv.DictReader(open(root / "llm_runs" / "MOCK_st" / "unavailable.csv")))
    assert rows == [{"decision_id": "102", "reason": "stale_passages"}]
