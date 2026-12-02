"""D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.

LLM guard, gate set, full-run exclusion, blinding of the validation30 strata file and the
read-only check of the committed validation30 sample file (IDs and hashes only). All other
data is synthetic. The scripts/08 and scripts/09 behaviour is tested in test_agreement.py
and test_reconcile.py.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from mismatch import llm_label as L
from mismatch.coding_store import AppPaths, BlindingGuard, BlindingViolation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "llm"))
import llm_project as P  # noqa: E402

CODERS = ["aj", "benji"]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location("v30_" + name[:2], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def proj(tmp_path):
    cfg = P.build_project(tmp_path)
    # validation50 is drawn (it contains validation30 = 104, 105, plus 106) but never coded
    pd.DataFrame({"decision_id": ["104", "105", "106"], "set": "validation50", "order": [1, 2, 3]}).to_csv(
        tmp_path / "data" / "samples" / "validation50.csv", index=False)
    return cfg, L.Paths(tmp_path, cfg)


def test_config_gate_and_gold_sets():
    from mismatch.config import load_config
    cfg = load_config()
    assert cfg["llm"]["gate_set"] == "validation30"
    assert cfg["analysis"]["gold_sets"] == ["validation30", "validation_topup*"]


def test_gate_set_and_hand_coded_sets(proj):
    cfg, paths = proj
    assert L.gate_member_sets(paths) == ["validation30"]
    assert L.hand_coded_sets(paths) == ["practice", "pilot20", "validation30"]
    # the validation50 decision outside validation30 (106) is not hand-coded, so it goes to the full run
    assert L.set_ids(paths, "full") == ["106", "107"]
    assert L.default_estimate_sets(paths) == ["validation30", "full"]
    pd.DataFrame({"decision_id": ["107"], "set": "validation_topup1", "order": [1]}).to_csv(
        paths.samples_dir / "validation_topup1.csv", index=False)
    assert L.gate_member_sets(paths) == ["validation30", "validation_topup1"]
    assert L.set_ids(paths, "full") == ["106"]


def test_guard_needs_both_validation30_submissions_only(proj):
    cfg, paths = proj
    assert L.guarded_sets_for("validation30", paths) == ["validation30"]
    assert L.guarded_sets_for("pilot20", paths) == [] and L.guarded_sets_for("practice", paths) == []
    with pytest.raises(L.GuardError, match="validation30"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root, "validation30", coders=("aj",))
    with pytest.raises(L.GuardError, match="benji_validation30"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root, "validation30", hash_ok=False)
    with pytest.raises(L.GuardError, match="does not match its hash"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root, "validation30")   # both exist; no pilot20 submission needed
    assert not list(paths.submissions_dir.glob("*pilot20*"))
    L.validation_guard("validation30", paths)
    L.validation_guard("pilot20", paths)                        # calibration only: not guarded
    L.validation_guard("practice", paths)


def test_llm_on_validation30_refused_before_any_call_and_pilot20_allowed(proj):
    cfg, paths = proj
    s10 = _load_script("10_llm_label.py")
    from mismatch.llm_client import MockClient
    mc = MockClient(default=P.answer())
    out: list[str] = []
    code = s10.main(["--set", "validation30", "--mock"], cfg=cfg, root=paths.root, client=mc, echo=out.append,
                    sleep=lambda s: None)
    assert code == 2 and mc.calls == [] and "validation30" in out[-1]
    # D-042: pilot20 is an ordinary non-gold set, so the LLM may label it without submissions
    mc2 = MockClient(default=P.answer())
    code = s10.main(["--set", "pilot20", "--run-id", "MOCK_p20"], cfg=cfg, root=paths.root, client=mc2,
                    echo=lambda s: None, sleep=lambda s: None)
    assert code == 0 and len(mc2.calls) == len(P.SAMPLES["pilot20"])
    # validation50 is never labelled as a set
    with pytest.raises(SystemExit):
        s10.main(["--set", "validation50", "--mock"], cfg=cfg, root=paths.root, client=mc, echo=out.append)


def test_full_run_gate_requires_validation30(proj):
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    rsha = L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5"))
    g = {"run_id": "r", "overall": "PASS", "mock": False, "model": "claude-sonnet-5-5",
         "prompt_sha256": b.prompt_sha256, "rulebook_sha256": b.rulebook_sha256, "request_config_sha256": rsha}
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    for members, n in ((["pilot20", "validation30"], 5), (["pilot20"], 3), (["validation50"], 3)):
        (paths.gate_dir / L.GATE_LATEST).write_text(json.dumps({**g, "gate_members": members, "n_gold": n}))
        with pytest.raises(L.GuardError, match="configured gate set"):
            L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    (paths.gate_dir / L.GATE_LATEST).write_text(json.dumps({**g, "gate_members": ["validation30"], "n_gold": 2}))
    assert L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)["result"] == "PASS"


# ---------------------------------------------------------------------------- blinding and the real sample


def test_blinding_guard_refuses_validation30_strata(tmp_path):
    paths = AppPaths(data_root=tmp_path, samples_dir=tmp_path / "data/samples", frame_path=tmp_path / "f.parquet",
                     text_dir=tmp_path / "t", passages_dir=tmp_path / "p", pdf_dir=tmp_path / "pdf",
                     local_dir=tmp_path / "coding/local", submissions_dir=tmp_path / "coding/submissions")
    g = BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)
    with pytest.raises(BlindingViolation, match="strata"):
        g.check(paths.samples_dir / "validation30_strata.csv")
    g.check(paths.samples_dir / "validation30.csv")


def test_committed_validation30_is_a_subset_and_validation50_unchanged():
    """Reads only IDs and hashes; prints nothing about strata (coders may run the tests)."""
    sd = ROOT / "data" / "samples"
    if not (sd / "validation30.csv").exists():
        pytest.skip("validation30 not drawn in this checkout")
    v30 = pd.read_csv(sd / "validation30.csv", dtype=str)
    v50 = pd.read_csv(sd / "validation50.csv", dtype=str)
    assert list(v30.columns) == ["decision_id", "set", "order"]
    assert len(v30) == 30 and set(v30["set"]) == {"validation30"}
    assert sorted(v30["order"].astype(int)) == list(range(1, 31))
    assert set(v30["decision_id"]) <= set(v50["decision_id"])
    man = json.loads((sd / "manifest.json").read_text())
    man30 = json.loads((sd / "manifest_validation30.json").read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert sha(sd / "validation50.csv") == man["set_hashes"]["validation50"] == man30["parent_sha256"]
    assert sha(sd / "validation50_strata.csv") == man["strata_hashes"]["validation50"] == man30["parent_strata_sha256"]
    assert man30["set_sha256"] == sha(sd / "validation30.csv")
