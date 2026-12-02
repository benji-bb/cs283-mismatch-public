"""QA (tester A): sampling determinism, disjointness, stratum coverage and top-ups (spec 3.6, 9).

Complementary to tests/test_sampling.py: here the real CLI (scripts/06_draw_samples.py) is
run in-process against a config whose every path points into tmp_path, and the draw is
repeated in fresh interpreters with different PYTHONHASHSEED values to catch any
dependence on set/dict ordering. The real data/ and results/ directories are never written
(write_run_record is stubbed, and a guard asserts the real sample files are unchanged).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mismatch import sampling as sm

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = {"2023-24": [2023, 2024], "2025": [2025], "2026": [2026]}
SET_FILES = ("practice.csv", "pilot20.csv", "validation50.csv", "validation50_allocation.csv")


# ---------------------------------------------------------------------------- fixtures


def synthetic_frame(n: int = 360, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame (no real data). Includes a 1-member stratum and an unknown year."""
    rng = np.random.default_rng(seed)
    years = rng.choice([2023, 2024, 2025, 2026], size=n, p=[0.03, 0.07, 0.35, 0.55])
    systems = rng.choice(["federal", "state", "territorial"], size=n, p=[0.6, 0.38, 0.02])
    df = pd.DataFrame({
        "decision_id": [str(1000 + i) for i in range(n)],
        "year": pd.array(years, dtype="Int64"),
        "court_system": systems,
        "court_category": np.where(systems == "federal", "federal_trial", "state_trial"),
        "charlotin_fabricated": rng.random(n) < 0.8,
        "charlotin_misrepresented": rng.random(n) < 0.35,
        "charlotin_false_quote": rng.random(n) < 0.12,
        "professional_sanction": rng.random(n) < 0.1,
        "monetary_penalty": np.where(rng.random(n) < 0.2, "500 USD", None),
        "outcome": rng.choice(["Warning", "Monetary Sanction", "Admonishment"], size=n),
    })
    df.loc[3, "year"] = pd.NA
    df.loc[7, "court_system"] = "tribal"     # its own 'unknown' court stratum
    return df


def text_status(frame: pd.DataFrame, unreadable=()) -> pd.DataFrame:
    return pd.DataFrame({"decision_id": frame["decision_id"],
                         "text_status": ["not_readable" if d in unreadable else "readable" for d in frame["decision_id"]]})


def make_project(base: Path, frame: pd.DataFrame, seed: int, out_name: str = "samples",
                 sizes=None, min_frame: int = 100) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    fp = base / "frame.parquet"
    tp = base / "text_status.csv"
    if not fp.exists():
        frame.to_parquet(fp, index=False)
        text_status(frame, unreadable={"1010", "1011"}).to_csv(tp, index=False)
    cfg = {
        "charlotin": {"snapshot_date": "2099-01-01"},
        "frame": {"path": str(fp)},
        "extract": {"text_status_path": str(tp)},
        "sampling": {"seed": seed, "sizes": sizes or {"practice": 3, "pilot20": 20, "validation50": 50},
                     "out_dir": str(base / out_name), "small_test_dir": str(base / "small"),
                     "min_readable_frame": min_frame, "year_buckets": BUCKETS,
                     "sample_vs_frame_path": str(base / "sample_vs_frame.md")},
    }
    p = base / f"config_{out_name}_{seed}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.fixture
def s06(monkeypatch):
    spec = importlib.util.spec_from_file_location("qa_06_draw_samples", ROOT / "scripts" / "06_draw_samples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: None)

    def run(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["06_draw_samples.py", *argv])
        mod.main()
    return run


def _snapshot_real(dirs=("data/samples", "results")) -> dict[str, str]:
    out = {}
    for d in dirs:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture(autouse=True)
def _real_dirs_untouched():
    before = _snapshot_real()
    yield
    assert _snapshot_real() == before, "a determinism test wrote into the real data/samples or results/"


def read_bytes(d: Path) -> dict[str, bytes]:
    return {f: (d / f).read_bytes() for f in SET_FILES}


# ---------------------------------------------------------------------------- CLI determinism


def test_cli_same_seed_same_frame_byte_identical(tmp_path, s06):
    f = synthetic_frame()
    s06("--config", str(make_project(tmp_path / "a", f, 777)))
    s06("--config", str(make_project(tmp_path / "b", f, 777)))
    a, b = read_bytes(tmp_path / "a" / "samples"), read_bytes(tmp_path / "b" / "samples")
    assert a == b
    ma = json.loads((tmp_path / "a" / "samples" / "manifest.json").read_text())
    mb = json.loads((tmp_path / "b" / "samples" / "manifest.json").read_text())
    assert ma["set_hashes"] == mb["set_hashes"] and ma["frame_hash"] == mb["frame_hash"] and ma["seed"] == 777
    for name in ("practice", "pilot20", "validation50"):
        assert ma["set_hashes"][name] == hashlib.sha256(a[f"{name}.csv"]).hexdigest()


def test_cli_frame_row_order_does_not_matter(tmp_path, s06):
    f = synthetic_frame()
    s06("--config", str(make_project(tmp_path / "a", f, 5)))
    s06("--config", str(make_project(tmp_path / "b", f.sample(frac=1, random_state=42).reset_index(drop=True), 5)))
    assert read_bytes(tmp_path / "a" / "samples") == read_bytes(tmp_path / "b" / "samples")


def test_cli_different_seed_different_sample(tmp_path, s06):
    f = synthetic_frame()
    s06("--config", str(make_project(tmp_path / "a", f, 1)))
    s06("--config", str(make_project(tmp_path / "b", f, 2)))
    a = pd.read_csv(tmp_path / "a" / "samples" / "validation50.csv", dtype=str)
    b = pd.read_csv(tmp_path / "b" / "samples" / "validation50.csv", dtype=str)
    assert set(a["decision_id"]) != set(b["decision_id"])
    pa = pd.read_csv(tmp_path / "a" / "samples" / "pilot20.csv", dtype=str)
    pb = pd.read_csv(tmp_path / "b" / "samples" / "pilot20.csv", dtype=str)
    assert set(pa["decision_id"]) != set(pb["decision_id"])


def test_cli_rerun_identical_and_refuses_overwrite_with_other_seed(tmp_path, s06):
    f = synthetic_frame()
    cfg1 = make_project(tmp_path / "p", f, 11)
    s06("--config", str(cfg1))
    before = read_bytes(tmp_path / "p" / "samples")
    s06("--config", str(cfg1))                      # idempotent re-run
    assert read_bytes(tmp_path / "p" / "samples") == before
    cfg2 = make_project(tmp_path / "p", f, 12)      # same out_dir, new seed
    with pytest.raises(SystemExit) as ei:
        s06("--config", str(cfg2))
    assert "never overwritten" in str(ei.value)
    assert read_bytes(tmp_path / "p" / "samples") == before


def test_cli_refuses_small_frame(tmp_path, s06):
    f = synthetic_frame(n=120)
    with pytest.raises(SystemExit) as ei:
        s06("--config", str(make_project(tmp_path / "a", f, 1, min_frame=300)))
    assert "min_readable_frame" in str(ei.value)
    assert not (tmp_path / "a" / "samples").exists()


def test_cli_sets_disjoint_and_cover_strata(tmp_path, s06):
    f = synthetic_frame()
    s06("--config", str(make_project(tmp_path / "a", f, 31)))
    d = tmp_path / "a" / "samples"
    sets = {n: pd.read_csv(d / f"{n}.csv", dtype={"decision_id": str}) for n in ("practice", "pilot20", "validation50")}
    ids = {n: set(t["decision_id"]) for n, t in sets.items()}
    assert [len(ids[n]) for n in ("practice", "pilot20", "validation50")] == [3, 20, 50]
    assert len(ids["practice"] | ids["pilot20"] | ids["validation50"]) == 73
    assert not ({"1010", "1011"} & (ids["practice"] | ids["pilot20"] | ids["validation50"]))  # unreadable excluded
    sframe = sm.sampling_frame(f, text_status(f, {"1010", "1011"}), BUCKETS)
    pool = sframe[~sframe["decision_id"].isin(ids["practice"] | ids["pilot20"])]
    val_strata = pd.read_csv(d / "validation50_strata.csv", dtype={"decision_id": str})  # D-029a: strata moved
    assert set(pool["stratum"]) <= set(val_strata["stratum"])
    alloc = pd.read_csv(d / "validation50_allocation.csv")
    assert alloc["n_alloc"].sum() == 50
    vc = val_strata["stratum"].value_counts()
    for r in alloc.itertuples():
        assert vc.get(r.stratum, 0) == r.n_alloc


def test_cli_topups_disjoint_deterministic_and_named(tmp_path, s06):
    f = synthetic_frame()
    for sub in ("a", "b"):
        cfg = make_project(tmp_path / sub, f, 99)
        s06("--config", str(cfg))
        s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
        s06("--config", str(cfg), "--top-up", "10", "--batch", "2")
    da, db = tmp_path / "a" / "samples", tmp_path / "b" / "samples"
    for name in ("validation_topup1.csv", "validation_topup2.csv"):
        assert (da / name).read_bytes() == (db / name).read_bytes()
    all_ids = []
    for name in ("practice", "pilot20", "validation50", "validation_topup1", "validation_topup2"):
        t = pd.read_csv(da / f"{name}.csv", dtype={"decision_id": str})
        assert (t["set"] == name).all()
        all_ids += t["decision_id"].tolist()
    assert len(all_ids) == len(set(all_ids)) == 93
    from mismatch.schemas import is_known_set
    assert is_known_set("validation_topup1") and is_known_set("validation_topup2")


# ---------------------------------------------------------------------------- hash-seed independence


_CHILD = r"""
import hashlib, sys
sys.path.insert(0, sys.argv[1])
import pandas as pd
from mismatch import sampling as sm
f = pd.read_parquet(sys.argv[2]); ts = pd.read_csv(sys.argv[3], dtype={"decision_id": str})
sf = sm.sampling_frame(f, ts, {"2023-24": [2023, 2024], "2025": [2025], "2026": [2026]})
sets, alloc = sm.draw_main(sf, {"practice": 3, "pilot20": 20, "validation50": 50}, 4242)
excl = set().union(*(set(t["decision_id"]) for t in sets.values()))
tu, _ = sm.draw_topup(sf, excl, 12, 4242, 1, "validation_topup1")
h = hashlib.sha256()
for t in list(sets.values()) + [alloc, tu]:
    h.update(t.to_csv(index=False, lineterminator="\n").encode())
print(h.hexdigest())
"""


def test_draw_independent_of_python_hash_seed(tmp_path):
    f = synthetic_frame()
    fp, tp = tmp_path / "f.parquet", tmp_path / "ts.csv"
    f.to_parquet(fp, index=False)
    text_status(f).to_csv(tp, index=False)
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    digests = set()
    for hs in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        out = subprocess.run([sys.executable, str(script), str(ROOT / "src"), str(fp), str(tp)],
                             capture_output=True, text=True, env=env, timeout=120)
        assert out.returncode == 0, out.stderr
        digests.add(out.stdout.strip())
    assert len(digests) == 1


# ---------------------------------------------------------------------------- API properties over many seeds


@pytest.mark.parametrize("frame_seed", [0, 1, 2])
def test_many_seeds_disjoint_cover_and_ordered(frame_seed):
    f = synthetic_frame(seed=frame_seed)
    sf = sm.sampling_frame(f, text_status(f), BUCKETS)
    sizes = {"practice": 3, "pilot20": 20, "validation50": 50}
    seen_val = set()
    for seed in range(25):
        sets, alloc = sm.draw_main(sf, sizes, seed)
        ids = [set(t["decision_id"]) for t in sets.values()]
        assert sum(map(len, ids)) == len(set().union(*ids)) == 73
        pool = sf[~sf["decision_id"].isin(ids[0] | ids[1])]
        assert set(pool["stratum"]) <= set(sm.strata_table(sf, sets["validation50"])["stratum"])  # D-029a
        for t in sets.values():
            assert sorted(t["order"]) == list(range(1, len(t) + 1))
        excl = set().union(*ids)
        t1, _ = sm.draw_topup(sf, excl, 15, seed, 1, "validation_topup1")
        t2, _ = sm.draw_topup(sf, excl | set(t1["decision_id"]), 15, seed, 2, "validation_topup2")
        assert not (set(t1["decision_id"]) & excl) and not (set(t2["decision_id"]) & (excl | set(t1["decision_id"])))
        assert len(t1) == len(t2) == 15
        seen_val.add(frozenset(ids[2]))
    assert len(seen_val) == 25  # every seed gives a different validation sample


def test_topup_batches_use_distinct_streams():
    """Top-up batch k uses its own RNG stream: batch 2 drawn from the same pool as batch 1
    is not simply a copy of batch 1."""
    f = synthetic_frame()
    sf = sm.sampling_frame(f, text_status(f), BUCKETS)
    sets, _ = sm.draw_main(sf, {"practice": 3, "pilot20": 20, "validation50": 50}, 3)
    excl = set().union(*(set(t["decision_id"]) for t in sets.values()))
    t1, _ = sm.draw_topup(sf, excl, 15, 3, 1, "validation_topup1")
    t2, _ = sm.draw_topup(sf, excl, 15, 3, 2, "validation_topup2")
    assert set(t1["decision_id"]) != set(t2["decision_id"])


# ---------------------------------------------------------------------------- top-ups downstream (D-011c, D-028a, D-029b, D-030a)


def test_topup_sets_usable_downstream(tmp_path):
    from mismatch import coding_store, llm_label as L
    problems = []
    try:
        coding_store.validate_set("validation_topup1")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"coding_store.validate_set: {exc}")
    for name in ("08_agreement.py", "09_reconcile.py"):
        spec = importlib.util.spec_from_file_location("qa_tu_" + name[:2], ROOT / "scripts" / name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            mod.main(["--set", "validation_topup1", "--config", str(tmp_path / "missing.yaml")])
        except SystemExit as exc:
            if exc.code == 2:   # argparse rejected the set name before anything else
                problems.append(f"scripts/{name} rejects --set validation_topup1")
        except Exception:  # noqa: BLE001  (got past argparse: missing config is fine here)
            pass
    (tmp_path / "data" / "samples").mkdir(parents=True)
    pd.DataFrame({"decision_id": ["X1"]}).to_csv(tmp_path / "data/samples/validation_topup1.csv", index=False)
    if "X1" not in L.hand_coded_ids(L.Paths(tmp_path, {})):
        problems.append("llm_label.hand_coded_ids ignores validation_topup<k>")
    assert problems == []


def test_topup_command_is_idempotent(tmp_path, s06):
    """D-029b: re-running '--top-up N --batch K' verifies instead of drawing a new batch."""
    cfg = make_project(tmp_path / "a", synthetic_frame(), 99)
    d = tmp_path / "a" / "samples"
    s06("--config", str(cfg))
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    before = {p.name: p.read_bytes() for p in d.glob("validation_topup*")}
    assert "validation_topup1.csv" in before
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")     # same command again: verify only
    after = {p.name: p.read_bytes() for p in d.glob("validation_topup*")}
    assert not (d / "validation_topup2.csv").exists()
    assert set(after) == set(before)
    for name in after:
        if not name.startswith("manifest"):
            assert after[name] == before[name], name


def test_topup_without_batch_refused(tmp_path, s06):
    cfg = make_project(tmp_path / "a", synthetic_frame(), 99)
    s06("--config", str(cfg))
    with pytest.raises(SystemExit) as ei:
        s06("--config", str(cfg), "--top-up", "10")
    assert ei.value.code not in (0, None)
    assert "--batch" in str(ei.value)
    assert not list((tmp_path / "a" / "samples").glob("validation_topup*"))


# ---------------------------------------------------------------------------- validation30 (D-038)


def test_cli_validation30_subsample_deterministic_subset_and_parent_untouched(tmp_path, s06):
    f = synthetic_frame()
    for k in ("a", "b"):
        s06("--config", str(make_project(tmp_path / k, f, 99)))
    d = tmp_path / "a" / "samples"
    parent_before = {n: (d / n).read_bytes() for n in ("validation50.csv", "validation50_strata.csv",
                                                       "validation50_allocation.csv", "manifest.json")}
    s06("--config", str(make_project(tmp_path / "a", f, 99)), "--validation30")
    s06("--config", str(make_project(tmp_path / "a", f, 99)), "--validation30")      # idempotent: verifies
    s06("--config", str(make_project(tmp_path / "b", f, 99)), "--validation30")
    s06("--config", str(make_project(tmp_path / "a", f, 99)))                       # main draw still identical
    assert {n: (d / n).read_bytes() for n in parent_before} == parent_before
    for n in ("validation30.csv", "validation30_strata.csv"):
        assert (d / n).read_bytes() == (tmp_path / "b" / "samples" / n).read_bytes()
    v30 = pd.read_csv(d / "validation30.csv", dtype={"decision_id": str})
    v50 = pd.read_csv(d / "validation50.csv", dtype={"decision_id": str})
    assert list(v30.columns) == ["decision_id", "set", "order"] and len(v30) == 30
    assert set(v30["decision_id"]) <= set(v50["decision_id"])
    assert sorted(v30["order"]) == list(range(1, 31))
    s30 = pd.read_csv(d / "validation30_strata.csv", dtype={"decision_id": str})
    s50 = pd.read_csv(d / "validation50_strata.csv", dtype={"decision_id": str})
    alloc = sm.allocate(s50["stratum"].value_counts().to_dict(), 30, min_per_stratum=1)
    assert s30["stratum"].value_counts().to_dict() == {h: k for h, k in alloc.items() if k}
    man = json.loads((d / "manifest_validation30.json").read_text())
    assert man["parent_sha256"] == hashlib.sha256(parent_before["validation50.csv"]).hexdigest()
    assert man["set_sha256"] == hashlib.sha256((d / "validation30.csv").read_bytes()).hexdigest()


def test_cli_validation30_refuses_tampered_parent_strata(tmp_path, s06):
    f = synthetic_frame()
    cfg = str(make_project(tmp_path / "a", f, 99))
    s06("--config", cfg)
    p = tmp_path / "a" / "samples" / "validation50_strata.csv"
    p.write_text(p.read_text().replace(",1.0\n", ",2.0\n", 1))
    with pytest.raises(SystemExit, match="differs from the strata"):
        s06("--config", cfg, "--validation30")
    assert not (tmp_path / "a" / "samples" / "validation30.csv").exists()
