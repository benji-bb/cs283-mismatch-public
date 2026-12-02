"""Tests for mismatch.sampling: determinism, disjointness, stratum coverage, allocation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mismatch import sampling as sm
from mismatch.schemas import SAMPLE_COLUMNS, STRATA_COLUMNS

BUCKETS = {"2023-24": [2023, 2024], "2025": [2025], "2026": [2026]}
SIZES = {"practice": 3, "pilot20": 20, "validation50": 50}


def synthetic_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    years = rng.choice([2023, 2024, 2025, 2026], size=n, p=[0.02, 0.05, 0.35, 0.58])
    systems = rng.choice(["federal", "state", "territorial"], size=n, p=[0.64, 0.35, 0.01])
    fab = rng.random(n) < 0.8
    mis = rng.random(n) < 0.4
    fq = rng.random(n) < 0.15
    df = pd.DataFrame({
        "decision_id": [str(i) for i in range(1, n + 1)],
        "year": pd.array(years, dtype="Int64"),
        "court_system": systems,
        "court_category": np.where(systems == "federal", "federal_trial", "state_trial"),
        "charlotin_fabricated": fab, "charlotin_misrepresented": mis, "charlotin_false_quote": fq,
        "professional_sanction": rng.random(n) < 0.1,
        "monetary_penalty": np.where(rng.random(n) < 0.2, "1000 USD", None),
        "outcome": rng.choice(["Warning", "Monetary Sanction", "Order to Show Cause"], size=n),
    })
    df.loc[0, "year"] = pd.NA            # malformed date -> unknown bucket
    df.loc[1, "court_system"] = "unknown"
    return df


def status_for(frame, unreadable=()):
    return pd.DataFrame({"decision_id": frame["decision_id"],
                         "text_status": ["not_readable" if d in unreadable else "readable" for d in frame["decision_id"]]})


@pytest.fixture
def sframe():
    f = synthetic_frame()
    return sm.sampling_frame(f, status_for(f, unreadable={"5", "6", "7"}), BUCKETS)


def test_strata_definitions():
    assert sm.year_bucket(2024, BUCKETS) == "2023-24" and sm.year_bucket(2026, BUCKETS) == "2026"
    assert sm.year_bucket(None, BUCKETS) == "unknown" and sm.year_bucket(pd.NA, BUCKETS) == "unknown"
    assert sm.year_bucket(2022, BUCKETS) == "unknown"
    assert sm.court_system_stratum("territorial") == "state"
    assert sm.court_system_stratum("tribal") == "unknown" and sm.court_system_stratum(None) == "unknown"
    assert sm.error_profile(True, False, True) == "misrep_or_false_quote"
    assert sm.error_profile(True, False, False) == "fabricated_only"
    assert sm.error_profile(False, False, False) == "none"


def test_sampling_frame_only_readable(sframe):
    assert not {"5", "6", "7"} & set(sframe["decision_id"]) and len(sframe) == 397
    assert sframe.loc[sframe.decision_id == "1", "year_bucket"].item() == "unknown"
    assert sframe.loc[sframe.decision_id == "2", "court_system"].item() == "unknown"


def test_determinism_same_seed(sframe):
    a, ta = sm.draw_main(sframe, SIZES, 42)
    b, tb = sm.draw_main(sframe.sample(frac=1, random_state=3), SIZES, 42)   # input order must not matter
    for k in a:
        assert a[k].to_csv(index=False) == b[k].to_csv(index=False)
    assert ta.equals(tb)
    c, _ = sm.draw_main(sframe, SIZES, 43)
    assert set(c["validation50"]["decision_id"]) != set(a["validation50"]["decision_id"])


def test_disjoint_sizes_and_columns(sframe):
    sets, _ = sm.draw_main(sframe, SIZES, 7)
    ids = [set(t["decision_id"]) for t in sets.values()]
    assert [len(i) for i in ids] == [3, 20, 50]
    assert len(set().union(*ids)) == 73
    for name, t in sets.items():
        assert list(t.columns) == list(SAMPLE_COLUMNS) and (t["set"] == name).all()
        assert sorted(t["order"]) == list(range(1, len(t) + 1))
        st = sm.strata_table(sframe, t)
        assert list(st.columns) == list(STRATA_COLUMNS) and (st["sampling_weight"] == 1.0).all()
        assert set(st["decision_id"]) == set(t["decision_id"]) and (st["set"] == name).all()


def test_stratum_coverage(sframe):
    sets, alloc = sm.draw_main(sframe, SIZES, 11)
    val = sm.strata_table(sframe, sets["validation50"])
    pool_ids = set(sframe["decision_id"]) - set(sets["practice"]["decision_id"]) - set(sets["pilot20"]["decision_id"])
    available = set(sframe[sframe["decision_id"].isin(pool_ids)]["stratum"])
    assert available <= set(val["stratum"])            # every non-empty stratum has >= 1
    assert alloc["n_alloc"].sum() == 50
    counts = val["stratum"].value_counts()
    for _, r in alloc.iterrows():
        assert counts.get(r["stratum"], 0) == r["n_alloc"]
        assert abs(r["n_alloc"] - r["quota_exact"]) < max(2, r["quota_exact"] * 0.5) or r["n_alloc"] == 1


def test_allocate_rules():
    assert sm.allocate({"a": 60, "b": 30, "c": 10}, 10) == {"a": 6, "b": 3, "c": 1}
    al = sm.allocate({"a": 97, "b": 2, "c": 1}, 10)
    assert al["b"] >= 1 and al["c"] >= 1 and sum(al.values()) == 10
    assert sm.allocate({"a": 50, "b": 50}, 10, available={"a": 2, "b": 50}) == {"a": 2, "b": 8}
    with pytest.raises(sm.SamplingError):
        sm.allocate({h: 1 for h in "abcdef"}, 5)
    with pytest.raises(sm.SamplingError):
        sm.allocate({"a": 3}, 5)
    # deterministic tie-break by stratum name
    assert sm.allocate({"b": 1, "a": 1, "c": 1}, 2, min_per_stratum=0) == {"b": 1, "a": 1, "c": 0}


def test_frame_too_small_raises(sframe):
    with pytest.raises(sm.SamplingError):
        sm.draw_main(sframe.head(50), SIZES, 1)


def test_topup_disjoint_and_deterministic(sframe):
    sets, _ = sm.draw_main(sframe, SIZES, 5)
    excl = set().union(*(set(t["decision_id"]) for t in sets.values()))
    t1, alloc = sm.draw_topup(sframe, excl, 15, 5, 1, "validation_topup1")
    t1b, _ = sm.draw_topup(sframe, excl, 15, 5, 1, "validation_topup1")
    assert len(t1) == 15 and not (set(t1["decision_id"]) & excl)
    assert t1.equals(t1b) and (t1["set"] == "validation_topup1").all()
    t2, _ = sm.draw_topup(sframe, excl | set(t1["decision_id"]), 15, 5, 2, "validation_topup2")
    assert not set(t2["decision_id"]) & (excl | set(t1["decision_id"]))


def test_frame_hash_stable(sframe):
    assert sm.frame_hash(sframe) == sm.frame_hash(sframe.sample(frac=1, random_state=1))
    assert sm.frame_hash(sframe) != sm.frame_hash(sframe.iloc[1:])


def test_sample_vs_frame_md(sframe):
    sets, alloc = sm.draw_main(sframe, SIZES, 3)
    md = sm.sample_vs_frame_md(sframe, sets, {"seed": 3, "frame_hash": "f" * 64, "snapshot_date": "x"}, alloc)
    for h in ("## Year", "## Court level (court_category)", "## Charlotin error profile",
              "## Professional sanction", "## Outcome (raw, top 8)", "## Validation allocation table"):
        assert h in md
    assert "validation50 n (%)" in md


# ------------------------------------------------------------------ fix round 1: strata split (D-029a)
def test_sample_files_carry_no_charlotin_fields(sframe):
    sets, _ = sm.draw_main(sframe, SIZES, 9)
    for t in sets.values():
        assert not {"stratum", "error_profile", "court_system", "year_bucket"} & set(t.columns)


def test_strata_table_rejects_unknown_ids(sframe):
    bad = pd.DataFrame({"decision_id": ["999999"], "set": ["x"], "order": [1]})
    with pytest.raises(sm.SamplingError):
        sm.strata_table(sframe, bad)


# ------------------------------------------------------------------ script 06 CLI (tmp paths only)
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def s06(monkeypatch):
    spec = importlib.util.spec_from_file_location("t06_draw", ROOT / "scripts" / "06_draw_samples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = []
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: recs.append(k))

    def run(*argv):
        mod.main(list(argv))
    run.recs = recs
    return run


def _proj(base: Path, n=400, seed=20261118, min_frame=300):
    base.mkdir(parents=True, exist_ok=True)
    f = synthetic_frame(n)
    f.to_parquet(base / "frame.parquet", index=False)
    status_for(f).to_csv(base / "ts.csv", index=False)
    cfg = {"charlotin": {"snapshot_date": "2099-01-01"}, "frame": {"path": str(base / "frame.parquet")},
           "extract": {"text_status_path": str(base / "ts.csv")},
           "sampling": {"seed": seed, "sizes": SIZES, "out_dir": str(base / "samples"),
                        "small_test_dir": str(base / "small"), "min_readable_frame": min_frame,
                        "year_buckets": BUCKETS, "sample_vs_frame_path": str(base / "svf.md")}}
    p = base / f"cfg_{seed}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, base / "samples"


def _bytes(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


def test_s06_writes_sample_and_strata_files_deterministically(tmp_path, s06):
    for sub in ("a", "b"):
        cfg, _ = _proj(tmp_path / sub)
        s06("--config", str(cfg))
    da, db = tmp_path / "a" / "samples", tmp_path / "b" / "samples"
    for name in ("practice", "pilot20", "validation50"):
        t = pd.read_csv(da / f"{name}.csv", dtype={"decision_id": str})
        st = pd.read_csv(da / f"{name}_strata.csv", dtype={"decision_id": str})
        assert list(t.columns) == list(SAMPLE_COLUMNS) and list(st.columns) == list(STRATA_COLUMNS)
        assert set(t["decision_id"]) == set(st["decision_id"])
        for f in (f"{name}.csv", f"{name}_strata.csv"):
            assert (da / f).read_bytes() == (db / f).read_bytes()
    man = json.loads((da / "manifest.json").read_text())
    assert set(man["strata_hashes"]) == {"practice", "pilot20", "validation50"}


def test_s06_refuses_small_frame(tmp_path, s06):
    cfg, out = _proj(tmp_path, n=250)
    with pytest.raises(SystemExit, match="min_readable_frame"):
        s06("--config", str(cfg))
    assert not out.exists()


def test_s06_write_or_verify_refuses_overwrite_and_writes_nothing(tmp_path, s06):
    cfg, out = _proj(tmp_path)
    s06("--config", str(cfg))
    before = _bytes(out)
    s06("--config", str(cfg))                            # identical re-run is fine
    assert _bytes(out) == before
    (out / "pilot20_strata.csv").write_text("tampered\n")
    (out / "practice.csv").unlink()
    with pytest.raises(SystemExit, match="never overwritten"):
        s06("--config", str(cfg))
    assert not (out / "practice.csv").exists()            # verification happens before any write
    assert (out / "pilot20_strata.csv").read_text() == "tampered\n"


def test_s06_write_or_verify_unit(tmp_path, s06):
    import importlib.util as iu

    spec = iu.spec_from_file_location("t06b", ROOT / "scripts" / "06_draw_samples.py")
    mod = iu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = tmp_path / "x.csv"
    assert mod.write_or_verify(p, "a\n") == "written"
    assert mod.write_or_verify(p, "a\n") == "identical"
    with pytest.raises(SystemExit, match="never overwritten"):
        mod.write_or_verify(p, "b\n")
    assert p.read_text() == "a\n"


def test_s06_topup_needs_batch_and_is_idempotent(tmp_path, s06):
    cfg, out = _proj(tmp_path)
    s06("--config", str(cfg))
    with pytest.raises(SystemExit, match="--batch"):
        s06("--config", str(cfg), "--top-up", "10")
    with pytest.raises(SystemExit, match="validation_topup1.csv"):
        s06("--config", str(cfg), "--top-up", "10", "--batch", "2")      # batch 1 must exist first
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    assert s06.recs[-1]["extra"]["status"] == "written"
    snap = _bytes(out)
    man1 = (out / "manifest_validation_topup1.json").read_text()
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")          # same command: verify only
    assert _bytes(out) == snap and s06.recs[-1]["extra"]["status"] == "identical"
    assert (out / "manifest_validation_topup1.json").read_text() == man1  # manifest not rewritten
    assert not (out / "validation_topup2.csv").exists()
    with pytest.raises(SystemExit, match="never overwritten"):
        s06("--config", str(cfg), "--top-up", "12", "--batch", "1")      # different N for the same batch
    s06("--config", str(cfg), "--top-up", "10", "--batch", "2")
    ids = []
    for name in ("practice", "pilot20", "validation50", "validation_topup1", "validation_topup2"):
        t = pd.read_csv(out / f"{name}.csv", dtype={"decision_id": str})
        assert list(t.columns) == list(SAMPLE_COLUMNS) and (t["set"] == name).all()
        ids += t["decision_id"].tolist()
    assert len(ids) == len(set(ids)) == 93
    st = pd.read_csv(out / "validation_topup2_strata.csv", dtype={"decision_id": str})
    assert list(st.columns) == list(STRATA_COLUMNS)
    # re-verifying batch 1 still works after batch 2 exists (exclusions are batches < K only)
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    assert s06.recs[-1]["extra"]["status"] == "identical"


def test_s06_manifests_untouched_on_rerun_and_rewrite_stamp(tmp_path, s06):
    cfg, out = _proj(tmp_path)
    s06("--config", str(cfg))
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    main_b = (out / "manifest.json").read_bytes()
    top_b = (out / "manifest_validation_topup1.json").read_bytes()
    assert "drawn_at_utc" in json.loads(main_b) and "drawn_at_utc" in json.loads(top_b)
    s06("--config", str(cfg))
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    assert (out / "manifest.json").read_bytes() == main_b
    assert (out / "manifest_validation_topup1.json").read_bytes() == top_b
    (out / "manifest_validation_topup1.json").unlink()
    (out / "manifest.json").unlink()
    s06("--config", str(cfg), "--top-up", "10", "--batch", "1")
    s06("--config", str(cfg))
    for name in ("manifest_validation_topup1.json", "manifest.json"):
        m = json.loads((out / name).read_text())
        assert "manifest_rewritten_at_utc" in m and "drawn_at_utc" not in m
