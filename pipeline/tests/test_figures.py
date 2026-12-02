"""Smoke test for mismatch.figures / scripts/15: draw every figure from the real stored
results into a tmp dir (skipped if the results files are not present)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_agreement import _load_script

ROOT = Path(__file__).resolve().parents[1]
AN_DIR = ROOT / "results" / "analysis"
NEEDED = [AN_DIR / f for f in ("attrition.csv", "crosstab.csv", "robustness.csv", "trend.csv", "results.json")]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="stored analysis results not present")
def test_figures_script_writes_all_figures(tmp_path, monkeypatch):
    mod = _load_script("15_figures.py")
    written = []
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: written.append(k))  # keep the real run log clean
    for r in mod.DEFAULT_ROUNDS:
        if not (ROOT / r["path"]).exists():
            pytest.skip(f"agreement table {r['path']} not present")
    assert mod.main(["--out", str(tmp_path)]) == 0
    from mismatch.figures import FIGURE_NAMES
    for name in FIGURE_NAMES:
        for ext in ("png", "pdf"):
            p = tmp_path / f"{name}.{ext}"
            assert p.exists() and p.stat().st_size > 1000, p
    nums = json.loads((tmp_path / "figure_numbers.json").read_text())
    res = json.loads((AN_DIR / "results.json").read_text())
    main = nums["fig4_robustness"]["All decisions that state a duty"]
    assert (main["k"], main["n"]) == (res["main"]["k"], res["main"]["n"])
    assert nums["fig1_flow"]["States a verification duty"]["n"] == res["main"]["n"]
    assert written, "run record not written"


def test_period_bounds():
    from mismatch.figures import period_bounds
    a, b = period_bounds("2025Q3")
    assert (a.month, b.month) == (7, 10)
    a, b = period_bounds("2026H2")
    assert (a.month, b.year) == (7, 2027)
