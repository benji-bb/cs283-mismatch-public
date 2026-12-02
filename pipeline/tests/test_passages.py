"""Tests for mismatch.passages (PassageFile contract, offsets into raw text)."""
from __future__ import annotations

from mismatch import passages as ps
from mismatch.schemas import PassageFile, SCHEMA_VERSION

PCFG = {"window_chars": 30, "keywords": ["verif(y|ied|ication)", "Rule 11", "\\bread\\b"], "extra_keywords": []}


def test_find_passages_merges_and_offsets():
    text = ("x " * 100) + "Counsel must verify. Rule 11 applies." + (" y" * 200) + " They did not read it." + (" z" * 50)
    pas = ps.find_passages(text, ps.keyword_patterns(PCFG), 30)
    assert len(pas) == 2
    first, second = pas
    assert first["keywords"] == ["verification:verif(y|ied|ication)", "verification:Rule 11"]  # merged
    assert second["keywords"] == ["verification:\\bread\\b"]
    for p in pas:
        assert text[p["start"]:p["end"]] == p["text"]
        assert p["start"] == 0 or text[p["start"] - 1].isspace()     # snapped to whitespace
    assert first["end"] < second["start"]


def test_no_hits_and_word_boundary():
    assert ps.find_passages("nothing relevant; thread already", ["\\bread\\b"], 30) == []


def test_build_passage_file_contract():
    text = "The court must verify citations."
    pf = ps.build_passage_file("12", text, "abc", PCFG)
    assert set(pf) == set(PassageFile.__annotations__)
    assert pf["schema_version"] == SCHEMA_VERSION and pf["decision_id"] == "12" and pf["text_sha256"] == "abc"
    assert pf["window_chars"] == 30 and len(pf["passages"]) == 1
    assert ps.validate_passage_file(pf, text) == []


def test_validate_detects_bad_offsets():
    pf = {"passages": [{"start": 0, "end": 5, "text": "wrong", "keywords": ["k"]}]}
    assert ps.validate_passage_file(pf, "hello world")


def test_config_hash_changes_with_keywords_and_window():
    h = ps.keywords_config_hash(PCFG)
    assert h != ps.keywords_config_hash({**PCFG, "extra_keywords": ["sanction"]})
    assert h != ps.keywords_config_hash({**PCFG, "window_chars": 400})
    assert h == ps.keywords_config_hash(dict(PCFG))


def test_project_keywords_compile():
    from mismatch.config import load_config

    pats = ps.keyword_patterns(load_config()["passages"])
    assert "verification:Rule 11" in pats and any(p.startswith("error:") for p in pats)


def test_error_group_tagged_and_merged():
    cfg = {**PCFG, "error_keywords": ["fictitious", "\\bAI\\b"]}
    text = ("x " * 100) + "Counsel must verify. The cases are fictitious." + (" y" * 300) + " Use of AI tools." + (" z" * 50)
    pas = ps.find_passages(text, ps.keyword_patterns(cfg), 30)
    assert len(pas) == 2
    assert pas[0]["keywords"] == ["verification:verif(y|ied|ication)", "error:fictitious"]
    assert pas[1]["keywords"] == ["error:\\bAI\\b"]
    assert ps.split_tag(pas[1]["keywords"][0]) == ("error", "\\bAI\\b")
    assert ps.find_passages("said aide", ps.keyword_patterns(cfg), 30) == []   # \bAI\b is whole-word
    assert ps.keywords_config_hash(cfg) != ps.keywords_config_hash(PCFG)


# ------------------------------------------------------------------ script 05 (fix round 1)
def _s05_project(tmp_path):
    import pandas as pd
    import yaml

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    for did in ("1", "2", "9"):
        (text_dir / f"{did}.txt").write_text(f"Decision {did}. Counsel must verify each citation under Rule 11.")
    pd.DataFrame({"decision_id": ["1", "2"]}).to_parquet(tmp_path / "frame.parquet", index=False)
    pd.DataFrame({"decision_id": ["1", "2", "9"], "quality_flag": ["ok", "low", "ok"]}).to_csv(
        tmp_path / "q.csv", index=False)
    pdir = tmp_path / "data_root" / "pass"
    pdir.mkdir(parents=True)
    (pdir / "9.json").write_text("{}")                  # orphan: 9 is not in the frame
    (pdir / "77.json").write_text("{}")                 # orphan
    (tmp_path / "samples").mkdir()
    cfg = {"passages": PCFG, "frame": {"path": str(tmp_path / "frame.parquet")},
           "sampling": {"out_dir": str(tmp_path / "samples")},
           "extract": {"quality_path": str(tmp_path / "q.csv"), "text_dir": str(text_dir)},
           "app": {"data_root": str(tmp_path / "data_root"), "passages_dir": "pass"}}
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, pdir


def _s05(monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("t05_passages", Path(__file__).resolve().parents[1]
                                                  / "scripts" / "05_extract_passages.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = []
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: recs.append(k))
    return mod, recs


def test_s05_config_dir_prune_and_aggregate_hash(tmp_path, monkeypatch):
    import pytest

    cfg, pdir = _s05_project(tmp_path)
    mod, recs = _s05(monkeypatch)
    with pytest.raises(SystemExit, match="more than 20%"):     # 2 of 2 existing files would move
        mod.main(["--config", str(cfg)])
    assert (pdir / "9.json").exists() and (pdir / "77.json").exists()
    mod.main(["--config", str(cfg), "--force-prune"])
    assert sorted(p.name for p in pdir.glob("*.json")) == ["1.json", "2.json"]   # written to app.passages_dir
    r = recs[-1]
    assert r["extra"]["pruned_files"] == ["77.json", "9.json"] and r["counts"]["pruned"] == 2
    moved = sorted(p.name for p in (pdir / "_orphaned").rglob("*.json"))
    assert moved == ["77.json", "9.json"] and r["extra"]["orphaned_dir"].startswith(str(pdir / "_orphaned"))
    assert r["counts"]["built"] == 2 and r["extra"]["passages_dir"] == str(pdir)
    agg = r["extra"]["passages_aggregate_sha256"]
    assert agg == mod.aggregate_hash(pdir)[0] and len(agg) == 64
    mod.main(["--config", str(cfg)])                    # idempotent: nothing rebuilt or pruned, same hash
    assert recs[-1]["counts"]["built"] == 0 and recs[-1]["counts"]["pruned"] == 0
    assert recs[-1]["extra"]["passages_aggregate_sha256"] == agg
    (pdir / "2.json").write_text((pdir / "2.json").read_text() + " ")
    assert mod.aggregate_hash(pdir)[0] != agg


def test_s05_ids_from_clear_error(tmp_path, monkeypatch):
    import pytest

    cfg, _ = _s05_project(tmp_path)
    mod, _ = _s05(monkeypatch)
    with pytest.raises(SystemExit, match="not found"):
        mod.main(["--config", str(cfg), "--ids-from", str(tmp_path / "missing.csv")])


def test_s05_refuses_orphans_in_samples_and_empty_frame(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    cfg, pdir = _s05_project(tmp_path)
    for i in range(10):                                 # keep the orphan share under 20%
        (pdir / f"{100 + i}.json").write_text("{}")
    pd.DataFrame({"decision_id": [str(100 + i) for i in range(10)] + ["1", "2"]}).to_parquet(
        tmp_path / "frame.parquet", index=False)
    pd.DataFrame({"decision_id": ["9"], "set": ["pilot20"], "order": [1]}).to_csv(
        tmp_path / "samples" / "pilot20.csv", index=False)
    mod, recs = _s05(monkeypatch)
    with pytest.raises(SystemExit, match="listed in sample files"):
        mod.main(["--config", str(cfg)])
    assert (pdir / "9.json").exists()
    (tmp_path / "samples" / "pilot20.csv").unlink()
    mod.main(["--config", str(cfg)])                    # 2 of 12 orphans (17%), none in samples: moved
    assert recs[-1]["extra"]["pruned_files"] == ["77.json", "9.json"]
    pd.DataFrame({"decision_id": pd.Series([], dtype=str)}).to_parquet(tmp_path / "frame.parquet", index=False)
    with pytest.raises(SystemExit, match="frame is empty"):
        mod.main(["--config", str(cfg)])
    assert len(list(pdir.glob("*.json"))) == 12
