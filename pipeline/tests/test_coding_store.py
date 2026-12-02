"""Unit tests for src/mismatch/coding_store.py (append-only store, lock, export, guard)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mismatch.coding_store import (
    AppPaths,
    BlindingGuard,
    BlindingViolation,
    CodingStore,
    StoreError,
    latest_by_step,
    load_submission,
    normalize_step1,
    sha256_file,
)
from mismatch.schemas import CodingRecord, validate_step1

CODERS = ["aj", "benji"]


def complete_step1(**over) -> dict:
    s = {
        "variable_a": {"categories": ["fabricated", "misrepresented"],
                       "evidence": {"fabricated": "the case does not exist",
                                    "misrepresented": "it says nothing of the kind"},
                       "other_description": ""},
        "variable_b": {"checks": ["existence", "support"], "explicitness": "explicit",
                       "imposed_or_mentioned": "imposed", "duty_source": ["quoted_rule", "judge_words"],
                       "evidence": "counsel was obligated to read each case cited"},
        "other": {"ai_disclosure_flag": False, "sanction_type": ["monetary"], "ai_tool_confirmed": "",
                  "coder_confidence": "high", "notes": "", "flag_for_discussion": False,
                  "multiple_filers_flag": False},
    }
    s.update(over)
    return s


def judgments(reject_rationale: str = "") -> dict:
    return {
        "fabricated": {"charlotin_value": True, "judgment": "accept", "rationale": ""},
        "misrepresented": {"charlotin_value": True, "judgment": "accept", "rationale": ""},
        "false_quote": {"charlotin_value": False, "judgment": "reject", "rationale": reject_rationale},
    }


@pytest.fixture
def paths(tmp_path) -> AppPaths:
    cfg = {"app": {"data_root": str(tmp_path)}}
    return AppPaths.from_config(cfg)


@pytest.fixture
def store(paths, tmp_path) -> CodingStore:
    return CodingStore(paths, "aj", "practice", CODERS, app_version="t", codebook_version="v0",
                       project_root=tmp_path)


def lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# --- identity -----------------------------------------------------------------

def test_unknown_coder_and_set_rejected(paths, tmp_path):
    with pytest.raises(StoreError):
        CodingStore(paths, "mallory", "practice", CODERS, project_root=tmp_path)
    with pytest.raises(StoreError):
        CodingStore(paths, "aj", "everything", CODERS, project_root=tmp_path)
    with pytest.raises(StoreError):
        CodingStore(paths, "../benji", "practice", CODERS + ["../benji"], project_root=tmp_path)


def test_store_path_is_own_dir(store, paths):
    assert store.path == (paths.local_dir / "aj" / "practice.jsonl").resolve()


# --- append-only and latest-record logic ---------------------------------------

def test_every_save_appends_and_latest_wins(store):
    r1 = store.save_blind("1", {"variable_a": {"categories": ["fabricated"]}})
    assert r1["complete"] is False
    r2 = store.save_blind("1", complete_step1(), seconds_spent=12.5)
    assert r2["complete"] is True
    recs = lines(store.path)
    assert [r["record_id"] for r in recs] == [r1["record_id"], r2["record_id"]]
    assert store.state("1").blind["record_id"] == r2["record_id"]
    assert store.state("1").seconds_total == pytest.approx(12.5)
    # earlier bytes untouched
    first = store.path.read_text().splitlines()[0]
    store.save_blind("1", complete_step1())
    assert store.path.read_text().splitlines()[0] == first


def test_record_follows_contract(store):
    rec = store.save_blind("1", complete_step1())
    assert set(rec) <= set(CodingRecord.__annotations__)
    for k in ("schema_version", "record_id", "coder_id", "set", "decision_id", "step", "saved_at",
              "complete", "seconds_spent", "app_version", "codebook_version"):
        assert k in rec
    assert rec["variable_b"]["max_level"] == "support"
    assert validate_step1(rec) == []


def test_require_complete_refuses_and_writes_nothing(store):
    with pytest.raises(StoreError, match="incomplete"):
        store.save_blind("1", {"variable_a": {"categories": []}}, require_complete=True)
    assert not store.path.exists()


def test_normalize_drops_unselected_evidence_and_blanks_none_stated():
    s = complete_step1()
    s["variable_a"]["categories"] = ["fabricated"]
    s["variable_b"] = {"checks": ["none_stated"], "explicitness": "explicit", "imposed_or_mentioned": "imposed",
                       "duty_source": ["judge_words"], "evidence": "x"}
    n = normalize_step1(s)
    assert list(n["variable_a"]["evidence"]) == ["fabricated"]
    assert n["variable_b"] == {"checks": ["none_stated"], "max_level": "none_stated", "explicitness": None,
                               "imposed_or_mentioned": None, "duty_source": [], "evidence": ""}
    assert validate_step1(n) == []


def test_truncated_last_line_is_skipped_and_next_append_is_clean(store):
    store.save_blind("1", complete_step1())
    with open(store.path, "a") as fh:
        fh.write('{"decision_id": "2", "step": "bli')  # simulated crash mid-write
    assert len(store.records()) == 1
    assert store.corrupt_lines == [2]
    store.save_blind("2", complete_step1())
    assert [r["decision_id"] for r in store.records()] == ["1", "2"]


def test_latest_by_step():
    recs = [{"decision_id": "1", "step": "blind", "n": 1}, {"decision_id": "1", "step": "reveal", "n": 2},
            {"decision_id": "1", "step": "blind", "n": 3}]
    out = latest_by_step(recs)
    assert out[("1", "blind")]["n"] == 3 and out[("1", "reveal")]["n"] == 2


# --- step order, lock and amend ------------------------------------------------

def test_reveal_requires_complete_blind(store):
    with pytest.raises(StoreError):
        store.mark_revealed("1")
    store.save_blind("1", {"variable_a": {"categories": ["fabricated"]}})
    with pytest.raises(StoreError):
        store.mark_revealed("1")
    with pytest.raises(StoreError):
        store.save_reveal("1", judgments("x"))


def test_lock_after_reveal_and_amend_keeps_blind(store):
    blind = store.save_blind("1", complete_step1())
    marker = store.mark_revealed("1")
    assert marker["step"] == "reveal" and marker["complete"] is False
    assert store.mark_revealed("1")["record_id"] == marker["record_id"]  # idempotent
    assert store.is_locked("1")
    with pytest.raises(StoreError, match="locked"):
        store.save_blind("1", complete_step1())
    changed = complete_step1()
    changed["other"]["coder_confidence"] = "low"
    with pytest.raises(StoreError, match="reason"):
        store.save_amend("1", changed, reason="  ")
    with pytest.raises(StoreError, match="Nothing changed"):
        store.save_amend("1", complete_step1(), reason="r")
    bad = complete_step1()
    bad["variable_a"]["evidence"] = {}
    with pytest.raises(StoreError, match="incomplete"):
        store.save_amend("1", bad, reason="r")
    a1 = store.save_amend("1", changed, reason="misread confidence")
    assert a1["supersedes"] == blind["record_id"] and a1["amend_reason"] == "misread confidence"
    changed2 = complete_step1()
    changed2["other"]["notes"] = "second"
    a2 = store.save_amend("1", changed2, reason="note")
    assert a2["supersedes"] == a1["record_id"]
    st = store.state("1")
    assert st.blind["record_id"] == blind["record_id"]  # blind record never lost
    assert store.current_step1("1")["other"]["notes"] == "second"


def test_amend_requires_lock(store):
    store.save_blind("1", complete_step1())
    with pytest.raises(StoreError, match="not locked"):
        store.save_amend("1", complete_step1(), reason="r")


def test_step2_validation(store):
    store.save_blind("1", complete_step1())
    store.mark_revealed("1")
    with pytest.raises(StoreError, match="rationale"):
        store.save_reveal("1", judgments(""), require_complete=True)
    draft = store.save_reveal("1", judgments(""))
    assert draft["complete"] is False
    done = store.save_reveal("1", judgments("Court never mentions a quotation"))
    assert done["complete"] is True
    assert store.state("1").done


# --- resume ---------------------------------------------------------------------

def test_resume_index(store):
    order = ["1", "2", "3"]
    assert store.resume_index(order) == 0
    store.save_blind("2", {"variable_a": {"categories": ["fabricated"]}})
    assert store.resume_index(order) == 1  # last touched, not finished
    for d in ("1", "2"):
        store.save_blind(d, complete_step1())
        store.mark_revealed(d)
        store.save_reveal(d, judgments("r"))
    assert store.resume_index(order) == 2
    store.save_blind("3", {}, skipped=True)
    assert store.state("3").status == "skipped"
    assert store.resume_index(order) == 2  # only skipped one left


# --- export ---------------------------------------------------------------------

def _finish(store, d):
    store.save_blind(d, complete_step1())
    store.mark_revealed(d)
    store.save_reveal(d, judgments("r"))


def test_export_refuses_incomplete(store, paths):
    _finish(store, "1")
    store.save_blind("2", complete_step1())
    res = store.export(["1", "2"])
    assert not res.ok and res.incomplete == ["2"]
    assert not (paths.submissions_dir / "aj_practice.jsonl").exists()


def test_forced_export_is_recorded(store, paths):
    _finish(store, "1")
    res = store.export(["1", "2"], force=True)
    assert res.ok and res.forced and res.incomplete == ["2"]
    meta = json.loads((paths.submissions_dir / "aj_practice.export.json").read_text())
    assert meta["forced"] is True and meta["incomplete_decision_ids"] == ["2"]


def test_export_writes_hash_and_archives_previous(store, paths):
    for d in ("1", "2"):
        _finish(store, d)
    store.save_blind("99", complete_step1())  # not in the set: excluded
    res = store.export(["1", "2"])
    assert res.ok and not res.forced
    out = paths.submissions_dir / "aj_practice.jsonl"
    side = paths.submissions_dir / "aj_practice.jsonl.sha256"
    assert side.read_text() == f"{sha256_file(out)}  aj_practice.jsonl\n"
    recs = load_submission(out)
    assert {r["decision_id"] for r in recs} == {"1", "2"} and len(recs) == 6
    res2 = store.export(["1", "2"])
    assert res2.archived and all(p.name.startswith("aj_practice.") for p in res2.archived)
    out.write_text(out.read_text() + "\n")
    with pytest.raises(StoreError, match="checksum"):
        load_submission(out)


# --- blinding guard -------------------------------------------------------------

def test_guard_blocks_other_coder_llm_runs_and_results(paths, tmp_path):
    g = BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)
    for p in [paths.local_dir / "benji" / "practice.jsonl",
              paths.local_dir / "benji",
              paths.submissions_dir / "benji_practice.jsonl",
              paths.submissions_dir / "archive" / "benji_practice.x.jsonl",
              paths.submissions_dir,
              tmp_path / "llm_runs" / "run1" / "outputs.jsonl",
              tmp_path / "results" / "override_log.csv",
              tmp_path / "data" / "processed" / "gold_practice.parquet",
              tmp_path / "somewhere_else.txt",
              paths.local_dir / "aj" / ".." / "benji" / "practice.jsonl"]:
        with pytest.raises(BlindingViolation):
            g.check(p)
    # allowed
    for p in [paths.local_dir / "aj" / "practice.jsonl", paths.submissions_dir / "aj_practice.jsonl",
              paths.text_dir / "1.txt", paths.frame_path, paths.samples_dir / "practice.csv"]:
        g.check(p)


def test_guard_follows_symlinks(paths, tmp_path):
    other = paths.local_dir / "benji"
    other.mkdir(parents=True)
    (other / "practice.jsonl").write_text("{}\n")
    paths.text_dir.mkdir(parents=True)
    link = paths.text_dir / "sneaky.txt"
    link.symlink_to(other / "practice.jsonl")
    g = BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)
    with pytest.raises(BlindingViolation):
        g.read_text(link)


def test_store_never_reads_other_coder(paths, tmp_path):
    other = CodingStore(paths, "benji", "practice", CODERS, project_root=tmp_path)
    other.save_blind("1", complete_step1())
    mine = CodingStore(paths, "aj", "practice", CODERS, project_root=tmp_path)
    assert mine.records() == []
    assert mine.state("1").status == "not_started"


# --- fix round 1 ------------------------------------------------------------------

def test_topup_sets_accepted_and_bad_names_refused(paths, tmp_path):
    from mismatch.coding_store import validate_set

    assert validate_set("validation_topup1") == "validation_topup1"
    assert validate_set("validation_topup12") == "validation_topup12"
    s = CodingStore(paths, "aj", "validation_topup1", CODERS, project_root=tmp_path)
    assert s.path.name == "validation_topup1.jsonl"
    for bad in ("validation_topup0", "validation_topupX", "validation_topup", "validation_topup01",
                "pilot21", "", "../benji"):
        with pytest.raises(StoreError, match="validation_topup<k>"):
            validate_set(bad)


def test_skip_marks_only_incomplete_drafts(store):
    rec = store.save_blind("1", complete_step1(), skipped=True)
    assert rec["complete"] is True and "skipped" not in rec
    assert store.state("1").status == "step1_saved"
    draft = store.save_blind("2", {"variable_a": {"categories": ["fabricated"]}}, skipped=True)
    assert draft["complete"] is False and draft["skipped"] is True
    assert store.state("2").status == "skipped"


def test_submission_roundtrip_through_agreement_equals_store(store, paths):
    """store -> export -> agreement.load_submission -> tables equal the store's current state."""
    import pandas as pd

    from mismatch import agreement as AG

    ids = ["1", "2", "3"]
    _finish(store, "1")
    # 2: complete Step 1, then edited (still complete) and Skip pressed, then finished.
    store.save_blind("2", complete_step1())
    edited = complete_step1()
    edited["other"] = dict(edited["other"], coder_confidence="low", notes="re-read")
    edited["variable_a"] = {"categories": ["fabricated"], "evidence": {"fabricated": "no such case"},
                            "other_description": ""}
    store.save_blind("2", edited, skipped=True)
    store.mark_revealed("2")
    store.save_reveal("2", judgments(""))           # draft (reject without rationale)
    store.save_reveal("2", judgments("not quoted"))  # latest, complete
    # 3: skipped draft first, then completed.
    store.save_blind("3", {"variable_a": {"categories": ["misrepresented"]}}, skipped=True)
    store.save_blind("3", complete_step1(variable_b={"checks": ["none_stated"]}))
    store.mark_revealed("3")
    store.save_reveal("3", judgments("r3"))

    res = store.export(ids)
    assert res.ok and not res.forced
    recs = AG.load_submission(res.path)
    assert AG.check_submission(recs, "aj", "practice", expected_ids=ids) == []

    got = AG.records_to_table(recs, "blind")
    want = AG.normalize_label_table(pd.DataFrame([AG.step1_to_row(d, store.current_step1(d)) for d in ids]))
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))
    assert got.set_index("decision_id").loc["2", "a_misrepresented"] == False  # noqa: E712 (edited labels)

    ch = AG.charlotin_table(recs).set_index("decision_id")
    for d in ids:
        rv = store.state(d).reveal["charlotin"]
        for c, j in rv.items():
            assert ch.loc[d, f"{c}_judgment"] == j["judgment"]
            assert bool(ch.loc[d, f"{c}_charlotin_value"]) == j["charlotin_value"]
            assert ch.loc[d, f"{c}_rationale"] == j["rationale"]
    assert ch.loc["2", "false_quote_rationale"] == "not quoted"


def test_symlinked_own_dir_refused(paths, tmp_path):
    other = paths.local_dir / "benji"
    other.mkdir(parents=True)
    (other / "practice.jsonl").write_text("{}\n")
    (paths.local_dir / "aj").symlink_to(other, target_is_directory=True)
    with pytest.raises(BlindingViolation, match="benji"):
        BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)
    with pytest.raises(BlindingViolation):
        CodingStore(paths, "aj", "practice", CODERS, project_root=tmp_path)


def test_symlinked_own_dir_outside_refused(paths, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    paths.local_dir.mkdir(parents=True)
    (paths.local_dir / "aj").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(BlindingViolation, match="real folder"):
        BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)


def test_symlinked_own_file_to_other_coder_refused(paths, tmp_path):
    other = paths.local_dir / "benji"
    other.mkdir(parents=True)
    (other / "practice.jsonl").write_text("{}\n")
    (paths.local_dir / "aj").mkdir()
    (paths.local_dir / "aj" / "practice.jsonl").symlink_to(other / "practice.jsonl")
    with pytest.raises(BlindingViolation):
        CodingStore(paths, "aj", "practice", CODERS, project_root=tmp_path)


def test_guard_refuses_strata_files(paths, tmp_path):
    g = BlindingGuard(paths, "aj", CODERS, project_root=tmp_path)
    with pytest.raises(BlindingViolation, match="strata"):
        g.check(paths.samples_dir / "practice_strata.csv")
    g.check(paths.samples_dir / "practice.csv")
