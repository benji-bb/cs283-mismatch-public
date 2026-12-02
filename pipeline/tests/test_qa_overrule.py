"""QA (tester A): the Charlotin overrule rule (instructor comment I-3; spec 4; D-010).

Rule: final Variable A for a core category = Charlotin's value, unless BOTH coders reject
it, in which case it flips. Gold core Variable A comes ONLY from this rule.

Complementary to tests/test_reconcile.py (which applies one combination to all three
categories of a decision). Here every category of one decision gets a DIFFERENT
combination (a Latin design), so a mix-up between categories or coders would be caught;
the rule is also run through scripts 08 -> 09 on exported files, with the coder order
swapped, and through the A-only (flagged_review) path.

All coding records are synthetic test data generated in tmp_path; nothing is written to
the real coding/ directory and none of it is a human label.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mismatch import agreement as A
from mismatch import reconcile as R
from mismatch import schemas as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
import synth  # noqa: E402

CORE = S.CORE_CATEGORIES

#: The truth table written out literally (not computed with the rule under test).
TRUTH_TABLE = [
    # charlotin, coder1, coder2, final
    (True, "accept", "accept", True),
    (True, "accept", "reject", True),
    (True, "reject", "accept", True),
    (True, "reject", "reject", False),
    (False, "accept", "accept", False),
    (False, "accept", "reject", False),
    (False, "reject", "accept", False),
    (False, "reject", "reject", True),
]
COMBOS = [row[:3] for row in TRUTH_TABLE]
EXPECTED = {row[:3]: row[3] for row in TRUTH_TABLE}
#: Offsets so each category of one decision gets a different combination.
OFFSETS = {"fabricated": 0, "misrepresented": 3, "false_quote": 5}


def combo_for(i: int, cat: str):
    return COMBOS[(i + OFFSETS[cat]) % 8]


# ---------------------------------------------------------------------------- schemas.overrule


@pytest.mark.parametrize("cv,j1,j2,final", TRUTH_TABLE)
def test_schemas_overrule_truth_table(cv, j1, j2, final):
    assert S.overrule(cv, j1, j2) is final
    assert S.overrule(cv, j2, j1) is final  # coder order never matters


def test_truth_table_is_complete():
    assert set(COMBOS) == set(itertools.product([True, False], S.CHARLOTIN_JUDGMENTS, S.CHARLOTIN_JUDGMENTS))


@pytest.mark.parametrize("bad", ["Reject", "REJECT", "accept ", "", None, "yes", True])
def test_schemas_overrule_rejects_unknown_judgments(bad):
    with pytest.raises(ValueError):
        S.overrule(True, bad, "accept")
    with pytest.raises(ValueError):
        S.overrule(False, "reject", bad)


# ---------------------------------------------------------------------------- reconcile() on records


def latin_records(set_name: str = "validation30", c1: str = "aj", c2: str = "benji",
                  blind_cats_1=("fabricated",), blind_cats_2=("fabricated",)):
    """8 decisions; decision i, category c uses combination combo_for(i, c)."""
    r1, r2 = [], []
    for i in range(8):
        d = f"L{i}"
        ch = {c: combo_for(i, c)[0] for c in CORE}
        j1 = {c: combo_for(i, c)[1] for c in CORE}
        j2 = {c: combo_for(i, c)[2] for c in CORE}
        r1.append(synth.record(c1, set_name, d, "blind", "2026-11-17T10:00:00Z", synth.step1(cats=list(blind_cats_1))))
        r2.append(synth.record(c2, set_name, d, "blind", "2026-11-17T10:00:00Z", synth.step1(cats=list(blind_cats_2))))
        r1.append(synth.record(c1, set_name, d, "reveal", "2026-11-17T11:00:00Z", synth.reveal_body(ch, j1)))
        r2.append(synth.record(c2, set_name, d, "reveal", "2026-11-17T11:00:00Z", synth.reveal_body(ch, j2)))
    return r1, r2


def run_reconcile(r1, r2, resolutions=None, c1="aj", c2="benji", set_name="validation30"):
    return R.reconcile(set_name, A.records_to_table(r1), A.records_to_table(r2),
                       A.charlotin_table(r1), A.charlotin_table(r2), resolutions,
                       coder_1=c1, coder_2=c2,
                       amend_1=A.records_to_table(r1, "amend"), amend_2=A.records_to_table(r2, "amend"))


def assert_latin_gold(gold: pd.DataFrame, log: pd.DataFrame, swapped: bool = False):
    g = gold.astype({"decision_id": str}).set_index("decision_id")
    for i in range(8):
        for c in CORE:
            cv, j1, j2 = combo_for(i, c)
            want = EXPECTED[(cv, j1, j2)]
            assert bool(g.loc[f"L{i}", f"a_{c}"]) is want, (i, c, cv, j1, j2)
            row = log[(log["decision_id"].astype(str) == f"L{i}") & (log["category"] == c)]
            assert len(row) == 1
            row = row.iloc[0]
            assert str(row["final_value"]).lower() == str(want).lower()
            assert str(row["charlotin_value"]).lower() == str(cv).lower()
            assert str(row["overruled"]).lower() == str(want != cv).lower()
            assert int(row["n_reject"]) == [j1, j2].count("reject")
            got_j = (row["coder1_judgment"], row["coder2_judgment"])
            assert got_j == ((j2, j1) if swapped else (j1, j2))
            for k in (1, 2):
                if row[f"coder{k}_judgment"] == "reject":
                    assert str(row[f"coder{k}_rationale"]).strip()  # rationale carried for every reject


def test_reconcile_latin_design_every_category_every_combo():
    r1, r2 = latin_records()
    out = run_reconcile(r1, r2)
    assert_latin_gold(out.gold, out.override_log)
    for c in CORE:
        pc = out.summary["per_category"][c]
        assert pc == {"pairs": 8, "both_accept": 2, "one_reject_retained": 4, "both_reject_overruled": 2,
                      "flipped_true_to_false": 1, "flipped_false_to_true": 1}
    o = out.summary["overall"]
    assert (o["pairs"], o["both_reject_overruled"]) == (24, 6)
    assert o["overrule_rate"] == pytest.approx(0.25)


def test_gold_a_ignores_blind_a_labels():
    """Both coders' blind A says every category (or none of them); gold A is unaffected."""
    base = run_reconcile(*latin_records()).gold
    all_cats = run_reconcile(*latin_records(blind_cats_1=CORE, blind_cats_2=CORE)).gold
    # blind A differs between coders only on core categories -> review-only rows, no resolution needed
    mixed = run_reconcile(*latin_records(blind_cats_1=("misrepresented", "false_quote"),
                                         blind_cats_2=("fabricated",))).gold
    cols = [f"a_{c}" for c in CORE]
    pd.testing.assert_frame_equal(base[cols], all_cats[cols])
    pd.testing.assert_frame_equal(base[cols], mixed[cols])


def test_resolution_written_on_variable_a_review_row_is_ignored():
    """A 'resolution' typed into a variable_a_for_review row must not change gold A (D-010)."""
    r1, r2 = latin_records(blind_cats_1=("fabricated", "misrepresented"), blind_cats_2=("fabricated",))
    dis = A.build_disagreements(A.records_to_table(r1), A.records_to_table(r2), name_1="aj", name_2="benji")
    review = dis[dis["field"] == "a_misrepresented"]
    assert len(review) == 8 and set(review["reason"]) == {"variable_a_for_review"}
    assert not review["resolution_required"].any()
    dis.loc[review.index, "resolution"] = "true"
    dis.loc[review.index, "resolution_rationale"] = "coders discussed and want to force true"
    out = run_reconcile(r1, r2, resolutions=dis)
    assert_latin_gold(out.gold, out.override_log)
    assert set(out.gold["resolution_source"]) == {"agreement"}


def test_amend_after_reveal_does_not_change_gold_a():
    r1, r2 = latin_records()
    for i in range(8):
        r1.append(synth.record("aj", "validation30", f"L{i}", "amend", "2026-11-17T12:00:00Z",
                               synth.step1(cats=list(CORE))))
    out = run_reconcile(r1, r2)
    assert_latin_gold(out.gold, out.override_log)


def test_derived_mismatch_uses_overruled_a():
    """Charlotin says no misrepresentation; both coders reject that -> final misrepresented=True,
    and with max B = existence the gold row is a mismatch even though blind A lacked it."""
    ch = {"fabricated": True, "misrepresented": False, "false_quote": False}
    r1 = [synth.record("aj", "s", "D1", "blind", "t1", synth.step1(cats=["fabricated"], checks=["existence"])),
          synth.record("aj", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {"misrepresented": "reject"}))]
    r2 = [synth.record("benji", "s", "D1", "blind", "t1", synth.step1(cats=["fabricated"], checks=["existence"])),
          synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {"misrepresented": "reject"}))]
    g = run_reconcile(r1, r2, set_name="s").gold.iloc[0]
    assert bool(g["a_misrepresented"]) is True
    assert bool(g["mismatch"]) is True and bool(g["restricted_eligible"]) is True
    # only one reject -> retained False -> no mismatch
    r2[1] = synth.record("benji", "s", "D1", "reveal", "t2", synth.reveal_body(ch, {}))
    g = run_reconcile(r1, r2, set_name="s").gold.iloc[0]
    assert bool(g["a_misrepresented"]) is False and bool(g["mismatch"]) is False


def test_a_only_flagged_review_path_applies_same_rule():
    r1, r2 = latin_records(set_name="flagged_review")
    out = R.reconcile("flagged_review", None, None, A.charlotin_table(r1), A.charlotin_table(r2), None,
                      coder_1="aj", coder_2="benji", a_only=True)
    assert_latin_gold(out.gold, out.override_log)
    assert set(out.gold["resolution_source"]) == {"a_only"}


# ---------------------------------------------------------------------------- scripts 08 -> 09 on exports


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location("qa_" + name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(tmp_path: Path, coders) -> Path:
    cfg = {
        "project": {"coders": list(coders)},
        "frame": {"path": str(tmp_path / "no_frame.parquet")},
        "agreement": {"submissions_dir": str(tmp_path / "subs"), "samples_dir": str(tmp_path / "samples"),
                      "output_dir": str(tmp_path / "agreement"), "gold_dir": str(tmp_path / "processed"),
                      "override_log_path": str(tmp_path / "results" / "override_log.csv"),
                      "bootstrap_reps": 50, "bootstrap_seed": 1},
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.mark.parametrize("coders", [("aj", "benji"), ("benji", "aj")])
def test_scripts_08_09_apply_rule_on_exported_files(tmp_path, monkeypatch, coders):
    m08, m09 = _load_script("08_agreement.py"), _load_script("09_reconcile.py")
    for m in (m08, m09):
        monkeypatch.setattr(m, "write_run_record", lambda *a, **k: None)  # keep the real results/ untouched
    cfgp = _cfg(tmp_path, coders)
    r_aj, r_benji = latin_records()
    synth.write_submission(tmp_path / "subs" / "aj_validation30.jsonl", r_aj)
    synth.write_submission(tmp_path / "subs" / "benji_validation30.jsonl", r_benji)
    samples = tmp_path / "samples"
    samples.mkdir()
    pd.DataFrame({"decision_id": [f"L{i}" for i in range(8)]}).to_csv(samples / "validation30.csv", index=False)

    assert m08.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    metrics = json.loads((tmp_path / "agreement" / "validation30" / "metrics.json").read_text())
    ch = metrics["step2_charlotin"]
    for c in CORE:
        assert (ch[c]["both_accept"], ch[c]["one_reject"], ch[c]["both_reject"]) == (2, 4, 2)
    assert ch["overall"]["overrule_rate"] == pytest.approx(0.25)

    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 0
    gold = pd.read_parquet(tmp_path / "processed" / "gold_validation30.parquet")
    log = pd.read_csv(tmp_path / "results" / "override_log.csv", dtype={"decision_id": str})
    assert len(gold) == 8 and len(log) == 24
    assert_latin_gold(gold, log, swapped=(coders[0] == "benji"))
    assert list(log.columns) == list(S.OVERRIDE_LOG_COLUMNS)
    assert set(log["coder1_id"]) == {coders[0]} and set(log["coder2_id"]) == {coders[1]}


def test_script_09_refuses_tampered_export(tmp_path, monkeypatch):
    """Editing an exported file after export (e.g. flipping a judgment) breaks its hash: refused."""
    m09 = _load_script("09_reconcile.py")
    monkeypatch.setattr(m09, "write_run_record", lambda *a, **k: None)
    cfgp = _cfg(tmp_path, ("aj", "benji"))
    r_aj, r_benji = latin_records()
    synth.write_submission(tmp_path / "subs" / "aj_validation30.jsonl", r_aj)
    p = synth.write_submission(tmp_path / "subs" / "benji_validation30.jsonl", r_benji)
    p.write_text(p.read_text().replace('"judgment": "accept"', '"judgment": "reject"', 1))
    assert m09.main(["--set", "validation30", "--config", str(cfgp)]) == 1
    assert not (tmp_path / "processed" / "gold_validation30.parquet").exists()
