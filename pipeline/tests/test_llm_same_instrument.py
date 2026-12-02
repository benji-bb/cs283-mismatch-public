"""D-044: the LLM labeller is prompted exactly like the human coders (prompt label_v3).

(a) the system prompt holds the rulebook's shared instrument byte for byte and nothing from
    sections C-E; (b) a mock LLM JSON answer converts to exactly the record the coding app
    saves for the same answers; (c) the evidence check covers every "yes"; (d) excluded,
    derivative and B1 = "no" cases; (e) the LLM-vs-gold gate runs end to end with MockClient.

All answers and texts here are synthetic test data, not labels.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "llm"))
import coding_helpers as H  # noqa: E402
import llm_project as P  # noqa: E402

from mismatch import agreement as A  # noqa: E402
from mismatch import evidence_check as E  # noqa: E402
from mismatch import llm_label as L  # noqa: E402
from mismatch import schemas as S  # noqa: E402
from mismatch.coding_store import normalize_step1  # noqa: E402
from mismatch.config import load_config  # noqa: E402
from mismatch.llm_client import LLMResponse, MockClient, Usage  # noqa: E402

MARKER = "<!-- END OF SHARED INSTRUMENT"


def _resp(obj) -> LLMResponse:
    return LLMResponse("c", json.dumps(obj), "end_turn", Usage(), "m")


def _script(name: str):
    spec = importlib.util.spec_from_file_location("same_instr_" + name[:2], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- (a) the instrument


def test_system_prompt_holds_the_real_rulebook_instrument_byte_for_byte():
    cfg = load_config()
    assert cfg["llm"]["prompt_version"] == "label_v3"
    assert cfg["llm"]["rulebook_path"] == "docs/rulebook.md"
    rulebook = (ROOT / "docs" / "rulebook.md").read_text(encoding="utf-8")
    shared = rulebook[:rulebook.index("\n" + MARKER) + 1]            # top of file .. just before the marker line
    bundle = L.load_current_bundle(L.Paths(ROOT, cfg))
    assert bundle.instrument() == shared
    sys_text = bundle.system_text()
    assert shared in sys_text
    # everything else in the system prompt is the label_v3 template (role + answer format), nothing more
    assert sys_text.replace(shared, "{instrument}", 1) == bundle.system_template
    # nothing from sections C-E, not even the marker line
    below = rulebook[rulebook.index("\n" + MARKER) + 1:]
    assert MARKER not in sys_text
    for heading in ("## C.", "## D.", "## E."):
        assert heading in below and heading not in sys_text, heading
    long_lines = [ln for ln in below.splitlines() if len(ln.strip()) > 40]
    assert long_lines and not [ln for ln in long_lines if ln in sys_text]


def test_fixture_instrument_and_template_have_no_extra_rules(tmp_path):
    cfg = P.build_project(tmp_path)
    paths = L.Paths(tmp_path, cfg)
    b = L.load_current_bundle(paths)
    t = b.system_text()
    assert "SHARED-LAST-LINE-MARKER" in t and "{like this}" in t
    for drop in ("HUMAN-ONLY-STEP2-MARKER", "HUMAN-ONLY-WORKING-RULES-MARKER", "HUMAN-ONLY-APP-MARKER"):
        assert drop not in t, drop
    # the label_v2 LLM rules are gone (they were coding rules, not output mechanics)
    for old in ("excerpts_insufficient", "cannot_determine", "none_stated", "LLM-specific rules"):
        assert old not in t, old
    # the template names every answer field of the schema
    for f in L.ANSWER_FIELDS + L.QUESTIONS:
        assert f"`{f}`" in t or f"`answers.{f}`" in t or f"`evidence.{f}`" in t, f


def test_frozen_copies_hash_the_whole_rulebook(tmp_path):
    cfg = P.build_project(tmp_path)
    paths = L.Paths(tmp_path, cfg)
    b = L.load_current_bundle(paths)
    h = b.freeze(tmp_path / "frozen")
    assert (tmp_path / "frozen" / "rulebook.md").read_text() == paths.rulebook.read_text()
    assert (tmp_path / "frozen" / "instrument.md").read_text() == b.instrument()
    assert h["rulebook_sha256"] == b.rulebook_sha256 and set(h) >= {"rulebook.md", "instrument.md", "system.md"}
    # an edit below the marker does not change what is sent, but does change the rulebook hash
    paths.rulebook.write_text(paths.rulebook.read_text() + "\nA new working rule for humans.\n")
    b2 = L.load_current_bundle(paths)
    assert b2.system_text() == b.system_text() and b2.rulebook_sha256 != b.rulebook_sha256


# --------------------------------------------------------------------------- (b) same record as the app


def _form_state(ans: dict) -> dict:
    """The coding-app widget values for the same answers as a model JSON answer."""
    st = H.empty_simple_form()
    st[H.S_EXCLUDED] = ans["excluded"]
    st[H.S_DERIVATIVE] = ans["derivative"]
    st[H.S_NOTES] = ans["notes"]
    st[H.S_FLAG] = ans["flag_for_discussion"]
    for q, v in ans["answers"].items():
        st[H.s_q_key(q)] = v
    for q, c in S.SIMPLE_A_QUESTIONS.items():
        st[H.a_ev_key(c)] = ans["evidence"][q]
    for q in S.SIMPLE_B_QUESTIONS:
        st[H.s_bev_key(q)] = ans["evidence"][q]
    return st


ANSWERS = {
    "all_yes": P.answer(["fabricated", "misrepresented", "false_quote"], ["existence", "support", "quotation"],
                        fq_quote="The quotation attributed to the case appears nowhere in it.", notes="n", flag=True),
    "fab_check_only": P.answer(["fabricated"], ["existence"]),
    "none_found_no_duty": P.answer(["cannot_determine"], ["none_stated"]),
    "misrep_b1_no": P.answer(["misrepresented"], ["none_stated"], notes="court never says what to check"),
    "derivative": P.answer(["fabricated"], ["existence", "support"], derivative=True, notes="fee appeal"),
    "excluded": P.answer(excluded=True, notes="a lawyer's declaration"),
}


@pytest.mark.parametrize("name", sorted(ANSWERS))
def test_mock_answer_converts_to_the_record_the_app_saves(name):
    ans = ANSWERS[name]
    labels, raw, problems = L.parse_response(_resp(ans), L.build_output_schema())
    assert problems == [] and raw == ans
    app_record = normalize_step1(H.simple_form_to_step1(_form_state(ans)))
    assert labels == app_record
    assert S.validate_step1(labels) == [] and labels["other"]["form"] == S.FORM_SIMPLE
    # the agreement code reads it exactly like a human record
    assert A.step1_to_row("1", labels) == A.step1_to_row("1", app_record)


def test_conversion_function_is_shared():
    """Both the app helper and the LLM go through schemas.simple_step1."""
    import inspect
    assert "simple_step1(" in inspect.getsource(H.simple_form_to_step1)
    assert "S.simple_step1(" in inspect.getsource(L.answer_to_labels)


# --------------------------------------------------------------------------- (c) evidence covers every "yes"


def test_evidence_check_covers_every_yes():
    labels = L.answer_to_labels(ANSWERS["all_yes"])
    paths = [p for p, _ in E.evidence_items(labels)]
    assert paths == ["variable_a.evidence.fabricated", "variable_a.evidence.misrepresented",
                     "variable_a.evidence.false_quote", "variable_b.evidence_parts.b_duty",
                     "variable_b.evidence_parts.b_read", "variable_b.evidence_parts.b_quote"]
    assert set(L.PATH_TO_QUESTION[p] for p in paths) == set(L.QUESTIONS)
    for name, ans in ANSWERS.items():
        yes = {q for q, v in ans["answers"].items() if v == "yes"}
        got = {L.PATH_TO_QUESTION[p] for p, _ in E.evidence_items(L.answer_to_labels(ans))}
        assert got == yes, name
    # a "yes" whose sentence went missing is still checked (and fails), never skipped
    labels["variable_b"]["evidence_parts"].pop("b_read")
    res = E.check_labels(labels, E.NormalisedText(P.TEXTS["103"]), 0.95)
    assert res["variable_b.evidence_parts.b_read"].method == "not_found"
    assert res["variable_a.evidence.fabricated"].method == "exact"


def test_unverifiable_b_sentence_is_unresolved_not_fixed(tmp_path):
    cfg = P.build_project(tmp_path)
    s10, s11 = _script("10_llm_label.py"), _script("11_check_evidence.py")
    invented = "Counsel was obligated to read every quotation in the brief twice."
    bad = P.answer(["fabricated"], ["existence", "support"])
    bad["evidence"]["b_read"] = invented
    mc = MockClient(script={"101": [bad]}, default=P.charlotin_consistent)
    assert s10.main(["--set", "pilot20", "--run-id", "MOCK_b"], cfg=cfg, root=tmp_path, client=mc,
                    echo=lambda s: None, sleep=lambda s: None) == 0
    mc2 = MockClient(script={"101": [bad]})
    assert s11.main(["--run", "MOCK_b"], cfg=cfg, root=tmp_path, client=mc2, echo=lambda s: None) == 0
    assert "evidence.b_read" in mc2.calls[0].user_text and invented in mc2.calls[0].user_text
    f = {r["decision_id"]: r for r in map(json.loads, (tmp_path / "llm_runs/MOCK_b/final.jsonl").read_text().splitlines())}
    assert f["101"]["unresolved_paths"] == ["variable_b.evidence_parts.b_read"]
    assert f["101"]["labels"]["variable_b"]["evidence_parts"]["b_read"] == invented
    assert f["101"]["evidence_check"]["variable_b.evidence_parts.b_duty"] == "exact"
    assert bool(L.llm_label_table(f.values()).set_index("decision_id").loc["101", "b_unresolved"])


# --------------------------------------------------------------------------- (d) scope and B1 = no


def test_excluded_derivative_and_b1_no():
    ex = L.answer_to_labels(ANSWERS["excluded"])
    assert ex["variable_a"]["categories"] == ["cannot_determine"] and ex["variable_b"]["checks"] == ["none_stated"]
    assert ex["other"]["excluded"] is True and ex["other"]["answers"] == {}
    assert ex["other"]["notes"] == "[not_a_decision] a lawyer's declaration"
    assert E.evidence_items(ex) == []

    de = L.answer_to_labels(ANSWERS["derivative"])
    assert de["other"]["derivative"] is True and de["other"]["notes"] == "[derivative_decision] fee appeal"
    assert de["variable_b"]["max_level"] == "support"

    no = L.answer_to_labels(ANSWERS["misrep_b1_no"])
    assert no["variable_b"]["checks"] == ["none_stated"] and no["variable_b"]["evidence_parts"] == {}
    assert "b_read" not in no["other"]["answers"] and no["other"]["answers"]["b_duty"] == "no"
    assert no["other"]["notes"] == "[duty_implied_only] court never says what to check"
    assert [p for p, _ in E.evidence_items(no)] == ["variable_a.evidence.misrepresented"]

    nothing = L.answer_to_labels(ANSWERS["none_found_no_duty"])
    assert nothing["other"]["notes"] == ""         # no error found and no duty: no tag

    schema = L.build_output_schema()
    bad = P.answer(["misrepresented"], ["none_stated"])
    bad["answers"]["b_quote"] = "yes"
    bad["evidence"]["b_quote"] = "Counsel had to confirm that each quotation matched."
    assert any("b_quote must be null" in p for p in L.answer_problems(bad, schema))


# --------------------------------------------------------------------------- (e) the gate, end to end


def test_gate_runs_end_to_end_with_mock_client(tmp_path):
    cfg = P.build_project(tmp_path)
    cfg["agreement"]["b_gate_scale"] = "three_level"
    s10, s11, s12 = (_script(n) for n in ("10_llm_label.py", "11_check_evidence.py", "12_llm_vs_gold.py"))
    # gold for validation30 (synthetic): 104 fabricated + check duty, 105 misrepresented + read duty
    answers = {"104": P.answer(["fabricated"], ["existence"]), "105": P.answer(["misrepresented"], ["existence", "support"])}
    rows = []
    for did, ans in answers.items():
        r = A.step1_to_row(did, P.record(["fabricated"], ["existence"]) if did == "104"
                           else P.record(["misrepresented"], ["existence", "support"]))
        rows.append({c: r.get(c) for c in S.GOLD_COLUMNS if c in r} | {"set": "validation30", "decision_id": did})
    gold = pd.DataFrame(rows)
    for c in ("b_checks", "b_duty_source", "sanction_type"):
        gold[c] = gold[c].map(json.dumps)
    (tmp_path / "data/processed").mkdir(parents=True)
    gold.to_parquet(tmp_path / "data/processed/gold_validation30.parquet", index=False)

    mc = MockClient(script={d: [a] for d, a in answers.items()})
    assert s10.main(["--set", "validation30", "--run-id", "MOCK_g"], cfg=cfg, root=tmp_path, client=mc,
                    echo=lambda s: None, sleep=lambda s: None) == 2          # refused: no human submissions yet
    assert mc.calls == []
    P.add_validation_submissions(tmp_path)
    assert s10.main(["--set", "validation30", "--run-id", "MOCK_g"], cfg=cfg, root=tmp_path, client=mc,
                    echo=lambda s: None, sleep=lambda s: None) == 0
    assert len(mc.calls) == 2
    assert all(P.DETAILS_MARKER not in r.user_text for r in mc.calls)        # blind to Charlotin
    assert s11.main(["--run", "MOCK_g"], cfg=cfg, root=tmp_path, echo=lambda s: None) == 0
    out: list[str] = []
    code = s12.main(["--run", "MOCK_g", "--allow-mock"], cfg=cfg, root=tmp_path, echo=out.append)
    g = json.loads((tmp_path / "results/llm_vs_gold/MOCK_g/gate.json").read_text())
    stats = {r["statistic"]: r for r in g["rows"]}
    for c in S.CORE_CATEGORIES:
        assert f"Variable A: {c}" in stats
    assert A.B3_GATE_ROW in stats and stats[A.B3_GATE_ROW]["value"] == pytest.approx(1.0)
    assert stats["LLM coverage of gold set"]["value"] == pytest.approx(1.0)
    assert g["rulebook_sha256"] == L.load_current_bundle(L.Paths(tmp_path, cfg)).rulebook_sha256
    assert g["mock"] is True and not (tmp_path / "results/llm_vs_gold" / L.GATE_LATEST).exists()
    assert code == (0 if g["overall"] == "PASS" else 1)
    assert "rulebook sha256" in "\n".join(out)
