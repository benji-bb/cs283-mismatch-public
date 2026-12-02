"""Unit tests for mismatch.llm_label: schema, validation, prompt rendering, guards, gate, estimate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "llm"))
import llm_project as P  # noqa: E402

from mismatch import llm_label as L  # noqa: E402
from mismatch.llm_client import LLMResponse, MockClient, Usage  # noqa: E402


@pytest.fixture
def proj(tmp_path):
    cfg = P.build_project(tmp_path)
    return cfg, L.Paths(tmp_path, cfg)


def _resp(text, stop="end_turn"):
    return LLMResponse("c", text, stop, Usage(), "m")


def test_schema_file_matches_vocabularies():
    assert sorted(p.name for p in L.PROMPT_ROOT.iterdir() if p.is_dir()) == ["label_v3"]  # old versions removed
    on_disk = json.loads((L.PROMPT_ROOT / "label_v3" / "output_schema.json").read_text())
    assert on_disk == L.build_output_schema(), "regenerate label_v3/output_schema.json from build_output_schema()"


def test_schema_respects_structured_output_limits():
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node["required"]) == set(node["properties"])
            assert "minLength" not in node and "maxLength" not in node and "minimum" not in node
            if "minItems" in node:
                assert node["minItems"] in (0, 1)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(L.build_output_schema())


def test_answer_problems_good_and_bad():
    schema = L.build_output_schema()
    assert L.answer_problems(P.answer(), schema) == []
    assert L.answer_problems(P.answer(["cannot_determine"], ["none_stated"]), schema) == []
    assert L.answer_problems(P.answer(excluded=True, notes="a docket sheet"), schema) == []
    bad = P.answer(["fabricated"], fab_quote="")
    assert any("evidence.a_fabricated is empty" in p for p in L.answer_problems(bad, schema))
    bad = P.answer()
    bad["answers"]["a_fabricated"] = "maybe"
    assert any(p.startswith("schema:") for p in L.answer_problems(bad, schema))
    bad = P.answer()
    bad["variable_a"] = {}                                       # old label_v2 fields are not accepted
    assert any(p.startswith("schema:") for p in L.answer_problems(bad, schema))
    bad = P.answer(checks=["none_stated"])
    bad["answers"]["b_read"] = "no"                              # B2 only after B1 = yes
    assert any("answers.b_read must be null" in p for p in L.answer_problems(bad, schema))
    bad = P.answer()
    bad["answers"]["b_quote"] = None                             # B1 yes: B3 must be answered
    assert any("answers.b_quote must be" in p for p in L.answer_problems(bad, schema))
    bad = P.answer()
    bad["answers"]["a_false_quote"] = None
    assert any("answers.a_false_quote must be" in p for p in L.answer_problems(bad, schema))
    bad = P.answer(["misrepresented"])
    bad["evidence"]["a_fabricated"] = "a stray sentence for a no answer"
    assert any("evidence.a_fabricated must be" in p for p in L.answer_problems(bad, schema))
    bad = P.answer(excluded=True)
    bad["answers"]["a_fabricated"] = "no"
    bad["derivative"] = True
    probs = L.answer_problems(bad, schema)
    assert any("answers.a_fabricated must be null" in p for p in probs) and any("derivative" in p for p in probs)


def test_parse_response_invalid_json_and_truncation():
    schema = L.build_output_schema()
    lab, ans, probs = L.parse_response(_resp("{not json"), schema)
    assert lab is None and ans is None and probs[0].startswith("invalid JSON")
    lab, ans, probs = L.parse_response(_resp(json.dumps(P.answer()), stop="max_tokens"), schema)
    assert "max_tokens" in probs[0]
    lab, ans, probs = L.parse_response(_resp(json.dumps(P.answer(checks=["citation", "quotation"]))), schema)
    assert probs == [] and lab["variable_b"]["max_level"] == "quotation" and ans["answers"]["b_quote"] == "yes"
    bad = P.answer(fab_quote="")
    lab, ans, probs = L.parse_response(_resp(json.dumps(bad)), schema)
    assert lab is None and ans == bad and probs     # the raw answer is kept for the record, never repaired


def test_render_user_is_blind_to_charlotin_and_normalised(proj):
    cfg, paths = proj
    bundle = L.load_current_bundle(paths)
    frame = L.load_frame(paths)
    di = L.render_user(bundle, paths, "102", frame, "passages")
    assert di.input_mode == "passages"
    assert P.DETAILS_MARKER not in di.user_text and "Fabricated: Case Law" not in di.user_text
    assert "compliance" in di.user_text and "“" not in di.user_text  # normalised excerpts
    assert "Synthetic v. Case 102" in di.user_text and "2025-03-01" in di.user_text
    di = L.render_user(bundle, paths, "108", frame, "passages")  # no keyword hit
    assert di.input_mode == "opening_excerpt" and "The motion is denied." in di.user_text
    assert L.render_user(bundle, paths, "999", frame, "passages") is None
    sys_text = bundle.system_text()
    assert "{like this}" in sys_text and "{instrument}" not in sys_text


def test_validation_guard(proj):
    cfg, paths = proj
    with pytest.raises(L.GuardError, match="validation30"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root, coders=("aj",))
    with pytest.raises(L.GuardError, match="benji_validation30"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root)
    L.validation_guard("validation30", paths)
    L.validation_guard("pilot20", paths)          # D-042: pilot20 is calibration only, not guarded


def test_validation50_is_never_labelled_as_a_set(proj):
    """D-042: validation50 is not coded and contains validation30, so it is not a labellable set."""
    assert not L.labelable_set("validation50")
    assert L.labelable_set("pilot20") and L.labelable_set("validation30") and L.labelable_set("full")


def test_validation_guard_checks_hash_and_id_coverage(proj):
    cfg, paths = proj
    P.add_validation_submissions(paths.root, hash_ok=False)
    with pytest.raises(L.GuardError, match="does not match its hash"):
        L.validation_guard("validation30", paths)
    P.add_validation_submissions(paths.root, drop=("105",))
    with pytest.raises(L.GuardError, match="no Step-1 record .*105"):
        L.validation_guard("validation30", paths)
    (paths.submissions_dir / "aj_validation30.jsonl").write_text('{"placeholder": true}\n')  # no hash file
    (paths.submissions_dir / "aj_validation30.jsonl.sha256").unlink()
    with pytest.raises(L.GuardError, match="hash file missing"):
        L.validation_guard("validation30", paths)


def test_validation_guard_refuses_when_coders_empty(proj):
    cfg, paths = proj
    P.add_validation_submissions(paths.root)
    cfg2 = {**cfg, "project": {**cfg.get("project", {}), "coders": []}}
    with pytest.raises(L.GuardError, match="project.coders is empty"):
        L.validation_guard("validation30", L.Paths(paths.root, cfg2))


def test_topup_sets_are_hand_coded_and_guarded(proj):
    cfg, paths = proj
    import pandas as pd
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        paths.samples_dir / "validation_topup1.csv", index=False)
    pd.DataFrame({"decision_id": ["106"]}).to_csv(paths.samples_dir / "validation_topup1_strata.csv", index=False)
    assert L.topup_sets(paths) == ["validation_topup1"]
    assert "106" in L.hand_coded_ids(paths)
    assert L.set_ids(paths, "full") == ["107"]                 # top-up decisions never go to the full run
    assert L.gate_member_sets(paths) == ["validation30", "validation_topup1"]
    assert L.labelable_set("validation_topup1") and not L.labelable_set("flagged_review")
    with pytest.raises(L.GuardError, match="validation_topup1"):
        L.validation_guard("validation_topup1", paths)
    P.add_validation_submissions(paths.root, "validation_topup1")
    L.validation_guard("validation_topup1", paths)


def test_rulebook_marker_is_required(proj):
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    assert b.version == "label_v3"
    text = paths.rulebook.read_text()
    paths.rulebook.write_text(text.replace("<!-- END OF SHARED INSTRUMENT", "<!-- end"))
    with pytest.raises(L.GuardError, match="exactly one line"):
        L.load_current_bundle(paths)
    paths.rulebook.write_text(text + "\n<!-- END OF SHARED INSTRUMENT again -->\n")  # duplicated marker
    with pytest.raises(L.GuardError, match="found 2"):
        L.load_current_bundle(paths)
    paths.rulebook.unlink()
    with pytest.raises(L.GuardError, match="Rulebook not found"):
        L.load_current_bundle(paths)


def test_user_message_framing_comes_from_hashed_templates(proj):
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    di = L.render_user(b, paths, "101", L.load_frame(paths), "passages")
    assert "verification duties and about the errors the court found" in di.user_text
    assert "[Passage 1 | characters" in di.user_text
    h0 = b.prompt_sha256
    b.templates["note_passages.md"] = "changed framing {window_chars}"
    assert b.prompt_sha256 != h0
    assert "changed framing 400" in L.render_user(b, paths, "101", L.load_frame(paths), "passages").user_text


def test_request_config_fingerprint(proj):
    cfg, paths = proj
    a = L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5", "passages"))
    assert a == L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5", "passages"))
    assert a != L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5", "fulltext"))
    assert a != L.request_config_sha256(L.request_config(cfg, "claude-haiku-5-5", "passages"))
    cfg2 = {**cfg, "llm": {**cfg["llm"], "evidence_min_tokens": 6}}
    assert a != L.request_config_sha256(L.request_config(cfg2, "claude-sonnet-5-5", "passages"))
    rc = L.request_config(cfg, "claude-sonnet-5-5")
    assert {"effort", "thinking", "max_output_tokens", "opening_excerpt_chars", "evidence", "normaliser",
            "passages_keywords_config_hash", "input_mode", "model"} <= set(rc)


def test_model_allow_list(proj):
    cfg, paths = proj
    assert L.check_model_allowed(cfg, "claude-sonnet-5-5", None) is False
    with pytest.raises(L.GuardError, match="allow-model"):
        L.check_model_allowed(cfg, "claude-opus-5-5", None)
    with pytest.raises(L.GuardError):
        L.check_model_allowed(cfg, "claude-opus-5-5", "claude-fable-5")
    assert L.check_model_allowed(cfg, "claude-opus-5-5", "claude-opus-5-5") is True


def _gate(paths, bundle, cfg=None, **over):
    rsha = L.request_config_sha256(L.request_config(cfg or paths.cfg, "claude-sonnet-5-5"))
    g = {"run_id": "r", "overall": "PASS", "mock": False, "model": "claude-sonnet-5-5",
         "prompt_sha256": bundle.prompt_sha256, "rulebook_sha256": bundle.rulebook_sha256,
         "gate_members": ["validation30"], "set": "validation30", "n_gold": 2,
         "request_config_sha256": rsha, **over}
    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    (paths.gate_dir / L.GATE_LATEST).write_text(json.dumps(g))
    return rsha


def test_full_run_gate(proj):
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    rsha = L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5"))
    with pytest.raises(L.GuardError, match="no gate file"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    _gate(paths, b, overall="FAIL")
    with pytest.raises(L.GuardError, match="FAIL"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    _gate(paths, b, mock=True)
    with pytest.raises(L.GuardError, match="mock"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    _gate(paths, b, rulebook_sha256="other")
    with pytest.raises(L.GuardError, match="rulebook changed"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    with pytest.raises(L.GuardError, match="model"):
        _gate(paths, b)
        L.full_run_gate(paths, "claude-haiku-5-5", b, None, rsha)
    assert L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)["result"] == "PASS"
    _gate(paths, b, overall="FAIL")
    st = L.full_run_gate(paths, "claude-sonnet-5-5", b, "instructor asked for a full run anyway", rsha)
    assert st["result"] == "OVERRIDDEN"
    logged = [json.loads(l) for l in paths.gate_overrides.read_text().splitlines()]
    assert logged[-1]["override_reason"].startswith("instructor")


def test_full_run_gate_requires_gate_set_and_full_n(proj):
    """B2: a PASS gate from another set (pilot20) or on fewer decisions never unlocks the full run."""
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    rsha = L.request_config_sha256(L.request_config(cfg, "claude-sonnet-5-5"))
    _gate(paths, b, gate_members=["pilot20"], set="pilot20", n_gold=3)
    with pytest.raises(L.GuardError, match="configured gate set"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    _gate(paths, b, n_gold=1)
    with pytest.raises(L.GuardError, match="n_gold 1 != 2"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)
    import pandas as pd
    _gate(paths, b)  # PASS on validation30 only ...
    pd.DataFrame({"decision_id": ["106"], "set": "validation_topup1", "order": [1]}).to_csv(
        paths.samples_dir / "validation_topup1.csv", index=False)   # ... but a top-up now exists
    with pytest.raises(L.GuardError, match="configured gate set"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha)


def test_full_run_gate_refuses_changed_request_settings(proj):
    """M5: the gate passed with input_mode passages; a full run on full text is refused."""
    cfg, paths = proj
    b = L.load_current_bundle(paths)
    _gate(paths, b)
    cfg_ft = {**cfg, "llm": {**cfg["llm"], "input_mode": "fulltext"}}
    rsha_ft = L.request_config_sha256(L.request_config(cfg_ft, "claude-sonnet-5-5"))
    with pytest.raises(L.GuardError, match="request settings"):
        L.full_run_gate(paths, "claude-sonnet-5-5", b, None, rsha_ft)


def test_set_ids_full_excludes_hand_coded_and_non_judicial(proj):
    cfg, paths = proj
    assert L.set_ids(paths, "full") == P.FULL_IDS
    assert L.set_ids(paths, "pilot20") == P.SAMPLES["pilot20"]


def test_custom_id_is_batch_safe():
    cid = L.custom_id("12/34 x" * 20, "evidence_requeue", 2)
    assert len(cid) <= 64 and all(c.isalnum() or c in "_-" for c in cid)


def test_estimate_costs_offline(proj):
    cfg, paths = proj
    est = L.estimate_costs(cfg, paths)
    rows = {r["set"]: r for r in est["rows"]}
    assert list(rows) == ["validation30", "full"]               # D-042: pilot20 is not part of the gate
    assert rows["validation30"]["n_decisions"] == 2 and rows["validation30"]["total_usd"] > 0
    assert rows["full"]["batch"] is True
    text = L.format_estimate(est)
    assert "ESTIMATE" in text and "validation30" in text


def test_flagged_review_helpers():
    assert L.year_bucket(2023) == "2023-24" and L.year_bucket(2025) == "2025" and L.year_bucket(None) == "unknown"
    assert L.error_profile({"charlotin_false_quote": True}) == "misrep_or_false_quote"
    assert L.error_profile({"charlotin_fabricated": True}) == "fabricated_only"


def test_request_config_includes_retries_and_provider(proj):
    cfg, paths = proj
    rc = L.request_config(cfg, "claude-sonnet-5-5")
    assert rc["max_json_retries"] == 1 and rc["provider"] == "anthropic" and "base_url" in rc
    base = L.request_config_sha256(rc)
    for k, v in (("max_json_retries", 2), ("base_url", "https://gateway.example")):
        cfg2 = {**cfg, "llm": {**cfg["llm"], k: v}}
        assert L.request_config_sha256(L.request_config(cfg2, "claude-sonnet-5-5")) != base


def test_stale_passages_refused(proj):
    cfg, paths = proj
    b, frame = L.load_current_bundle(paths), L.load_frame(paths)
    assert L.render_user(b, paths, "101", frame, "passages") is not None
    # text changed after the passages were cut
    tp = paths.text_dir / "101.txt"
    tp.write_text(tp.read_text() + " Added later.")
    assert L.render_user(b, paths, "101", frame, "passages") is None
    assert L.unavailable_reason(paths, "101", "passages") == "stale_passages"
    # keyword config changed
    cfg2 = {**cfg, "passages": {**cfg["passages"], "window_chars": 999}}
    p2 = L.Paths(paths.root, cfg2)
    assert L.render_user(b, p2, "102", frame, "passages") is None
    assert L.unavailable_reason(p2, "102", "passages") == "stale_passages"
    assert L.unavailable_reason(paths, "999", "passages") == "no_passage_file"


def test_jsonl_reader_skips_truncated_last_line_only(tmp_path):
    from mismatch.llm_client import CallLogger, LLMError
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2, "b"')
    warned = []
    from mismatch.llm_client import read_jsonl_tolerant
    assert read_jsonl_tolerant(p, warn=warned.append) == [{"a": 1}] and warned
    assert L._read_jsonl(p) == [{"a": 1}]
    c = tmp_path / "calls.jsonl"
    c.write_text('{"request_sha256": "h", "error": null, "response_text": "{}", "usage": {}}\n{"request_sha2')
    assert "h" in CallLogger(c)._index
    p.write_text('{"a": 1\n{"a": 2}\n')
    with pytest.raises(LLMError, match="line 1"):
        read_jsonl_tolerant(p)


def test_notes_tags_single_combined_absent():
    assert L.notes_tags("[derivative_decision] appeal of fee award") == {"[derivative_decision]"}
    both = {"[not_a_decision]", "[derivative_decision]", "[duty_implied_only]"}
    assert L.notes_tags("[not_a_decision] [derivative_decision] [duty_implied_only] x") == both
    assert L.notes_tags("x [duty_implied_only][Derivative_Decision] [not_a_decision]") == both
    assert L.notes_tags("") == set() and L.notes_tags(None) == set()
    assert L.notes_tags("derivative decision, no brackets") == set()
    assert set(L.NOTES_TAG_COLUMNS) == {"not_a_decision", "derivative_decision", "duty_implied_only"}
