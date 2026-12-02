"""Builds a small, fully synthetic project tree for LLM-stage tests.

Every decision text, passage file, frame row and label here is invented for testing;
none of it is real data or a real label.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from mismatch import llm_label as L
from mismatch import passages as PS
from mismatch import schemas as S
from mismatch.config import load_config
from mismatch.llm_client import LLMRequest, LLMResponse, MockClient, Usage

HERE = Path(__file__).resolve().parent

# Synthetic decision texts. Sentence S_FAB etc. are quoted by the "good" labels.
S_FAB = "The Court finds that the case cited as Smith v. Jones does not exist in any reporter."
S_MIS = "Counsel cited Brown v. Board for a holding that the opinion does not contain."
S_DUTY = ("Rule 11 required counsel to verify that every cited authority exists and to read "
          "each case to confirm that it supports the proposition for which it is cited.")
S_SANC = "Counsel is ordered to pay a monetary sanction of $1,500 to the Clerk of Court."

TEXTS = {
    "101": f"MEMORANDUM ORDER. {S_FAB} {S_DUTY} {S_SANC} It is so ordered.",
    "102": f"OPINION. {S_MIS} The brief is “deeply troubling.” {S_DUTY} "
           f"The court will review compli-\nance with this order. {S_SANC}",
    "103": f"ORDER. {S_FAB} {S_MIS} {S_DUTY} {S_SANC}",
    "104": f"ORDER ON SANCTIONS. {S_FAB} {S_DUTY} {S_SANC}",
    "105": f"ORDER. {S_MIS} {S_DUTY} {S_SANC}",
    "106": f"ORDER. {S_FAB} {S_DUTY} {S_SANC}",
    "107": f"ORDER. {S_MIS} {S_DUTY} {S_SANC}",
    "108": "ORDER. The motion is denied. Nothing else is said here about anything.",
}
#: Charlotin flags per decision (fabricated, misrepresented, false_quote)
CHARLOTIN = {
    "101": (True, False, False), "102": (False, True, False), "103": (True, True, False),
    "104": (True, False, False), "105": (False, True, False), "106": (True, False, False),
    "107": (True, False, False),  # LLM will say misrepresented -> flagged
    "108": (True, False, False),
}
SAMPLES = {"practice": ["108"], "pilot20": ["101", "102", "103"], "validation30": ["104", "105"]}
FULL_IDS = ["106", "107"]  # frame minus hand-coded sets (108 is practice)
DETAILS_MARKER = "CHARLOTIN-DETAILS-SECRET"


def make_cfg(root: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["llm"]["rulebook_path"] = "docs/rulebook.md"
    # The project config reads full text (D-045). These fixtures exercise the passage and
    # opening-excerpt paths and the "mode changed" guards, so they start from passages.
    cfg["llm"]["input_mode"] = "passages"
    cfg["llm"]["flag_llm_differs"] = True   # D-050 turned it off for the project; these tests cover the flag
    cfg["agreement"] = {**cfg.get("agreement", {}), "bootstrap_reps": 50}
    # D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
    cfg["llm"]["gate_set"] = "validation30"
    cfg["analysis"] = {**cfg.get("analysis", {}), "gold_sets": ["validation30", "validation_topup*"]}
    cfg["_path"] = str(root / "config.yaml")
    return cfg


def _passages(did: str, text: str) -> dict[str, Any]:
    ps = []
    for kw in ("verify", "review"):
        for m in re.finditer(kw, text):
            ps.append((max(0, m.start() - 400), min(len(text), m.end() + 400), kw))
    merged: list[list[Any]] = []
    for s, e, kw in sorted(ps):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2].append(kw)
        else:
            merged.append([s, e, [kw]])
    return {"schema_version": "1.0", "decision_id": did,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "window_chars": 400,
            "keywords_config_hash": PS.keywords_config_hash(load_config()["passages"]),
            "passages": [{"start": s, "end": e, "text": text[s:e], "keywords": kws} for s, e, kws in merged]}


def build_project(root: Path) -> dict[str, Any]:
    (root / "docs").mkdir(parents=True)
    shutil.copy(HERE / "rulebook.md", root / "docs" / "rulebook.md")
    tdir = root / "data" / "interim" / "text"
    pdir = root / "data" / "interim" / "passages"
    tdir.mkdir(parents=True)
    pdir.mkdir(parents=True)
    rows = []
    for did, text in TEXTS.items():
        (tdir / f"{did}.txt").write_text(text, encoding="utf-8")
        (pdir / f"{did}.json").write_text(json.dumps(_passages(did, text)), encoding="utf-8")
        f, m, q = CHARLOTIN[did]
        rows.append({"decision_id": did, "case_name": f"Synthetic v. Case {did}", "court_raw": "D. Test.",
                     "date": pd.Timestamp("2025-03-01"), "year": 2025, "court_system": "federal",
                     "court_level": "trial", "charlotin_fabricated": f, "charlotin_misrepresented": m,
                     "charlotin_false_quote": q, "charlotin_other": False,
                     "items_json": json.dumps([{"raw": "Fabricated: Case Law"}]), "details": DETAILS_MARKER})
    rows.append({**rows[0], "decision_id": "900", "court_system": "non_judicial"})  # excluded from full
    (root / "data" / "interim").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "interim" / "frame.parquet", index=False)
    sdir = root / "data" / "samples"
    sdir.mkdir(parents=True)
    for s, ids in SAMPLES.items():
        pd.DataFrame({"decision_id": ids, "set": s, "order": range(1, len(ids) + 1)}).to_csv(sdir / f"{s}.csv",
                                                                                           index=False)
        pd.DataFrame({"decision_id": ids, "set": s, "stratum": "x", "year_bucket": "2025", "court_system": "federal",
                      "error_profile": "x", "sampling_weight": 1.0}).to_csv(sdir / f"{s}_strata.csv", index=False)
    (root / "coding" / "submissions").mkdir(parents=True)
    (root / "results").mkdir()
    return make_cfg(root)


def add_validation_submissions(root: Path, set_name: str = "validation30",
                               coders: tuple[str, ...] = ("aj", "benji"), drop: tuple[str, ...] = (),
                               hash_ok: bool = True) -> None:
    """Write minimal SYNTHETIC submissions (one blind record per sample decision) with a
    matching .sha256 file, as the coding app's export does. ``drop`` leaves decisions out;
    ``hash_ok=False`` writes a wrong hash. Only for exercising the validation guard."""
    ids = pd.read_csv(root / "data" / "samples" / f"{set_name}.csv", dtype={"decision_id": str})["decision_id"]
    for c in coders:
        recs = [{"coder_id": c, "set": set_name, "decision_id": d, "step": "blind", "complete": True,
                 "placeholder": "synthetic test record"} for d in ids if d not in drop]
        data = "".join(json.dumps(r) + "\n" for r in recs).encode()
        path = root / "coding" / "submissions" / f"{c}_{set_name}.jsonl"
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest() if hash_ok else "0" * 64
        Path(str(path) + ".sha256").write_text(f"{digest}  {path.name}\n")


def answer(cats: list[str] | None = None, checks: list[str] | None = None, *, fab_quote: str = S_FAB,
           mis_quote: str = S_MIS, fq_quote: str = "", duty_quote: str = S_DUTY, excluded: bool = False,
           derivative: bool = False, notes: str = "", flag: bool = False) -> dict[str, Any]:
    """A schema-valid SYNTHETIC model answer (label_v3 JSON) quoting the synthetic texts.

    ``cats`` are the Variable A categories answered "yes" (``cannot_determine`` = all "no");
    ``checks`` the Variable B levels in the old vocabulary, mapped to the questions:
    ``none_stated`` -> B1 "no"; any check -> B1 "yes"; ``support`` -> B2 "yes";
    ``quotation`` -> B3 "yes". Every B "yes" quotes ``duty_quote``.
    """
    cats = cats or ["fabricated"]
    checks = checks or ["existence", "support"]
    quotes = {"fabricated": fab_quote, "misrepresented": mis_quote, "false_quote": fq_quote}
    if excluded:
        return {"excluded": True, "derivative": False, "answers": {q: None for q in L.QUESTIONS},
                "evidence": {q: "" for q in L.QUESTIONS}, "notes": notes, "flag_for_discussion": flag}
    ans: dict[str, Any] = {q: ("yes" if c in cats else "no") for q, c in S.SIMPLE_A_QUESTIONS.items()}
    duty = checks != ["none_stated"]
    ans["b_duty"] = "yes" if duty else "no"
    ans["b_read"] = ("yes" if "support" in checks else "no") if duty else None
    ans["b_quote"] = ("yes" if "quotation" in checks else "no") if duty else None
    ev = {q: (quotes[c] if ans[q] == "yes" else "") for q, c in S.SIMPLE_A_QUESTIONS.items()}
    ev.update({q: (duty_quote if ans[q] == "yes" else "") for q in S.SIMPLE_B_QUESTIONS})
    return {"excluded": False, "derivative": derivative, "answers": ans, "evidence": ev, "notes": notes,
            "flag_for_discussion": flag}


def record(*a: Any, **k: Any) -> dict[str, Any]:
    """The Step-1 record the app would save for :func:`answer` (what the LLM stage stores as labels)."""
    return L.answer_to_labels(answer(*a, **k))


def charlotin_consistent(req: LLMRequest) -> dict[str, Any]:
    """Default mock reply: labels matching the synthetic Charlotin flags."""
    did = req.metadata["decision_id"]
    f, m, _ = CHARLOTIN[did]
    cats = [c for c, v in (("fabricated", f), ("misrepresented", m)) if v] or ["cannot_determine"]
    return answer(cats)


class PaidFakeClient(MockClient):
    """Behaves like a paid client (is_mock False) without any network: exercises the
    approval, budget and ledger paths. Usage per call is fixed and large."""

    is_mock = False
    provider = "fake_paid"

    def __init__(self, *a: Any, usage: Usage | None = None, **k: Any) -> None:
        super().__init__(*a, **k)
        self.fixed_usage = usage or Usage(input_tokens=5000, output_tokens=1500)

    def complete(self, req: LLMRequest) -> LLMResponse:
        r = super().complete(req)
        r.usage = Usage(**self.fixed_usage.as_dict())
        return r
