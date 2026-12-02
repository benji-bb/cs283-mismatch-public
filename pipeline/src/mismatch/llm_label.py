"""Rulebook-driven LLM labelling (spec 7.2-7.5): prompts, guards, runs, evidence re-queue,
cost estimation, LLM-vs-gold gate file and the flagged-review set.

The scripts ``10_llm_label.py`` ... ``13_flag_for_review.py`` are thin wrappers around
the functions here. Every function takes a :class:`Paths` object so tests can run the
whole pipeline inside a temporary directory.

One instrument (D-044): the system prompt holds the shared part of ``docs/rulebook.md``
word for word (everything above its ``END OF SHARED INSTRUMENT`` marker), the same text
the human coders use. The model answers the same seven questions as the app's simple
form, as JSON, and :func:`schemas.simple_step1` (the function the app uses) turns the
answers into the record; ``coding_store.normalize_step1`` then cleans it exactly as the
app's save does. So an LLM record and a human record for the same answers are identical.

Blinding: the LLM codes Variable A blind, like the human Step 1. The prompt never contains
Charlotin's hallucination items, the Charlotin "Details" summary, or any human label.
The LLM label table and the flagged-review manifest are written under
``llm_runs/<run_id>/`` (D-030f), never under ``results/`` or ``data/processed/``, so a
coder working on the flagged-review set does not come across LLM output.

Decisions implemented here: D-024 (pipeline defaults), D-025 (SDK network exception),
D-030a (gate set plus its top-ups; D-042: gate and gold on validation30 (+ top-ups);
pilot20 is calibration only), D-030b (model allow-list), D-030c
(unresolved flags in the label table), D-030d (ellipsis / too-short quotes fail),
D-030f (blinding), D-044 (rulebook instrument, prompt label_v3).
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import jsonschema
import pandas as pd

from . import agreement as A
from . import passages as PS
from . import schemas as S
from .coding_store import normalize_step1
from .config import PROJECT_ROOT, git_commit, sha256_file
from .evidence_check import (DEFAULT_MIN_TOKENS, FAILED_METHODS, NORMALISE_SOURCE, MatchResult, NormalisedText,
                             check_labels, failed_paths, normalise, normaliser_identity, summarise)
from .llm_client import (BudgetExceeded, BudgetGuard, Caller, CallLogger, CostNotApproved, LLMClient, LLMError, LLMRequest,
                         LLMResponse, SpendLedger, Usage, canonical_json, compute_cost, estimate_tokens,
                         pending_batch_usd, prior_spend, read_jsonl_tolerant, sha256_text, thinking_for_model)

PROMPT_ROOT = Path(__file__).resolve().parent / "prompts"
FULL_SET = "full"
GATE_LATEST = "gate_latest.json"
#: Default ``llm.gate_set`` (D-042): the name ``validation30`` means validation30 plus every
#: validation_topup<k> that has a sample file (:func:`gate_member_sets`).
DEFAULT_GATE_SET = A.GATE_BASE_SET
#: Drawn but never coded (D-042); it contains validation30, so the LLM never labels it as a set.
#: Its 20 decisions outside validation30 are labelled in the full run.
UNCODED_SETS: tuple[str, ...] = ("validation50",)
DEFAULT_ALLOWED_MODELS: tuple[str, ...] = ("claude-sonnet-5-5", "claude-haiku-5-5")
_TOPUP_RE = re.compile(r"validation_topup[1-9][0-9]*")
#: Generic flagged-review reasons (D-030f): they never reveal the LLM's label values.
REASON_LLM_DIFFERS = "llm_differs"
REASON_UNRESOLVED = "unresolved_evidence"
REASON_INVALID = "invalid_output"


class GuardError(LLMError):
    """A safety guard refused the requested run (validation-set guard, full-run gate, ...)."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass
class Paths:
    """All filesystem locations the LLM stage uses, resolved against ``root``."""

    root: Path
    cfg: Mapping[str, Any]

    def _p(self, rel: str | Path) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    @property
    def llm(self) -> Mapping[str, Any]:
        return self.cfg.get("llm", {})

    @property
    def runs_dir(self) -> Path:
        return self._p(self.llm.get("runs_dir", "llm_runs"))

    @property
    def ledger(self) -> Path:
        return self._p(self.llm.get("spend_ledger", "results/llm_spend.csv"))

    @property
    def gate_dir(self) -> Path:
        return self._p(self.llm.get("gate_dir", "results/llm_vs_gold"))

    @property
    def gate_overrides(self) -> Path:
        return self._p(self.llm.get("gate_override_log", "results/llm_gate_overrides.jsonl"))

    @property
    def rulebook(self) -> Path:
        return self._p(self.llm.get("rulebook_path", "docs/rulebook.md"))

    @property
    def samples_dir(self) -> Path:
        return self._p("data/samples")

    @property
    def passages_dir(self) -> Path:
        return self._p("data/interim/passages")

    @property
    def text_dir(self) -> Path:
        return self._p("data/interim/text")

    @property
    def frame(self) -> Path:
        return self._p(self.cfg.get("frame", {}).get("path", "data/interim/frame.parquet"))

    @property
    def submissions_dir(self) -> Path:
        return self._p("coding/submissions")

    @property
    def coding_local_dir(self) -> Path:
        return self._p("coding/local")

    @property
    def processed_dir(self) -> Path:
        return self._p("data/processed")

    @property
    def flagged_review(self) -> Path:
        return self._p(self.llm.get("flagged_review_path", "data/samples/flagged_review.csv"))

    @property
    def flagged_review_strata(self) -> Path:
        return self.flagged_review.with_name(self.flagged_review.stem + "_strata.csv")

    @property
    def cost_dir(self) -> Path:
        return self._p("results/cost")

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id


def default_paths(cfg: Mapping[str, Any]) -> Paths:
    return Paths(PROJECT_ROOT, cfg)


# ---------------------------------------------------------------------------
# Prompt bundle and output schema
# ---------------------------------------------------------------------------


def _nullable_enum(values: Sequence[str]) -> dict[str, Any]:
    return {"anyOf": [{"type": "string", "enum": list(values)}, {"type": "null"}]}


#: Question ids of the simple form, in rulebook order (A1-A3, B1-B3).
QUESTIONS: tuple[str, ...] = tuple(S.SIMPLE_A_QUESTIONS) + S.SIMPLE_B_QUESTIONS
#: Fields of the model's JSON answer (label_v3), mirroring the app's simple form.
ANSWER_FIELDS: tuple[str, ...] = ("excluded", "derivative", "answers", "evidence", "notes", "flag_for_discussion")


def build_output_schema() -> dict[str, Any]:
    """JSON schema of the model's answer: the app's simple form as JSON (D-044).

    Structured-output constraints (Anthropic docs): every object has ``required`` and
    ``additionalProperties: false``; no string-length limits. So every answer key is
    present and nullable, and every evidence key is present ("" when not used). The rules
    the schema cannot express (B2/B3 only after B1 = yes, a sentence for every "yes",
    nothing else when excluded) are checked by :func:`answer_problems`.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(ANSWER_FIELDS),
        "properties": {
            "excluded": {"type": "boolean"},
            "derivative": {"type": "boolean"},
            "answers": {"type": "object", "additionalProperties": False, "required": list(QUESTIONS),
                        "properties": {q: _nullable_enum(S.SIMPLE_ANSWERS) for q in QUESTIONS}},
            "evidence": {"type": "object", "additionalProperties": False, "required": list(QUESTIONS),
                         "properties": {q: {"type": "string"} for q in QUESTIONS}},
            "notes": {"type": "string"},
            "flag_for_discussion": {"type": "boolean"},
        },
    }


DEFAULT_INSTRUMENT_MARKER = "<!-- END OF SHARED INSTRUMENT"


def shared_instrument(rulebook: str, marker: str = DEFAULT_INSTRUMENT_MARKER) -> str:
    """The rulebook's shared instrument: from the top of the file to just before the line
    that starts with ``marker`` (marker line excluded), byte for byte (D-044).

    Raises :class:`GuardError` unless exactly one line starts with the marker, so a
    removed or duplicated marker never silently changes what the LLM is told.
    """
    hits = [m.start() for m in re.finditer(r"^" + re.escape(marker), rulebook, re.M)]
    if len(hits) != 1:
        raise GuardError(
            f"The rulebook must contain exactly one line starting with {marker!r} (found {len(hits)}). "
            f"Everything above that line is sent to the LLM word for word; restore the marker.")
    return rulebook[:hits[0]]


@dataclass
class PromptBundle:
    """The frozen prompt templates, output schema, manifest and rulebook for one run.

    ``templates`` holds every ``*.md`` file of the prompt directory (system, user, retry and
    re-queue notes, the input-mode notes and the passage header), so all text sent to the
    model is covered by :attr:`prompt_sha256`. The rulebook is covered by
    :attr:`rulebook_sha256`.
    """

    version: str
    templates: dict[str, str]
    schema: dict[str, Any]
    rulebook: str
    manifest: dict[str, Any] = field(default_factory=dict)

    REQUIRED = ("system.md", "user.md", "json_retry.md", "evidence_requeue.md")
    NOT_TEMPLATES = ("rulebook.md", "instrument.md")

    # convenience accessors (kept for readability at call sites)
    @property
    def system_template(self) -> str:
        return self.templates["system.md"]

    @property
    def user_template(self) -> str:
        return self.templates["user.md"]

    @property
    def json_retry_template(self) -> str:
        return self.templates["json_retry.md"]

    @property
    def evidence_requeue_template(self) -> str:
        return self.templates["evidence_requeue.md"]

    def fragment(self, name: str, default: str) -> str:
        """An optional template fragment (``<name>.md``)."""
        return self.templates.get(f"{name}.md", default)

    @property
    def prompt_sha256(self) -> str:
        """Hash of every prompt template, the output schema and the manifest (not the rulebook)."""
        return sha256_text(canonical_json({"templates": self.templates, "schema": self.schema,
                                           "manifest": self.manifest}))

    @property
    def rulebook_sha256(self) -> str:
        """Hash of the full rulebook file (any edit, in any section, invalidates the gate)."""
        return sha256_text(self.rulebook)

    def instrument(self) -> str:
        """The shared instrument sent to the model (:func:`shared_instrument`)."""
        return shared_instrument(self.rulebook, self.manifest.get("instrument_end_marker", DEFAULT_INSTRUMENT_MARKER))

    def system_text(self) -> str:
        return self.system_template.replace("{instrument}", self.instrument())

    @classmethod
    def load(cls, prompt_dir: Path, rulebook_text: str, version: str) -> "PromptBundle":
        prompt_dir = Path(prompt_dir)
        if not prompt_dir.is_dir():
            raise GuardError(f"Prompt directory {prompt_dir} not found (llm.prompt_version = {version!r}).")
        t = {f.name: f.read_text(encoding="utf-8") for f in sorted(prompt_dir.glob("*.md"))
             if f.name not in cls.NOT_TEMPLATES}
        missing = [f for f in cls.REQUIRED if f not in t]
        if missing:
            raise GuardError(f"Prompt directory {prompt_dir} lacks {missing}.")
        if "{instrument}" not in t["system.md"]:
            raise GuardError(f"{prompt_dir / 'system.md'} has no {{instrument}} placeholder for the rulebook.")
        schema = json.loads((prompt_dir / "output_schema.json").read_text(encoding="utf-8"))
        mf = prompt_dir / "manifest.json"
        manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        return cls(version, t, schema, rulebook_text, manifest)

    def freeze(self, dest: Path) -> dict[str, str]:
        """Write copies of every template, the schema, the manifest, the full rulebook and the
        shared instrument actually sent, plus hashes."""
        dest.mkdir(parents=True, exist_ok=True)
        files = dict(self.templates)
        files["output_schema.json"] = json.dumps(self.schema, indent=2, sort_keys=True) + "\n"
        if self.manifest:
            files["manifest.json"] = json.dumps(self.manifest, indent=2, sort_keys=True) + "\n"
        files["rulebook.md"] = self.rulebook
        files["instrument.md"] = self.instrument()
        for name, content in files.items():
            (dest / name).write_text(content, encoding="utf-8")
        hashes = {name: sha256_file(dest / name) for name in files}
        hashes.update(prompt_sha256=self.prompt_sha256, rulebook_sha256=self.rulebook_sha256,
                      prompt_version=self.version)
        (dest / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
        return hashes


DEFAULT_PROMPT_VERSION = "label_v3"


def load_current_bundle(paths: Paths) -> PromptBundle:
    """Prompt templates from the package and the rulebook from ``llm.rulebook_path``."""
    version = paths.llm.get("prompt_version", DEFAULT_PROMPT_VERSION)
    if not paths.rulebook.exists():
        raise GuardError(f"Rulebook not found at {paths.rulebook}. Its shared instrument is the LLM's coding "
                         f"instructions (D-044); restore docs/rulebook.md first.")
    b = PromptBundle.load(PROMPT_ROOT / version, paths.rulebook.read_text(encoding="utf-8"), version)
    b.instrument()  # fail early if the END OF SHARED INSTRUMENT marker is missing
    return b


# ---------------------------------------------------------------------------
# Request fingerprint (M5)
# ---------------------------------------------------------------------------


def request_config(cfg: Mapping[str, Any], model: str, input_mode: str | None = None) -> dict[str, Any]:
    """Every setting outside the prompt bundle that changes what is sent or how it is judged.

    Its hash (``request_config_sha256``) is stored in run.json and the gate file; a full
    run is refused unless it matches the gate run's (spec 7.5; review item M5).
    """
    llm = cfg.get("llm", {})
    return {
        "model": model,
        "provider": llm.get("provider", "anthropic"),
        "base_url": llm.get("base_url") or None,
        "max_json_retries": int(llm.get("max_json_retries", 1)),
        "input_mode": input_mode or llm.get("input_mode", "passages"),
        "effort": llm.get("effort") or None,
        "thinking": thinking_for_model(llm, model),
        "temperature": llm.get("temperature"),
        "max_output_tokens": int(llm.get("max_output_tokens", 1500)),
        "opening_excerpt_chars": int(llm.get("opening_excerpt_chars_if_no_passages", 6000)),
        "evidence": evidence_settings(llm),
        "normaliser": {"name": NORMALISE_SOURCE, "source_sha256": normaliser_identity()},
        "passages_keywords_config_hash": PS.keywords_config_hash(cfg.get("passages", {}) or {}),
    }


def evidence_settings(llm: Mapping[str, Any]) -> dict[str, Any]:
    return {"fuzzy_threshold": float(llm.get("evidence_fuzzy_threshold", 0.95)),
            "min_tokens": int(llm.get("evidence_min_tokens", DEFAULT_MIN_TOKENS)),
            "reject_ellipsis": bool(llm.get("evidence_reject_ellipsis", True))}


def request_config_sha256(rc: Mapping[str, Any]) -> str:
    return sha256_text(canonical_json(rc))


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------


def is_validation_set(name: str) -> bool:
    """validation30 or a validation top-up (``validation_topup<k>``)."""
    return name == "validation30" or _TOPUP_RE.fullmatch(name) is not None


def topup_sets(paths: Paths) -> list[str]:
    """Top-up sets that have a sample file, in numeric order."""
    names = [p.stem for p in paths.samples_dir.glob("validation_topup*.csv") if _TOPUP_RE.fullmatch(p.stem)]
    return sorted(names, key=lambda n: int(n[len("validation_topup"):]))


def hand_coded_sets(paths: Paths) -> list[str]:
    """practice, pilot20 and every member of the configured gate set (never sent to the full run).

    D-042: practice, pilot20, validation30 and its top-ups. pilot20 is calibration only but
    still hand-coded. The 20 validation50 decisions outside validation30 are not hand-coded,
    so they go to the full LLM run.
    """
    return list(dict.fromkeys(["practice", "pilot20", *gate_member_sets(paths)]))


def labelable_set(name: str) -> bool:
    return name == FULL_SET or (S.is_known_set(name) and name != "flagged_review" and name not in UNCODED_SETS)


def gate_member_sets(paths: Paths, gate_set: str | None = None) -> list[str]:
    """Sets in a gate set name. D-042: gate and gold on validation30 (+ top-ups); pilot20 is
    calibration only. So ``validation30`` = validation30 + every top-up with a sample file;
    any other name -> itself."""
    name = gate_set or paths.llm.get("gate_set", DEFAULT_GATE_SET)
    if name == A.GATE_BASE_SET:
        return [name] + topup_sets(paths)
    return [name]


def default_estimate_sets(paths: Paths) -> list[str]:
    """Sets costed by default: the gate set's base set and the full run."""
    return list(dict.fromkeys([paths.llm.get("gate_set", DEFAULT_GATE_SET), FULL_SET]))


def allowed_models(cfg: Mapping[str, Any]) -> list[str]:
    return list(cfg.get("llm", {}).get("allowed_models") or DEFAULT_ALLOWED_MODELS)


def check_model_allowed(cfg: Mapping[str, Any], model: str, allow_model: str | None) -> bool:
    """D-030b: refuse a model outside ``llm.allowed_models`` unless ``--allow-model <id>`` names it.

    Returns True when the model was allowed only by the flag (the caller logs it)."""
    if model in allowed_models(cfg):
        return False
    if allow_model and allow_model == model:
        return True
    raise GuardError(f"Model {model!r} is not in llm.allowed_models {allowed_models(cfg)} (D-030b). To use it "
                     f"anyway pass --allow-model {model} (its use is logged); it also needs a price in "
                     f"llm.prices_usd_per_mtok.")


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def guarded_sets_for(set_name: str, paths: Paths) -> list[str]:
    """Sets whose human submissions must all exist before the LLM may label ``set_name``.

    Empty for an unguarded set. A validation set (validation30, top-ups) is guarded, and so
    is every member of the configured gate set: labelling it needs both coders'
    submissions for that set. D-042: pilot20 is calibration only, so it is an ordinary
    (unguarded) set and no longer has to be submitted before validation30 is labelled.
    """
    if not (is_validation_set(set_name) or set_name in gate_member_sets(paths)):
        return []
    return [set_name]


def validation_guard(set_name: str, paths: Paths) -> None:
    """Refuse to label a guarded set (:func:`guarded_sets_for`) unless, for every required
    set, every coder's submission exists, passes its hash check
    (``agreement.load_submission(verify_hash=True)``) and has a Step-1 (blind) record for
    every decision in the sample (spec 7.2; D-042)."""
    required = guarded_sets_for(set_name, paths)
    if not required:
        return
    coders = [str(c) for c in (paths.cfg.get("project", {}) or {}).get("coders") or []]
    if not coders:
        raise GuardError(f"Refusing to run the LLM on {set_name}: config project.coders is empty, so the guard "
                         f"cannot check that both human submissions exist.")
    problems: list[str] = []
    for sname in required:
        try:
            expected = set(read_sample_ids(paths, sname))
        except GuardError as exc:
            problems.append(str(exc))
            continue
        for c in coders:
            p = A.submission_path(paths.submissions_dir, c, sname)
            try:
                recs = A.load_submission(p, verify_hash=True)
            except A.SubmissionError as exc:
                problems.append(str(exc))
                continue
            blind = {str(r.get("decision_id")) for r in recs if r.get("step") == "blind"}
            missing = sorted(expected - blind, key=lambda x: (len(x), x))
            if missing:
                problems.append(f"{p} has no Step-1 record for {len(missing)} sample decision(s): "
                                f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    if problems:
        need = " and ".join(required)
        raise GuardError(
            f"Refusing to run the LLM on {set_name}: both human submissions (both coders) for {need} must exist first, "
            f"so the coders cannot have seen LLM output and the gold set is not used to tune the prompt (D-042). "
            f"Problems: " + "; ".join(problems))


def read_gate(paths: Paths) -> dict[str, Any] | None:
    p = paths.gate_dir / GATE_LATEST
    return json.loads(p.read_text()) if p.exists() else None


def full_run_gate(paths: Paths, model: str, bundle: PromptBundle, override_reason: str | None,
                  request_config_sha: str | None = None) -> dict[str, Any]:
    """Check the LLM-vs-gold gate before a full-frame run (spec 7.5; D-030a).

    Passes only if the latest gate file says PASS for a non-mock comparison on the
    configured gate set (``llm.gate_set``; D-042: validation30 + every top-up), covering every decision in
    those samples, with the same model, prompt hash, rulebook hash and request
    fingerprint. Otherwise raises :class:`GuardError`, unless an override reason is
    given; the override is returned so the caller logs it.
    """
    gate = read_gate(paths)
    problems: list[str] = []
    gate_name = paths.llm.get("gate_set", DEFAULT_GATE_SET)
    members = gate_member_sets(paths)
    if gate is None:
        problems.append(f"no gate file at {paths.gate_dir / GATE_LATEST} (run scripts/12 first)")
    else:
        if gate.get("overall") != "PASS":
            problems.append(f"gate result is {gate.get('overall')} (run {gate.get('run_id')})")
        if gate.get("mock"):
            problems.append("gate file comes from a mock run")
        if list(gate.get("gate_members") or [gate.get("set")]) != members:
            problems.append(f"gate was computed on {gate.get('gate_members') or gate.get('set')!r}, not on the "
                            f"configured gate set {gate_name!r} = {members}")
        try:
            expected_n = len({d for m in members for d in read_sample_ids(paths, m)})
        except GuardError as exc:
            expected_n = None
            problems.append(str(exc))
        if expected_n is not None and gate.get("n_gold") != expected_n:
            problems.append(f"gate n_gold {gate.get('n_gold')} != {expected_n} decisions in {members}")
        if gate.get("model") != model:
            problems.append(f"gate model {gate.get('model')} != requested model {model}")
        if gate.get("prompt_sha256") != bundle.prompt_sha256:
            problems.append("prompt templates changed since the gate run")
        if gate.get("rulebook_sha256") != bundle.rulebook_sha256:
            problems.append("rulebook changed since the gate run")
        if request_config_sha is not None and gate.get("request_config_sha256") != request_config_sha:
            problems.append("request settings (input mode, effort, thinking, max tokens, excerpt length, evidence "
                            "thresholds, normaliser or passage keywords) changed since the gate run")
    status = {"gate_file": str(paths.gate_dir / GATE_LATEST), "gate_run_id": (gate or {}).get("run_id"),
              "gate_overall": (gate or {}).get("overall"), "problems": problems, "checked_at": _now()}
    if not problems:
        status["result"] = "PASS"
        return status
    if not override_reason or not override_reason.strip():
        raise GuardError("Refusing the full-frame run: the LLM-vs-gold gate has not passed: " + "; ".join(problems)
                         + ". To proceed anyway pass --override-gate \"<reason>\" (its use is logged).")
    status["result"] = "OVERRIDDEN"
    status["override_reason"] = override_reason.strip()
    paths.gate_overrides.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.gate_overrides, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(status) + "\n")
    return status


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def read_sample_ids(paths: Paths, set_name: str) -> list[str]:
    p = paths.samples_dir / f"{set_name}.csv"
    if not p.exists():
        raise GuardError(f"Sample file {p} not found (run scripts/06 first).")
    df = pd.read_csv(p, dtype={"decision_id": str})
    if "order" in df.columns:
        df = df.sort_values("order", kind="stable")
    return df["decision_id"].astype(str).tolist()


def hand_coded_ids(paths: Paths) -> set[str]:
    """IDs in every hand-coded sample file, including validation top-ups (D-030a)."""
    ids: set[str] = set()
    for s in hand_coded_sets(paths):
        p = paths.samples_dir / f"{s}.csv"
        if p.exists():
            ids.update(pd.read_csv(p, dtype={"decision_id": str})["decision_id"].astype(str))
    return ids


def load_frame(paths: Paths) -> pd.DataFrame:
    if not paths.frame.exists():
        raise GuardError(f"Frame {paths.frame} not found (run scripts/02 first).")
    f = pd.read_parquet(paths.frame)
    f["decision_id"] = f["decision_id"].astype(str)
    return f


def set_ids(paths: Paths, set_name: str) -> list[str]:
    """Decision IDs for a sample set, or for ``full`` = frame minus hand-coded sets and
    minus excluded court systems (config ``filters.exclude_court_systems``)."""
    if set_name != FULL_SET:
        return read_sample_ids(paths, set_name)
    f = load_frame(paths)
    excl = set(paths.cfg.get("filters", {}).get("exclude_court_systems", []))
    if "court_system" in f.columns and excl:
        f = f[~f["court_system"].isin(excl)]
    hc = hand_coded_ids(paths)
    return sorted((d for d in f["decision_id"] if d not in hc), key=lambda x: (len(x), x))


def load_passages(paths: Paths, decision_id: str) -> dict[str, Any] | None:
    p = paths.passages_dir / f"{decision_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_raw_text(paths: Paths, decision_id: str) -> str | None:
    p = paths.text_dir / f"{decision_id}.txt"
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def load_normalised_text(paths: Paths, decision_id: str) -> NormalisedText | None:
    """Normalised decision text: ``<id>.norm.txt`` if present, else normalise ``<id>.txt``."""
    norm = paths.text_dir / f"{decision_id}.norm.txt"
    if norm.exists():
        return NormalisedText(norm.read_text(encoding="utf-8"), already_normalised=True)
    raw = load_raw_text(paths, decision_id)
    return NormalisedText(raw) if raw is not None else None


def _meta(frame: pd.DataFrame | None, decision_id: str) -> dict[str, str]:
    keys = ("case_name", "court_raw", "date", "court_system", "court_level")
    out = {k: "" for k in keys}
    if frame is not None:
        rows = frame[frame["decision_id"] == decision_id]
        if len(rows):
            r = rows.iloc[0]
            for k in keys:
                v = r.get(k, "")
                if k == "date" and pd.notna(v) and hasattr(v, "date"):
                    v = v.date().isoformat()
                out[k] = "" if v is None or (isinstance(v, float) and pd.isna(v)) or (v is pd.NaT) else str(v)
    return out


def stale_passages(paths: Paths, decision_id: str, pf: Mapping[str, Any]) -> str | None:
    """Why a passage file cannot be trusted, or None: its ``keywords_config_hash`` differs from
    the current config, or ``text/<id>.txt`` changed since the passages were cut."""
    if pf.get("keywords_config_hash") != PS.keywords_config_hash(paths.cfg.get("passages", {}) or {}):
        return "keywords_config_hash differs from config passages (re-run scripts/05)"
    tp = paths.text_dir / f"{decision_id}.txt"
    if tp.exists() and sha256_file(tp) != pf.get("text_sha256"):
        return "text file changed since the passages were extracted (re-run scripts/05)"
    return None


def unavailable_reason(paths: Paths, decision_id: str, input_mode: str) -> str:
    """Reason code for a decision render_user could not render."""
    if input_mode != "fulltext":
        pf = load_passages(paths, decision_id)
        if pf is not None and stale_passages(paths, decision_id, pf):
            return "stale_passages"
        if pf is None:
            return "no_passage_file"
    return "no_text_file"


@dataclass
class DecisionInput:
    decision_id: str
    user_text: str
    input_mode: str          # passages | opening_excerpt | fulltext
    chars: int


def render_user(bundle: PromptBundle, paths: Paths, decision_id: str, frame: pd.DataFrame | None,
                input_mode: str) -> DecisionInput | None:
    """Render the user message for one decision, or ``None`` if its text is unavailable.

    Excerpts are sent normalised (same normaliser as the evidence check) so a verbatim
    quote of what the model sees also matches the normalised full text.
    """
    llm = paths.llm
    raw = load_raw_text(paths, decision_id)
    mode_used = input_mode
    if input_mode == "fulltext":
        if raw is None:
            return None
        excerpts = normalise(raw)
        note = bundle.fragment("note_fulltext", "Full decision text.")
    else:
        pf = load_passages(paths, decision_id)
        if pf is None or stale_passages(paths, decision_id, pf):
            return None
        passages = pf.get("passages") or []
        if passages:
            hdr = bundle.fragment("passage_header", "[Passage {i} | characters {start}-{end}]").strip()
            parts = []
            for i, p in enumerate(passages, 1):
                h = hdr.replace("{i}", str(i)).replace("{start}", str(p["start"])).replace("{end}", str(p["end"]))
                parts.append(f"{h}\n{normalise(p['text'])}")
            excerpts = "\n\n".join(parts)
            note = bundle.fragment("note_passages", "Keyword passages only (window +/-{window_chars} characters).")
            note = note.strip().replace("{window_chars}", str(pf.get("window_chars", "?")))
        else:
            n = int(llm.get("opening_excerpt_chars_if_no_passages", 6000))
            if raw is None or n <= 0:
                return None
            excerpts = normalise(raw)[:n]
            mode_used = "opening_excerpt"
            note = bundle.fragment("note_opening_excerpt", "No keyword passages; first {n} characters shown.")
            note = note.strip().replace("{n}", str(n))
    m = _meta(frame, decision_id)
    text = (bundle.user_template
            .replace("{decision_id}", decision_id).replace("{case_name}", m["case_name"])
            .replace("{court}", m["court_raw"]).replace("{date}", m["date"])
            .replace("{court_system}", m["court_system"]).replace("{court_level}", m["court_level"])
            .replace("{input_note}", note.strip()).replace("{excerpts}", excerpts))
    return DecisionInput(decision_id, text, mode_used, len(text))


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------


def answer_problems(answer: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """Problems with the model's JSON answer (label_v3): the JSON schema, then the form rules
    the schema cannot express. Empty list = valid. Nothing is repaired.

    * excluded (S1 = Yes): ``derivative`` false, every answer null, every evidence "".
    * otherwise A1-A3 and B1 are "yes"/"no"; B2 and B3 are "yes"/"no" when B1 is "yes" and
      null when B1 is "no".
    * every "yes" has a non-empty sentence in ``evidence.<question>``; every other answer
      has "" (a sentence the form would not keep is a sign of a mixed-up answer).
    """
    problems: list[str] = []
    v = jsonschema.Draft202012Validator(schema)
    for err in sorted(v.iter_errors(answer), key=lambda e: list(e.path)):
        loc = ".".join(str(x) for x in err.path) or "(root)"
        problems.append(f"schema: {loc}: {err.message}")
    if problems:
        return problems
    ans, ev = answer["answers"], answer["evidence"]
    if answer["excluded"]:
        if answer["derivative"]:
            problems.append("derivative must be false when excluded is true (S1: nothing else needs answering)")
        problems += [f"answers.{q} must be null when excluded is true" for q in QUESTIONS if ans[q] is not None]
    else:
        for q in tuple(S.SIMPLE_A_QUESTIONS) + ("b_duty",):
            if ans[q] is None:
                problems.append(f"answers.{q} must be \"yes\" or \"no\"")
        for q in ("b_read", "b_quote"):
            if ans["b_duty"] == "yes" and ans[q] is None:
                problems.append(f"answers.{q} must be \"yes\" or \"no\" when b_duty is \"yes\"")
            if ans["b_duty"] != "yes" and ans[q] is not None:
                problems.append(f"answers.{q} must be null when b_duty is not \"yes\"")
    for q in QUESTIONS:
        if ans[q] == "yes" and not str(ev[q]).strip():
            problems.append(f"evidence.{q} is empty, but answers.{q} is \"yes\" (\"yes\" needs a pasted sentence)")
        if ans[q] != "yes" and str(ev[q]).strip():
            problems.append(f"evidence.{q} must be \"\" because answers.{q} is not \"yes\"")
    return problems


def answer_to_labels(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The record the coding app would save for the same answers: :func:`schemas.simple_step1`
    (shared with ``coding_helpers.simple_form_to_step1``), then ``coding_store.normalize_step1``
    (what ``CodingStore`` applies on save)."""
    return normalize_step1(S.simple_step1(
        excluded=bool(answer.get("excluded")), derivative=bool(answer.get("derivative")),
        answers=answer.get("answers") or {}, evidence=answer.get("evidence") or {},
        notes=answer.get("notes") or "", flag_for_discussion=bool(answer.get("flag_for_discussion"))))


def parse_response(resp: LLMResponse, schema: Mapping[str, Any]
                   ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Parse and validate one response: ``(labels, answer, problems)``.

    ``answer`` is the model's parsed JSON (None if it is not a JSON object); ``labels`` is
    the converted Step-1 record (:func:`answer_to_labels`), only when there are no problems.
    The record must pass ``schemas.validate_step1`` like a human record.
    """
    if resp.error:
        return None, None, [f"api error: {resp.error}"]
    if resp.stop_reason not in (None, "end_turn"):
        return None, None, [f"stop_reason {resp.stop_reason!r} (output may be truncated or refused)"]
    try:
        answer = json.loads(resp.text)
    except json.JSONDecodeError as exc:
        return None, None, [f"invalid JSON: {exc.msg} at position {exc.pos}"]
    if not isinstance(answer, dict):
        return None, None, ["top-level JSON value is not an object"]
    problems = answer_problems(answer, schema)
    if problems:
        return None, answer, problems
    labels = answer_to_labels(answer)
    problems = [f"record: {p}" for p in S.validate_step1(labels)]
    return (None if problems else labels), answer, problems


#: Evidence path of a converted record -> question id the model answered (for the re-queue note).
PATH_TO_QUESTION: dict[str, str] = {
    **{f"variable_a.evidence.{c}": q for q, c in S.SIMPLE_A_QUESTIONS.items()},
    **{f"variable_b.evidence_parts.{q}": q for q in S.SIMPLE_B_QUESTIONS},
}


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------


_CID_RE = re.compile(r"[^A-Za-z0-9_-]")


def custom_id(decision_id: str, purpose: str, attempt: int) -> str:
    """Batch-safe request ID (letters, digits, ``_``, ``-``; at most 64 characters)."""
    return _CID_RE.sub("-", f"d{decision_id}__{purpose}__a{attempt}")[:64]


def new_run_id(set_name: str, model: str, mock: bool) -> str:
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{'MOCK_' if mock else ''}{set_name}_{model}_{ts}"


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    """JSONL reader that skips an incomplete last line with a warning (resume after a crash)."""
    return read_jsonl_tolerant(p)


def _append_jsonl(p: Path, rec: Mapping[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


@dataclass
class Run:
    """An LLM run directory ``llm_runs/<run_id>/``."""

    run_id: str
    dir: Path
    meta: dict[str, Any]
    bundle: PromptBundle

    @property
    def calls_path(self) -> Path:
        return self.dir / "calls.jsonl"

    @property
    def outputs_path(self) -> Path:
        return self.dir / "outputs.jsonl"

    @property
    def final_path(self) -> Path:
        return self.dir / "final.jsonl"

    def outputs(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.outputs_path)

    @classmethod
    def open(cls, paths: Paths, run_id: str) -> "Run":
        d = paths.run_dir(run_id)
        if not (d / "run.json").exists():
            raise GuardError(f"Run {run_id} not found in {paths.runs_dir}.")
        meta = json.loads((d / "run.json").read_text())
        frozen = d / "frozen"
        if not (frozen / "rulebook.md").exists():
            raise GuardError(f"Run {run_id} has no frozen rulebook ({frozen / 'rulebook.md'}); it was made with a "
                             f"removed prompt version. Start a new run.")
        bundle = PromptBundle.load(frozen, (frozen / "rulebook.md").read_text(encoding="utf-8"),
                                   meta.get("prompt_version", DEFAULT_PROMPT_VERSION))
        if bundle.prompt_sha256 != meta["prompt_sha256"] or bundle.rulebook_sha256 != meta["rulebook_sha256"]:
            raise GuardError(f"Frozen prompt or rulebook in {frozen} does not match the hashes in run.json; "
                             f"the run directory has been edited.")
        return cls(run_id, d, meta, bundle)

    @classmethod
    def create_or_resume(cls, paths: Paths, run_id: str, meta: dict[str, Any], bundle: PromptBundle,
                         echo: Callable[[str], None] = print) -> "Run":
        d = paths.run_dir(run_id)
        if (d / "run.json").exists():
            run = cls.open(paths, run_id)
            for k in ("set", "model", "mock", "input_mode", "request_config_sha256"):
                if run.meta.get(k) != meta.get(k):
                    raise GuardError(f"Run {run_id} exists with {k}={run.meta.get(k)!r}, not {meta.get(k)!r} "
                                     f"(settings changed since the run started). Use a new --run-id, or restore "
                                     f"the settings to resume.")
            if bundle.rulebook_sha256 != run.bundle.rulebook_sha256 or bundle.prompt_sha256 != run.bundle.prompt_sha256:
                echo("NOTE: docs/rulebook.md or the prompt templates changed since this run started; resuming "
                     "with the run's frozen copies (start a new run to use the new versions).")
            return run
        d.mkdir(parents=True, exist_ok=False)
        hashes = bundle.freeze(d / "frozen")
        meta = {**meta, "run_id": run_id, "created_at": _now(), "git_commit": git_commit(),
                "prompt_version": bundle.version, "prompt_sha256": bundle.prompt_sha256,
                "rulebook_sha256": bundle.rulebook_sha256, "frozen_hashes": hashes,
                "instrument_sha256": sha256_text(bundle.instrument()),  # diagnostic only: the part sent
                "normaliser": NORMALISE_SOURCE}
        (d / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
        return cls(run_id, d, meta, bundle)

    def add_event(self, event: Mapping[str, Any]) -> None:
        """Append to the run's event history (resumes, overrides, ledger rows)."""
        _append_jsonl(self.dir / "events.jsonl", {"at": _now(), **event})


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


def make_request(bundle: PromptBundle, cfg_llm: Mapping[str, Any], model: str, decision_id: str,
                 user_text: str, purpose: str, attempt: int) -> LLMRequest:
    """One labelling request. ``max_tokens``, ``thinking``, ``effort`` and ``temperature`` come
    from the same config keys that :func:`request_config` fingerprints."""
    return LLMRequest(
        custom_id=custom_id(decision_id, purpose, attempt),
        model=model,
        system_blocks=[{"text": bundle.system_text(), "cache": bool(cfg_llm.get("prompt_caching", True))}],
        user_text=user_text,
        output_schema=bundle.schema,
        max_tokens=int(cfg_llm.get("max_output_tokens", 1500)),
        thinking=thinking_for_model(cfg_llm, model),
        effort=cfg_llm.get("effort") or None,
        temperature=cfg_llm.get("temperature"),
        prompt_sha256=bundle.prompt_sha256,
        metadata={"decision_id": decision_id, "purpose": purpose, "attempt": attempt},
    )


def _output_record(run: Run, decision_id: str, model: str, input_mode: str, labels: dict[str, Any] | None,
                   answer: dict[str, Any] | None, problems: list[str], attempt: int, purpose: str, usage: Usage,
                   request_ids: list[str]) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": S.SCHEMA_VERSION,
        "run_id": run.run_id,
        "decision_id": decision_id,
        "model": model,
        "prompt_sha256": run.bundle.prompt_sha256,
        "rulebook_sha256": run.bundle.rulebook_sha256,
        "input_mode": input_mode,
        "labels": labels if (labels and not problems) else {},
        "answer": answer,
        "valid_json": not problems,
        "attempt": attempt,
        "evidence_check": {},
        "usage": usage.as_dict(),
        "created_at": _now(),
        # extensions (not in schemas.LLMLabelOutput; harmless extra keys)
        "purpose": purpose,
        "status": _status_of(problems),
        "problems": problems,
        "custom_ids": request_ids,
    }
    return rec


def _is_api_error(problems: Sequence[str]) -> bool:
    return any(str(p).startswith("api error") for p in problems)


def _is_refusal(problems: Sequence[str]) -> bool:
    return any("stop_reason 'refusal'" in str(p) for p in problems)


def _status_of(problems: Sequence[str]) -> str:
    if not problems:
        return "ok"
    if _is_api_error(problems):
        return "api_error"
    if _is_refusal(problems):
        return "refused"
    return "invalid"


@dataclass
class _Pending:
    decision_id: str
    base_text: str        # user text before any correction note
    extra_note: str       # e.g. evidence re-queue instruction
    input_mode: str
    purpose: str
    attempt: int
    usage: Usage = field(default_factory=Usage)
    custom_ids: list[str] = field(default_factory=list)


def _label_rounds(run: Run, caller: Caller, cfg_llm: Mapping[str, Any], model: str, items: list[_Pending],
                  batch: bool, echo: Callable[[str], None], sleep: Callable[[float], None]) -> list[dict[str, Any]]:
    """Call the model for each item; retry invalid outputs once (``max_json_retries``).

    The "fix your JSON" retry is sent only for content problems (invalid JSON, schema or
    form-rule violations, truncation at ``max_tokens``). It is never sent for an API
    error (re-sent on resume instead) or a refusal (recorded as ``refused``).
    Writes one outputs.jsonl record per decision (the final attempt). Returns them.
    """
    max_retries = int(cfg_llm.get("max_json_retries", 1))
    results: list[dict[str, Any]] = []
    current = items
    round_no = 0
    while current:
        reqs = {}
        for it in current:
            note = it.extra_note
            req = make_request(run.bundle, cfg_llm, model, it.decision_id, it.base_text + note, it.purpose, it.attempt)
            reqs[it.decision_id] = (it, req)
        if batch:
            state = run.dir / f"batch_{current[0].purpose}_round{round_no}.json"
            resps = caller.call_batch([r for _, r in reqs.values()], state,
                                      poll_seconds=float(cfg_llm.get("batch_poll_seconds", 60)), sleep=sleep, echo=echo)
            pairs = [(it, req, resps[req.custom_id]) for it, req in reqs.values()]
        else:
            pairs = []
            for it, req in reqs.values():
                pairs.append((it, req, caller.call(req)))
        nxt: list[_Pending] = []
        for it, req, resp in pairs:
            it.usage = it.usage + resp.usage
            it.custom_ids.append(req.custom_id)
            labels, answer, problems = parse_response(resp, run.bundle.schema)
            if problems and round_no < max_retries and not _is_api_error(problems) and not _is_refusal(problems):
                retry_note = run.bundle.json_retry_template.replace(
                    "{problems}", "\n".join(f"- {p}" for p in problems[:20]))
                nxt.append(_Pending(it.decision_id, it.base_text, it.extra_note + retry_note, it.input_mode,
                                    it.purpose, it.attempt + 1, it.usage, it.custom_ids))
                continue
            rec = _output_record(run, it.decision_id, model, it.input_mode, labels, answer, problems, it.attempt,
                                 it.purpose, it.usage, it.custom_ids)
            _append_jsonl(run.outputs_path, rec)
            results.append(rec)
            echo(f"  {it.decision_id}: {rec['status']} (attempt {it.attempt}"
                 f"{'; ' + problems[0] if problems else ''})")
        current = nxt
        round_no += 1
    return results


@dataclass
class LabelRunResult:
    run: Run
    n_target: int
    n_skipped_done: int
    n_unavailable: int
    outputs: list[dict[str, Any]]
    stats: Any
    stopped: str | None = None


def _guard_for(paths: Paths, llm: Mapping[str, Any], approve_cost: float | None, mock: bool,
               this_run_dir: Path | None) -> BudgetGuard:
    """Budget guard with prior spend = max(ledger, logged calls) and other pending batches reserved."""
    exclude = sorted(this_run_dir.glob("batch_*.json")) if this_run_dir is not None and this_run_dir.exists() else []
    pending, _ = pending_batch_usd(paths.runs_dir, exclude)
    return BudgetGuard(approve_cost, float(llm.get("approved_budget_usd", 30.0)),
                       prior_spend(paths.ledger, paths.runs_dir), mock=mock, pending_usd=pending)


def run_labelling(cfg: Mapping[str, Any], paths: Paths, set_name: str, client: LLMClient, *,
                  run_id: str | None = None, model: str | None = None, limit: int | None = None,
                  batch: bool = False, approve_cost: float | None = None, override_gate: str | None = None,
                  allow_model: str | None = None,
                  echo: Callable[[str], None] = print, sleep: Callable[[float], None] | None = None) -> LabelRunResult:
    """Label a set (scripts/10). Guards first, then cost approval, then calls.

    Raises :class:`GuardError` (set name, model allow-list, validation guard, gate),
    :class:`llm_client.CostNotApproved`, or the API-stop errors
    :class:`llm_client.FatalAPIError` / :class:`llm_client.TooManyAPIErrors` (outputs so
    far are kept; every paid call is already in the ledger). A :class:`BudgetExceeded`
    during the run stops it cleanly and sets ``stopped``.
    """
    import time as _time
    llm = cfg.get("llm", {})
    model = model or llm["model"]
    mock = client.is_mock
    if not labelable_set(set_name):
        raise GuardError(f"--set must be practice, pilot20, validation30, validation_topup<k> or full "
                         f"(got {set_name!r}; validation50 is not coded, D-042)")
    allowed_by_flag = check_model_allowed(cfg, model, allow_model)
    validation_guard(set_name, paths)
    resuming = bool(run_id) and (paths.run_dir(run_id) / "run.json").exists()
    # A resumed run always uses its frozen prompt and rulebook; a new run freezes the current ones.
    bundle = Run.open(paths, run_id).bundle if resuming else load_current_bundle(paths)  # type: ignore[arg-type]
    current = bundle
    if resuming and paths.rulebook.exists():
        try:
            current = load_current_bundle(paths)  # only to tell the user that the current files changed
        except GuardError as exc:
            echo(f"NOTE: the current prompt/rulebook cannot be rendered ({exc}); resuming with the run's frozen copies.")
    input_mode = llm.get("input_mode", "passages")
    rconf = request_config(cfg, model, input_mode)
    rsha = request_config_sha256(rconf)
    gate_status = None
    if set_name == FULL_SET:
        gate_status = full_run_gate(paths, model, bundle, override_gate, rsha)
        if gate_status["result"] == "OVERRIDDEN":
            echo(f"WARNING: full-run gate OVERRIDDEN ({gate_status['override_reason']}); logged to {paths.gate_overrides}.")
    guard = _guard_for(paths, llm, approve_cost, mock, paths.run_dir(run_id) if run_id else None)

    ids = set_ids(paths, set_name)
    if limit is not None:
        ids = ids[:limit]
    run_id = run_id or new_run_id(set_name, model, mock)
    meta = {"set": set_name, "model": model, "provider": client.provider, "mock": mock, "input_mode": input_mode,
            "batch": batch, "limit": limit, "n_decisions_requested": len(ids),
            "decision_ids_sha256": sha256_text("\n".join(ids)), "gate": gate_status,
            "approved_cost_usd": approve_cost, "approved_budget_usd": llm.get("approved_budget_usd"),
            "request_config": rconf, "request_config_sha256": rsha,
            "allowed_model_override": model if allowed_by_flag else None}
    run = Run.create_or_resume(paths, run_id, meta, current, echo=echo)
    run.add_event({"event": "start", "limit": limit, "batch": batch, "approve_cost": approve_cost,
                   "gate": gate_status, "mock": mock})
    if allowed_by_flag:
        run.add_event({"event": "model_outside_allow_list", "model": model, "allow_model_flag": allow_model,
                       "allowed_models": allowed_models(cfg)})
        echo(f"WARNING: model {model} is outside llm.allowed_models; allowed by --allow-model (logged).")

    # Done = labelled successfully, or not labellable for a content reason (re-sending the identical
    # request would only replay the logged answer). API errors are retried on resume.
    done = {o["decision_id"] for o in run.outputs() if o.get("purpose") == "label" and (
        o.get("status") == "ok" or not _is_api_error(o.get("problems") or []))}
    frame = load_frame(paths) if paths.frame.exists() else None
    items: list[_Pending] = []
    unavailable: list[str] = []
    for d in ids:
        if d in done:
            continue
        di = render_user(run.bundle, paths, d, frame, input_mode)
        if di is None:
            unavailable.append(d)
            continue
        items.append(_Pending(d, di.user_text, "", di.input_mode, "label", 1))
    if unavailable:
        with open(run.dir / "unavailable.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["decision_id", "reason"])
            for d in unavailable:
                w.writerow([d, unavailable_reason(paths, d, input_mode)])
    echo(f"Run {run.run_id}: {len(ids)} decisions in scope, {len(done)} already labelled, "
         f"{len(unavailable)} without text/passages, {len(items)} to label "
         f"({'mock' if mock else client.provider}, model {model}, {'batch' if batch else 'interactive'}).")

    if not mock and items:
        expected = expected_cost(run.bundle, llm, model, [it.base_text for it in items], batch)
        echo(f"Cost estimate for these {len(items)} calls (ESTIMATE, offline chars-based, incl. "
             f"{float(llm.get('retry_margin', 0.15)):.0%} retry margin): ${expected:.4f}. Approved: ${approve_cost:.2f}. "
             f"Spent so far: ${guard.prior:.4f} of ${guard.budget:.2f}"
             f"{f'; ${guard.pending:.4f} reserved for uncollected batches' if guard.pending else ''}.")
        if approve_cost is not None and approve_cost < expected:
            run.add_event({"event": "refused_cost", "expected": expected, "approved": approve_cost})
            raise CostNotApproved(f"Approved amount ${approve_cost:.2f} is below the estimate ${expected:.4f}; "
                                  f"nothing was sent. Re-run with a larger --approve-cost or a smaller --limit.")
        if expected > guard.project_remaining:
            raise BudgetExceeded(f"Estimate ${expected:.4f} exceeds the remaining project budget "
                                 f"${guard.project_remaining:.4f}; nothing was sent.")
    step = "label"
    caller = Caller(client, CallLogger(run.calls_path), guard, llm, ledger=SpendLedger(paths.ledger),
                    run_id=run.run_id, step=step, on_event=run.add_event)
    stopped = None
    outputs: list[dict[str, Any]] = []
    try:
        outputs = _label_rounds(run, caller, llm, model, items, batch, echo, sleep or _time.sleep)
    except BudgetExceeded as exc:
        stopped = str(exc)
        echo(f"STOPPED: {exc}")
    finally:
        _finish_step(run, caller, step + ("_batch" if batch else ""))
    return LabelRunResult(run, len(ids), len(done), len(unavailable), outputs, caller.stats, stopped)


def expected_cost(bundle: PromptBundle, llm: Mapping[str, Any], model: str, user_texts: Sequence[str],
                  batch: bool) -> float:
    """Expected (not worst-case) cost of labelling ``user_texts`` once, plus the retry margin."""
    te = llm.get("token_estimate") or {}
    sys_tok = estimate_tokens(len(bundle.system_text()), llm) + int(te.get("structured_output_overhead_tokens", 300))
    out_tok = int(te.get("assumed_output_tokens", 1000))
    total = 0.0
    for i, t in enumerate(user_texts):
        ut = estimate_tokens(len(t), llm)
        if batch:
            u = Usage(ut + sys_tok, out_tok)
        elif i == 0 or not llm.get("prompt_caching", True):
            u = Usage(ut, out_tok, 0, sys_tok)
        else:
            u = Usage(ut, out_tok, sys_tok, 0)
        total += compute_cost(u, model, llm, batch=batch)
    return total * (1 + float(llm.get("retry_margin", 0.15)))


def _finish_step(run: Run, caller: Caller, step: str) -> None:
    """Write the per-step cost summary. Ledger rows are written per call by the Caller."""
    st = caller.stats
    summary = {"step": step, "calls": st.calls, "reused_from_log": st.reused, "usage": st.usage.as_dict(),
               "estimated_cost_usd": round(st.cost_usd, 6), "mock": caller.client.is_mock, "at": _now()}
    _append_jsonl(run.dir / "cost_summary.jsonl", summary)
    run.add_event({"event": "finish", **summary})


# ---------------------------------------------------------------------------
# Evidence check and re-queue (scripts/11)
# ---------------------------------------------------------------------------


def latest_outputs(run: Run) -> dict[str, dict[str, Any]]:
    """Latest output record per decision (any purpose)."""
    last: dict[str, dict[str, Any]] = {}
    for o in run.outputs():
        last[o["decision_id"]] = o
    return last


@dataclass
class EvidenceRunResult:
    final: list[dict[str, Any]]
    report: dict[str, Any]
    pending_requeue: list[str]
    stopped: str | None = None


def _check_one(paths: Paths, did: str, labels: Mapping[str, Any], ev: Mapping[str, Any],
               cache: dict[str, NormalisedText | None]) -> dict[str, MatchResult] | None:
    if did not in cache:
        cache[did] = load_normalised_text(paths, did)
    t = cache[did]
    if t is None:
        return None
    return check_labels(labels, t, float(ev["fuzzy_threshold"]), min_tokens=int(ev["min_tokens"]),
                        reject_ellipsis=bool(ev["reject_ellipsis"]))


_REASON_WORDS = {"not_found": "not found", "ellipsis": "ellipsis", "too_short": "too short"}


def run_evidence_check(cfg: Mapping[str, Any], paths: Paths, run_id: str, client: LLMClient | None, *,
                       approve_cost: float | None = None, skip_requeue: bool = False,
                       allow_model: str | None = None,
                       echo: Callable[[str], None] = print) -> EvidenceRunResult:
    """Verify every supporting sentence, re-queue failures once, mark the rest unresolved.

    The run's own evidence settings (from ``run.json``) are used, so a check always
    matches the fingerprint the gate records. A quote fails when it is not found, contains
    an ellipsis, or has fewer than ``evidence_min_tokens`` words (D-030d).

    * ``client is None`` and not ``skip_requeue``: checks only; if any label needs a
      re-queue, writes ``requeue_pending.csv`` and does NOT write ``final.jsonl``.
    * ``skip_requeue``: failures are marked ``unresolved`` without a re-queue (logged).
    * otherwise: re-queues each failing decision once (whole decision re-labelled with a
      corrective instruction listing the quotes and why they failed), re-checks, and writes
      ``final.jsonl`` plus ``evidence_report.json`` / ``.md``.

    Refuses (GuardError) a mock client on a real run and a real client on a mock run, a
    model outside the allow-list without ``allow_model``, and a re-queue whose current
    request settings differ from the run's.
    """
    llm = cfg.get("llm", {})
    run = Run.open(paths, run_id)
    if client is not None and bool(client.is_mock) != bool(run.meta.get("mock")):
        raise GuardError(
            f"Run {run_id} is a {'mock' if run.meta.get('mock') else 'real'} run but the re-queue client is "
            f"{'a mock' if client.is_mock else 'real'}. Mixing them would put "
            f"{'fake labels into a real run' if client.is_mock else 'paid calls into a mock run'}; refused.")
    rconf_run = run.meta.get("request_config") or {}
    ev = dict(rconf_run.get("evidence") or evidence_settings(llm))
    texts: dict[str, NormalisedText | None] = {}
    outs = run.outputs()
    first_label: dict[str, dict[str, Any]] = {}
    requeue_out: dict[str, dict[str, Any]] = {}
    for o in outs:
        if o.get("purpose") == "label":
            first_label[o["decision_id"]] = o
        elif o.get("purpose") == "evidence_requeue" and o.get("status") != "api_error":
            # an API error is not an answer: the decision is re-queued again on the next run
            requeue_out[o["decision_id"]] = o

    checks: dict[str, dict[str, MatchResult] | None] = {}
    need_requeue: list[str] = []
    for did, o in sorted(first_label.items()):
        if o.get("status") != "ok":
            continue
        res = _check_one(paths, did, o["labels"], ev, texts)
        checks[did] = res
        if res is not None and failed_paths(res) and did not in requeue_out:
            need_requeue.append(did)

    stopped = None
    model = run.meta["model"]
    if need_requeue and not skip_requeue:
        if client is None:
            pend = run.dir / "requeue_pending.csv"
            with open(pend, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["decision_id", "failed_paths"])
                for d in need_requeue:
                    w.writerow([d, ";".join(f"{p}[{(checks[d] or {})[p].method}]" for p in failed_paths(checks[d] or {}))])
            est = _estimate_requeue_cost(run, paths, llm, need_requeue) * (1 + float(llm.get("retry_margin", 0.15)))
            echo(f"{len(need_requeue)} decision(s) have quotes that failed the check and must be re-queued once "
                 f"(list: {pend}). Estimated cost (ESTIMATE, incl. retry margin): ${est:.4f}. Re-run with --approve-cost <USD> "
                 f"(or --mock for a mock run).")
            report = _evidence_report(run, first_label, requeue_out, checks, {}, pending=need_requeue)
            return EvidenceRunResult([], report, need_requeue)
        allowed_by_flag = check_model_allowed(cfg, model, allow_model)
        rsha_now = request_config_sha256(request_config(cfg, model, run.meta.get("input_mode")))
        if run.meta.get("request_config_sha256") and rsha_now != run.meta["request_config_sha256"]:
            raise GuardError(f"Request settings in config changed since run {run_id} started (effort, thinking, "
                             f"max tokens, excerpt length, evidence thresholds, normaliser or passage keywords). "
                             f"A re-queue would mix settings; restore them, or use --skip-requeue.")
        if allowed_by_flag:
            run.add_event({"event": "model_outside_allow_list", "model": model, "allow_model_flag": allow_model,
                           "step": "evidence_requeue"})
        guard = _guard_for(paths, llm, approve_cost, client.is_mock, run.dir)
        if not client.is_mock:
            est = _estimate_requeue_cost(run, paths, llm, need_requeue) * (1 + float(llm.get("retry_margin", 0.15)))
            echo(f"Re-queue estimate for {len(need_requeue)} decision(s) (ESTIMATE): ${est:.4f}. "
                 f"Approved: ${approve_cost:.2f}.")
            if approve_cost is not None and approve_cost < est:
                run.add_event({"event": "refused_cost", "step": "evidence_requeue", "expected": est,
                               "approved": approve_cost})
                raise CostNotApproved(f"Approved amount ${approve_cost:.2f} is below the re-queue estimate "
                                      f"${est:.4f}; nothing was sent.")
            if est > guard.project_remaining:
                raise BudgetExceeded(f"Re-queue estimate ${est:.4f} exceeds the remaining project budget "
                                     f"${guard.project_remaining:.4f}; nothing was sent.")
        caller = Caller(client, CallLogger(run.calls_path), guard, llm, ledger=SpendLedger(paths.ledger),
                        run_id=run.run_id, step="evidence_requeue", on_event=run.add_event)
        frame = load_frame(paths) if paths.frame.exists() else None
        items = []
        for did in need_requeue:
            di = render_user(run.bundle, paths, did, frame, run.meta["input_mode"])
            if di is None:
                continue
            res = checks[did] or {}
            quotes = dict(_evidence_lookup(first_label[did]["labels"]))
            failed = "\n".join(f"- evidence.{PATH_TO_QUESTION.get(p, p)}: \"{quotes.get(p, '')}\" "
                                f"[{_REASON_WORDS.get(res[p].method, res[p].method)}]" for p in failed_paths(res))
            note = run.bundle.evidence_requeue_template.replace("{failed}", failed)
            items.append(_Pending(did, di.user_text, note, di.input_mode, "evidence_requeue",
                                  int(first_label[did].get("attempt", 1)) + 1))
        api_failed: list[str] = []
        try:
            for rec in _label_rounds(run, caller, llm, model, items, False, echo, lambda s: None):
                if rec.get("status") == "api_error":
                    api_failed.append(rec["decision_id"])
                else:
                    requeue_out[rec["decision_id"]] = rec
        except BudgetExceeded as exc:
            stopped = str(exc)
            echo(f"STOPPED: {exc}")
        finally:
            _finish_step(run, caller, "evidence_requeue")
        if stopped:
            report = _evidence_report(run, first_label, requeue_out, checks, {}, pending=need_requeue)
            return EvidenceRunResult([], report, need_requeue, stopped)
        if api_failed:
            echo(f"{len(api_failed)} re-queue call(s) failed with an API error ({', '.join(api_failed)}); they are "
                 f"not marked unresolved. final.jsonl was not written; re-run scripts/11 to retry them.")
            report = _evidence_report(run, first_label, requeue_out, checks, {}, pending=api_failed)
            return EvidenceRunResult([], report, api_failed)
    elif need_requeue and skip_requeue:
        run.add_event({"event": "skip_requeue", "decisions": need_requeue})
        echo(f"--skip-requeue: {len(need_requeue)} decision(s) with failed quotes are marked unresolved "
             f"without a re-queue (logged in events.jsonl).")

    # build final records
    re_checks: dict[str, dict[str, MatchResult] | None] = {}
    final: list[dict[str, Any]] = []
    for did, o in sorted(first_label.items()):
        rec = dict(o)
        rec["requeued"] = False
        detail: dict[str, Any] = {}
        if o.get("status") != "ok":
            rec["evidence_check"] = {}
        elif checks.get(did) is None:
            rec["evidence_check"] = {}
            rec["status"] = "no_text"
        else:
            res = checks[did] or {}
            rq = requeue_out.get(did)
            if failed_paths(res) and rq is not None:
                rec["requeued"] = True
                rec["requeue_status"] = rq.get("status")
                rec["initial_evidence_check"] = {p: r.method for p, r in res.items()}
                if rq.get("status") == "ok":
                    rres = _check_one(paths, did, rq["labels"], ev, texts) or {}
                    re_checks[did] = rres
                    rec.update({k: rq.get(k) for k in ("labels", "answer", "attempt", "usage", "custom_ids", "created_at")})
                    rec["purpose"] = "evidence_requeue"
                    res = rres
                # requeue invalid: keep first labels, failed quotes become unresolved
            rec["evidence_check"] = {p: ("unresolved" if r.method in FAILED_METHODS else r.method)
                                     for p, r in res.items()}
            detail = {p: r.as_dict() for p, r in res.items()}
        rec["evidence_detail"] = detail
        rec["unresolved_paths"] = [p for p, m in rec["evidence_check"].items() if m == "unresolved"]
        rec["evidence_checked_at"] = _now()
        final.append(rec)

    run.final_path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in final))
    report = _evidence_report(run, first_label, requeue_out, checks, re_checks, pending=[], final=final,
                              skipped_requeue=need_requeue if skip_requeue else [])
    return EvidenceRunResult(final, report, [], stopped)


def _evidence_lookup(labels: Mapping[str, Any]) -> list[tuple[str, str]]:
    from .evidence_check import evidence_items
    return evidence_items(labels)


def _estimate_requeue_cost(run: Run, paths: Paths, llm: Mapping[str, Any], ids: Sequence[str]) -> float:
    """ESTIMATE of one re-queue call per decision (cached system prompt, +600 chars of correction note)."""
    if run.meta.get("mock"):
        return 0.0
    frame = load_frame(paths) if paths.frame.exists() else None
    total = 0.0
    sys_tok = estimate_tokens(len(run.bundle.system_text()), llm)
    out_tok = int((llm.get("token_estimate") or {}).get("assumed_output_tokens", 1000))
    for d in ids:
        di = render_user(run.bundle, paths, d, frame, run.meta["input_mode"])
        if di is None:
            continue
        u = Usage(input_tokens=estimate_tokens(di.chars + 600, llm), output_tokens=out_tok,
                  cache_read_input_tokens=sys_tok)
        total += compute_cost(u, run.meta["model"], llm)
    return total


def _evidence_report(run: Run, first: Mapping[str, Any], requeue: Mapping[str, Any],
                     checks: Mapping[str, Any], re_checks: Mapping[str, Any], pending: Sequence[str],
                     final: Sequence[Mapping[str, Any]] | None = None,
                     skipped_requeue: Sequence[str] = ()) -> dict[str, Any]:
    initial_methods = [r.method for res in checks.values() if res for r in res.values()]
    rep: dict[str, Any] = {
        "run_id": run.run_id, "at": _now(), "normaliser": NORMALISE_SOURCE,
        "n_decisions_labelled": len(first),
        "n_invalid_outputs": sum(1 for o in first.values() if o.get("status") != "ok"),
        "n_no_text": sum(1 for d, r in checks.items() if r is None),
        "initial_label_methods": summarise(initial_methods),
        "n_decisions_requeued": len(requeue),
        "n_requeue_invalid": sum(1 for o in requeue.values() if o.get("status") != "ok"),
        "pending_requeue": list(pending),
        "skipped_requeue": list(skipped_requeue),
    }
    if final is not None:
        fm = [m for r in final for m in r.get("evidence_check", {}).values()]
        rep["final_label_methods"] = summarise(fm)
        rep["final_unresolved_reasons"] = summarise(
            r.get("evidence_detail", {}).get(p, {}).get("method", "not_found")
            for r in final for p in r.get("unresolved_paths") or [])
        rep["n_unresolved_labels"] = sum(1 for m in fm if m == "unresolved")
        rep["n_decisions_with_unresolved"] = sum(1 for r in final if r.get("unresolved_paths"))
        rep["n_fuzzy_labels"] = sum(1 for m in fm if m == "fuzzy")
    (run.dir / "evidence_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    lines = [f"# Evidence check: run `{run.run_id}`", "", f"Normaliser: {NORMALISE_SOURCE}", "",
             "| quantity | value |", "|---|---|"]
    for k, v in rep.items():
        if k in ("run_id", "at", "normaliser"):
            continue
        lines.append(f"| {k} | {v} |")
    lines += ["", "`fuzzy` matches are listed with score and matched text in final.jsonl (evidence_detail) "
              "for audit. Quotes are never rewritten. A quote fails as `not_found`, `ellipsis` (any '...' "
              "or ellipsis character, D-030d) or `too_short` (fewer than the configured minimum of words); "
              "failures left after the single re-queue are `unresolved`."]
    (run.dir / "evidence_report.md").write_text("\n".join(lines) + "\n")
    return rep


def read_final(paths: Paths, run_id: str) -> tuple[Run, list[dict[str, Any]]]:
    run = Run.open(paths, run_id)
    if not run.final_path.exists():
        raise GuardError(f"{run.final_path} not found: run scripts/11_check_evidence.py --run {run_id} first.")
    return run, _read_jsonl(run.final_path)


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------


def _set_inputs(paths: Paths, bundle: PromptBundle, set_name: str, input_mode: str,
                frame: pd.DataFrame | None) -> tuple[list[int], int, str | None]:
    """(rendered user-message lengths, number of decisions, note) for one step.

    When a sample file does not exist yet, the planned size from ``sampling.sizes`` is
    used and the lengths of every available rendered decision stand in for the sample
    (note says so). For ``full``, hand-coded sets that have no sample file yet are
    subtracted at their planned size."""
    sizes = (paths.cfg.get("sampling") or {}).get("sizes") or {}
    note = None
    try:
        ids = set_ids(paths, set_name)
    except GuardError:
        if set_name not in sizes:
            return [], 0, None
        ids = []
    n_total = len(ids)
    if set_name == FULL_SET:
        missing = [s for s in hand_coded_sets(paths) if not (paths.samples_dir / f"{s}.csv").exists()]
        if missing:
            n_total -= sum(int(sizes.get(s, 0)) for s in missing)
            note = f"planned sizes of {missing} subtracted (sample files not drawn yet)"
    elif not ids:
        ids = sorted(p.stem for p in paths.passages_dir.glob("*.json"))
        n_total = int(sizes[set_name])
        note = f"planned size {n_total} (sample file not drawn yet); input lengths from all {len(ids)} passage files"
    chars = []
    for d in ids:
        di = render_user(bundle, paths, d, frame, input_mode)
        if di is not None:
            chars.append(di.chars)
    return chars, max(n_total, 0), note


def measured_from_run(paths: Paths, run_id: str) -> dict[str, float]:
    """Mean tokens per call and calls per decision from a real run's calls.jsonl."""
    run = Run.open(paths, run_id)
    recs = [r for r in CallLogger(run.calls_path).records() if r.get("error") is None]
    if not recs:
        raise GuardError(f"run {run_id} has no successful logged calls")
    if run.meta.get("mock"):
        raise GuardError(f"run {run_id} is a mock run; its token counts are synthetic")
    n = len(recs)
    dec = {r["request"]["metadata"]["decision_id"] for r in recs}
    mean = lambda k: sum(r["usage"][k] for r in recs) / n  # noqa: E731
    return {"n_calls": n, "n_decisions": len(dec), "calls_per_decision": n / max(1, len(dec)),
            "input_tokens": mean("input_tokens"), "output_tokens": mean("output_tokens"),
            "cache_read_input_tokens": mean("cache_read_input_tokens"),
            "cache_creation_input_tokens": mean("cache_creation_input_tokens"), "model": run.meta["model"]}


def estimate_costs(cfg: Mapping[str, Any], paths: Paths, model: str | None = None,
                   sets: Sequence[str] | None = None,
                   from_run: str | None = None, token_counter: Callable[[str], int] | None = None
                   ) -> dict[str, Any]:
    """Project the cost of each step from measured inputs (spec 7.2, cost discipline).

    Method A (default, offline): render the actual prompts for every decision with a
    passage file; tokens = characters / chars_per_token x safety_factor (+ structured-output
    overhead). Interactive steps: first call writes the system prompt to the cache, later
    calls read it. Batch step (full run if ``use_batch_for_full_run``): batch discount, no
    cache hits assumed (conservative). Decisions without passages are costed at the mean.
    Then x (1 + retry_margin).

    Method B (``from_run``): per-call token means and calls per decision measured in a real
    pilot run replace the character estimate and the retry margin.
    """
    llm = cfg.get("llm", {})
    model = model or llm["model"]
    bundle = load_current_bundle(paths)
    te = llm.get("token_estimate") or {}
    overhead = int(te.get("structured_output_overhead_tokens", 300))
    out_tok = int(te.get("assumed_output_tokens", 1000))
    margin = float(llm.get("retry_margin", 0.15))
    frame = load_frame(paths) if paths.frame.exists() else None
    count = token_counter or (lambda text: estimate_tokens(len(text), llm))
    sys_tok = count(bundle.system_text()) + overhead  # role + rulebook instrument + answer format
    measured = measured_from_run(paths, from_run) if from_run else None
    rows = []
    sets = list(sets) if sets is not None else default_estimate_sets(paths)
    for s in sets:
        chars, n_total, note = _set_inputs(paths, bundle, s, llm.get("input_mode", "passages"), frame)
        batch = s == FULL_SET and bool(llm.get("use_batch_for_full_run", True))
        row: dict[str, Any] = {"set": s, "n_decisions": n_total, "n_with_input": min(len(chars), n_total),
                               "batch": batch}
        if note:
            row["input_note"] = note
        if n_total == 0:
            row["note"] = "sample file not found"
            rows.append(row)
            continue
        if measured:
            n_calls = n_total * measured["calls_per_decision"]
            u = Usage(int(measured["input_tokens"]), int(measured["output_tokens"]),
                      int(measured["cache_read_input_tokens"]), int(measured["cache_creation_input_tokens"]))
            if batch:  # no cache assumption for batches
                u = Usage(u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens, u.output_tokens)
            per_call = compute_cost(u, model, llm, batch=batch)
            total = per_call * n_calls
            row.update(method="measured from run " + str(from_run), mean_input_tokens=u.input_tokens,
                       per_call_usd=per_call, calls=n_calls, subtotal_usd=total, total_usd=total)
        elif not chars:
            row["note"] = "no passage/text files yet: cannot estimate"
            rows.append(row)
            continue
        else:
            mean_chars = sum(chars) / len(chars)
            user_toks = [estimate_tokens(c, llm) for c in chars]
            mean_tok = int(round(sum(user_toks) / len(user_toks)))
            user_toks = user_toks[:n_total] if len(user_toks) >= n_total else user_toks + [mean_tok] * (n_total - len(user_toks))
            if len(chars) > n_total:  # stand-in lengths from more decisions than the step: use the mean
                user_toks = [mean_tok] * n_total
            total = 0.0
            for i, ut in enumerate(user_toks):
                if batch:
                    u = Usage(ut + sys_tok, out_tok)
                elif i == 0 or not llm.get("prompt_caching", True):
                    u = Usage(ut, out_tok, 0, sys_tok)
                else:
                    u = Usage(ut, out_tok, sys_tok, 0)
                total += compute_cost(u, model, llm, batch=batch)
            row.update(method="offline chars/%.1f x %.2f estimate" % (float(te.get("chars_per_token", 4.0)),
                                                                        float(te.get("safety_factor", 1.3))),
                       mean_user_chars=round(mean_chars), mean_input_tokens=round(sum(user_toks) / len(user_toks)),
                       system_tokens=sys_tok, per_call_usd=total / n_total, calls=n_total,
                       subtotal_usd=total, total_usd=total * (1 + margin))
        rows.append(row)
    ledger_total = SpendLedger(paths.ledger).total()
    budget = float(llm.get("approved_budget_usd", 30.0))
    grand = sum(r.get("total_usd", 0.0) for r in rows)
    return {"model": model, "assumed_output_tokens": out_tok, "retry_margin": None if measured else margin,
            "measured": measured, "rows": rows, "total_usd": grand, "spent_so_far_usd": ledger_total,
            "budget_usd": budget, "remaining_budget_usd": budget - ledger_total, "at": _now(),
            "system_tokens": sys_tok,
            "prompt_sha256": bundle.prompt_sha256, "rulebook_sha256": bundle.rulebook_sha256,
            "prompt_version": bundle.version}


def format_estimate(est: Mapping[str, Any]) -> str:
    L = [f"# LLM cost estimate ({est['model']}, {est['at']})", "",
         "ESTIMATE, not a measurement. " + ("Token counts measured in a real run." if est["measured"] else
         f"Offline character-based token estimate; assumed {est['assumed_output_tokens']} output tokens per call; "
         f"+{est['retry_margin']:.0%} retry margin."), "",
         "| step | decisions | with input | mode | mean input tok | per call | total |", "|---|---|---|---|---|---|---|"]
    for r in est["rows"]:
        if "total_usd" not in r:
            L.append(f"| {r['set']} | {r['n_decisions']} | {r['n_with_input']} | - | - | - | {r.get('note','')} |")
            continue
        L.append(f"| {r['set']} | {r['n_decisions']} | {r['n_with_input']} | {'batch' if r['batch'] else 'interactive'} "
                 f"| {r.get('mean_input_tokens','')} | ${r['per_call_usd']:.4f} | ${r['total_usd']:.2f} |")
    notes = [f"- {r['set']}: {r['input_note']}" for r in est["rows"] if r.get("input_note")]
    if notes:
        L += ["", "Notes:"] + notes
    L += ["", f"Total for these steps: ${est['total_usd']:.2f}. Spent so far (ledger): ${est['spent_so_far_usd']:.2f}. "
          f"Budget: ${est['budget_usd']:.2f} (remaining ${est['remaining_budget_usd']:.2f}).",
          f"Prompt {est['prompt_version']} sha256 {est['prompt_sha256'][:12]}..., rulebook sha256 "
          f"{est['rulebook_sha256'][:12]}... (system prompt incl. the rulebook's shared instrument: "
          f"{est['system_tokens']} tokens, ESTIMATE)."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# LLM vs gold (scripts/12)
# ---------------------------------------------------------------------------


def write_gate_file(paths: Paths, run: "Run | Sequence[Run]", set_name: str, gate_rows: list[dict[str, Any]],
                    extra: Mapping[str, Any] | None = None, gate_members: Sequence[str] | None = None) -> dict[str, Any]:
    """Write ``results/llm_vs_gold/<gate_id>/gate.json`` and, for the gate set only,
    ``gate_latest.json``.

    ``overall`` is PASS only if every row is PASS (UNDEFINED counts as not passed).
    ``gate_latest.json`` (what scripts/10 checks before a full run) is written only when
    the compared sets equal the configured gate set (``llm.gate_set``, D-030a) and the
    runs are real. Several runs (validation30 plus top-ups) must share model, prompt,
    rulebook and request fingerprint.
    """
    runs = [run] if isinstance(run, Run) else list(run)
    r0 = runs[0]
    members = list(gate_members) if gate_members is not None else [set_name]
    overall = "PASS" if gate_rows and all(r.get("result") == "PASS" for r in gate_rows) else "FAIL"
    run_ids = [r.run_id for r in runs]
    gate_id = run_ids[0] if len(runs) == 1 else "pooled_" + sha256_text("|".join(run_ids))[:12]
    g = {"run_id": gate_id, "run_ids": run_ids, "set": set_name, "gate_members": members,
         "model": r0.meta["model"], "mock": any(bool(r.meta.get("mock")) for r in runs),
         "prompt_sha256": r0.meta["prompt_sha256"], "rulebook_sha256": r0.meta["rulebook_sha256"],
         "request_config_sha256": r0.meta.get("request_config_sha256"),
         "overall": overall, "rows": gate_rows, "written_at": _now(), **(extra or {})}
    d = paths.gate_dir / gate_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "gate.json").write_text(json.dumps(g, indent=2, default=str) + "\n")
    is_gate_set = members == gate_member_sets(paths)
    g["is_gate_set"] = is_gate_set
    if not g["mock"] and is_gate_set:  # a mock run or another set must never replace the real gate file
        (paths.gate_dir / GATE_LATEST).write_text(json.dumps(g, indent=2, default=str) + "\n")
    return g


def same_fingerprint(runs: Sequence["Run"]) -> list[str]:
    """Differences in model / prompt / rulebook / request fingerprint between runs (empty = same)."""
    keys = ("model", "prompt_sha256", "rulebook_sha256", "request_config_sha256")
    out = []
    for k in keys:
        vals = {r.run_id: r.meta.get(k) for r in runs}
        if len(set(map(str, vals.values()))) > 1:
            out.append(f"{k} differs: " + ", ".join(f"{rid}={str(v)[:16]}" for rid, v in vals.items()))
    return out


# ---------------------------------------------------------------------------
# Flagged review (scripts/13)
# ---------------------------------------------------------------------------


def year_bucket(year: Any) -> str:
    try:
        y = int(year)
    except (TypeError, ValueError):
        return "unknown"
    return "2023-24" if y <= 2024 else ("2025" if y == 2025 else "2026")


def error_profile(row: Mapping[str, Any]) -> str:
    if bool(row.get("charlotin_misrepresented")) or bool(row.get("charlotin_false_quote")):
        return "misrep_or_false_quote"
    if bool(row.get("charlotin_fabricated")):
        return "fabricated_only"
    return "none"


def build_flagged_review(paths: Paths, finals: Iterable[Mapping[str, Any]], seed: int
                         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Decisions for human review of Variable A.

    Flagged: decisions where the final LLM Variable A differs from Charlotin's on any core
    category, only if ``llm.flag_llm_differs`` is true (default false since D-050). Also flagged (so a human looks at them): decisions whose LLM output is invalid,
    refused, errored or missing, and decisions with an unresolved Variable A quote
    (D-024e, D-030c). Hand-coded decisions (including top-ups) are never flagged.

    Returns ``(sample_df, strata_df, manifest_df)``:

    * ``sample_df``: ``SAMPLE_COLUMNS`` only (decision_id, set, order); the coder-facing file.
    * ``strata_df``: ``STRATA_COLUMNS`` (Charlotin-derived; coders must not open it, D-029a).
    * ``manifest_df``: decision_id, reasons (generic: ``llm_differs``, ``unresolved_evidence``,
      ``invalid_output``; D-030f), run_id. For the analysts, written under llm_runs/.

    No LLM label value appears in any of them.
    """
    frame = load_frame(paths).set_index("decision_id")
    hc = hand_coded_ids(paths)
    flag_llm_differs = bool(paths.llm.get("flag_llm_differs", False))
    rows, strata, manifest = [], [], []
    for rec in finals:
        did = str(rec["decision_id"])
        if did in hc or did not in frame.index:
            continue
        fr = frame.loc[did]
        reasons = []
        if rec.get("status") != "ok" or not rec.get("labels"):
            reasons.append(REASON_INVALID)
        else:
            cats = set(rec["labels"]["variable_a"]["categories"])
            # D-050: off by default since gold Variable A is the coders' text reading (D-049),
            # so an LLM that differs from Charlotin is not a sign of an LLM error.
            if flag_llm_differs and any((c in cats) != bool(fr.get(f"charlotin_{c}")) for c in S.CORE_CATEGORIES):
                reasons.append(REASON_LLM_DIFFERS)
            if any(p.startswith("variable_a.") for p in rec.get("unresolved_paths") or []):
                reasons.append(REASON_UNRESOLVED)
        if not reasons:
            continue
        cs = str(fr.get("court_system", "unknown"))
        cs = "state" if cs == "territorial" else cs
        yb, ep = year_bucket(fr.get("year")), error_profile(fr)
        rows.append({"decision_id": did, "set": "flagged_review"})
        strata.append({"decision_id": did, "set": "flagged_review", "stratum": f"{yb}|{cs}|{ep}",
                       "year_bucket": yb, "court_system": cs, "error_profile": ep, "sampling_weight": 1.0})
        manifest.append({"decision_id": did, "reasons": ";".join(reasons), "run_id": rec.get("run_id")})
    df = pd.DataFrame(rows, columns=["decision_id", "set"])
    df = df.sort_values("decision_id", key=lambda s: s.map(lambda x: (len(x), x))).reset_index(drop=True)
    order = list(range(1, len(df) + 1))
    random.Random(seed).shuffle(order)
    df["order"] = order
    st = pd.DataFrame(strata, columns=list(S.STRATA_COLUMNS))
    st = st.set_index("decision_id").loc[df["decision_id"]].reset_index() if len(st) else st
    return (df[list(S.SAMPLE_COLUMNS)], st[list(S.STRATA_COLUMNS)],
            pd.DataFrame(manifest, columns=["decision_id", "reasons", "run_id"]))


#: Variable A evidence paths that get an ``a_<cat>_unresolved`` column (D-030c). ``other`` is
#: kept as a column for the analysis input contract; the simple form never selects it.
UNRESOLVED_A_CATEGORIES: tuple[str, ...] = S.CORE_CATEGORIES + ("other",)
#: Notes tag for an excluded file (rulebook S1; added by schemas.simple_step1).
NOT_A_DECISION_TAG = "[not_a_decision]"
#: Notes tag for a later ruling about an earlier AI sanction (rulebook S2, D-036).
DERIVATIVE_DECISION_TAG = "[derivative_decision]"
#: Notes tag for errors found but B1 = No (D-036).
DUTY_IMPLIED_ONLY_TAG = "[duty_implied_only]"
#: Label-table boolean column -> notes tag it is parsed from.
NOTES_TAG_COLUMNS: dict[str, str] = {
    "not_a_decision": NOT_A_DECISION_TAG,
    "derivative_decision": DERIVATIVE_DECISION_TAG,
    "duty_implied_only": DUTY_IMPLIED_ONLY_TAG,
}
_NOTES_TAG_RE = re.compile(r"\[\s*([A-Za-z0-9_]+)\s*\]")


def notes_tags(notes: str | None) -> set[str]:
    """Return the set of ``[tag]`` markers in a notes string, normalised to ``[lowercase]``.
    Order-independent: tags may appear anywhere and in any combination, e.g.
    ``"[derivative_decision] [duty_implied_only] ..."``."""
    return {f"[{m.lower()}]" for m in _NOTES_TAG_RE.findall(str(notes or ""))}


def llm_label_table(finals: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Label table of the valid final LLM labels (``agreement.llm_outputs_to_table``) plus
    per-category unresolved-evidence flags (D-030c): ``a_<cat>_unresolved`` for
    fabricated, misrepresented, false_quote (and an always-False ``other``), and
    ``b_unresolved`` (any B1-B3 sentence). A flag is True when that sentence was still not
    verified after the re-queue. ``not_a_decision``, ``derivative_decision`` and
    ``duty_implied_only`` are True when ``other.notes`` carries that auto tag (added by
    :func:`schemas.simple_step1`, as for the human records)."""
    valid = [r for r in finals if r.get("status") == "ok" and r.get("labels")]
    if not valid:
        return pd.DataFrame()
    tab = A.llm_outputs_to_table(valid)
    unres = {str(r["decision_id"]): set(r.get("unresolved_paths") or []) for r in valid}
    for c in UNRESOLVED_A_CATEGORIES:
        tab[f"a_{c}_unresolved"] = [f"variable_a.evidence.{c}" in unres.get(str(d), set()) for d in tab["decision_id"]]
    tab["b_unresolved"] = [any(p.startswith("variable_b.") for p in unres.get(str(d), set())) for d in tab["decision_id"]]
    notes = {str(r["decision_id"]): str((r["labels"].get("other") or {}).get("notes") or "") for r in valid}
    tags = {d: notes_tags(n) for d, n in notes.items()}
    for col, tag in NOTES_TAG_COLUMNS.items():
        tab[col] = [tag in tags.get(str(d), set()) for d in tab["decision_id"]]
    return tab


# ---------------------------------------------------------------------------
# Mock replies (tests and --mock dry runs only)
# ---------------------------------------------------------------------------

_PASSAGE_HDR = re.compile(r"^\[(?:Passage \d+)[^\]]*\]\n", re.M)


def mock_label_from_request(req: LLMRequest) -> dict[str, Any]:
    """A schema-valid FAKE answer for dry runs. Not a real label: A1-A3 "no", B1 "yes" quoting
    the first words of the decision text shown (so the evidence check has something verbatim
    to find), B2 and B3 "no". ``notes`` says MOCK."""
    body = req.user_text.split("## Decision text", 1)[-1]
    body = _PASSAGE_HDR.sub("", body).strip()
    quote = " ".join(body.split()[:12]) or "MOCK"
    return {
        "excluded": False, "derivative": False,
        "answers": {"a_fabricated": "no", "a_misrepresented": "no", "a_false_quote": "no",
                    "b_duty": "yes", "b_read": "no", "b_quote": "no"},
        "evidence": {q: (quote if q == "b_duty" else "") for q in QUESTIONS},
        "notes": "MOCK OUTPUT - not a real label", "flag_for_discussion": False,
    }
