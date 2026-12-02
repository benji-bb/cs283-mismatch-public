"""Shared data contracts for every pipeline stage.

Every builder imports from here instead of re-declaring names. If a contract has
to change, change it here (and its tests) first, then update the callers.

Contents
--------
1. Codebook vocabularies (Variable A categories, Variable B levels, other enums).
2. Derived quantities (max Variable B, mismatch indicators) used by agreement,
   reconciliation, LLM comparison and analysis alike.
3. File formats:
   - frame columns              data/interim/frame.parquet
   - text-quality columns       data/interim/text_quality.csv
   - passage JSON               data/interim/passages/<decision_id>.json
   - sample CSV columns         data/samples/<set>.csv
   - coding record (JSONL)      coding/local/<coder>/<set>.jsonl and coding/submissions/
   - gold label columns         data/processed/gold_<set>.parquet
   - LLM output record (JSONL)  llm_runs/<run_id>/outputs.jsonl
4. Validation helpers that return a list of problems (empty list = valid).

Decisions referenced: D-013 (item mapping), D-010 (gold Variable A comes only
from the overrule rule), D-016 (kappa gate), D-017 (strata).
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Mapping, TypedDict

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# 1. Codebook vocabularies
# ---------------------------------------------------------------------------

#: The three error categories that drive the mismatch definition, in fixed order.
CORE_CATEGORIES: tuple[str, ...] = ("fabricated", "misrepresented", "false_quote")

#: All Variable A options a coder can select (multi-select).
VARIABLE_A_OPTIONS: tuple[str, ...] = CORE_CATEGORIES + ("other", "cannot_determine")

#: Variable B checks a court can prescribe (multi-select), in increasing order of demand.
VARIABLE_B_CHECKS: tuple[str, ...] = ("existence", "citation", "support", "quotation")

#: Ordered levels for the derived maximum. ``none_stated`` is the lowest level.
VARIABLE_B_LEVELS: tuple[str, ...] = ("none_stated",) + VARIABLE_B_CHECKS
B_LEVEL_RANK: dict[str, int] = {lvl: i for i, lvl in enumerate(VARIABLE_B_LEVELS)}

#: Max-B levels that make a decision a mismatch when A has misrepresented/false_quote.
MISMATCH_B_LEVELS: frozenset[str] = frozenset({"existence", "citation"})

EXPLICITNESS: tuple[str, ...] = ("explicit", "inferred")
IMPOSED_OR_MENTIONED: tuple[str, ...] = ("imposed", "mentioned")
DUTY_SOURCES: tuple[str, ...] = ("quoted_rule", "judge_words")  # multi-select
SANCTION_TYPES: tuple[str, ...] = (
    "none",
    "warning_admonishment",
    "monetary",
    "fee_award",
    "referral_to_bar",
    "striking_filing",
    "dismissal",
    "other",
)  # multi-select
CONFIDENCE_LEVELS: tuple[str, ...] = ("low", "medium", "high")
CHARLOTIN_JUDGMENTS: tuple[str, ...] = ("accept", "reject")

#: Coding forms (D-041). ``full_v0`` is the original form (the v0-v1 coding manual, removed in D-044). ``simple_v1``
#: is the 7-question form of docs/rulebook.md. A simple-form record still fills the
#: usual variable_a / variable_b / other fields, so every downstream stage reads it
#: unchanged; it is marked with ``other.form == "simple_v1"`` and also stores the raw
#: answers in ``other.answers``.
FORM_FULL = "full_v0"
FORM_SIMPLE = "simple_v1"
CODING_FORMS: tuple[str, ...] = (FORM_FULL, FORM_SIMPLE)

#: The six yes/no questions of the simple form (rulebook A1-A3, B1-B3).
SIMPLE_A_QUESTIONS: dict[str, str] = {"a_fabricated": "fabricated", "a_misrepresented": "misrepresented",
                                      "a_false_quote": "false_quote"}
SIMPLE_B_QUESTIONS: tuple[str, ...] = ("b_duty", "b_read", "b_quote")
SIMPLE_ANSWERS: tuple[str, ...] = ("yes", "no")

#: Three-level Variable B scale used by the mismatch measure and, from D-041, by the
#: Variable B gate: none / check (existence or citation) / read_or_quote (support or quotation).
B3_LEVELS: tuple[str, ...] = ("none", "check", "read_or_quote")
_B3_OF: dict[str, str] = {"none_stated": "none", "existence": "check", "citation": "check",
                          "support": "read_or_quote", "quotation": "read_or_quote"}
#: ``agreement.b_gate_scale`` values: the original 5-level max (D-016) or the 3-level scale (D-041).
B_GATE_SCALES: tuple[str, ...] = ("max_level", "three_level")


def b_level_3(max_b: str) -> str:
    """Collapse a Variable B maximum to the 3-level scale (D-041). Unknown values raise."""
    if max_b not in _B3_OF:
        raise ValueError(f"unknown Variable B level: {max_b!r}")
    return _B3_OF[max_b]

#: Sample sets known to the app and scripts. Top-up batches drawn for the
#: validation set (D-011c) are named ``validation_topup<k>`` (k = 1, 2, ...);
#: use :func:`is_known_set` rather than membership in SAMPLE_SETS. ``validation30`` is a
#: stratified subsample of validation50 (D-038); validation50 is kept because the sampling
#: code draws it, but it is never coded or gated. D-042: gate and gold on validation30
#: (+ top-ups); pilot20 is calibration only.
SAMPLE_SETS: tuple[str, ...] = ("practice", "pilot20", "validation50", "validation30", "flagged_review")


def is_known_set(name: str) -> bool:
    """True for a fixed sample set or a validation top-up batch (``validation_topup<k>``)."""
    import re

    return name in SAMPLE_SETS or re.fullmatch(r"validation_topup[1-9][0-9]*", name) is not None

#: Coding steps. ``blind`` = Step 1; ``reveal`` = Step 2 (Charlotin judgments);
#: ``amend`` = a Step-1 change after reveal (requires a reason; never overwrites).
CodingStep = Literal["blind", "reveal", "amend"]
CODING_STEPS: tuple[str, ...] = ("blind", "reveal", "amend")

# ---------------------------------------------------------------------------
# 2. Derived quantities
# ---------------------------------------------------------------------------


def max_b_level(checks: Iterable[str]) -> str:
    """Return the most demanding prescribed check, or ``"none_stated"``.

    ``checks`` is the multi-select set of Variable B checks. An empty set, or a set
    containing only ``"none_stated"``, gives ``"none_stated"``. Unknown values raise
    ``ValueError`` so typos never pass silently.
    """
    best = "none_stated"
    for c in checks:
        if c not in B_LEVEL_RANK:
            raise ValueError(f"unknown Variable B check: {c!r}")
        if B_LEVEL_RANK[c] > B_LEVEL_RANK[best]:
            best = c
    return best


def states_duty(max_b: str) -> bool:
    """True if the court stated a verification duty (max B is not ``none_stated``)."""
    return max_b != "none_stated"


def effective_max_b(
    checks: Iterable[str], imposed_or_mentioned: str | None, mentioned_counts_as_duty: bool = False
) -> str:
    """Max B after the mentioned-only rule (D-021d, D-028d).

    When the court only *mentioned* the duty and ``mentioned_counts_as_duty`` is False
    (the configured default, ``analysis.mentioned_counts_as_duty``), the decision is
    treated as stating no duty and ``"none_stated"`` is returned. Otherwise this is
    ``max_b_level(checks)``. Use it wherever ``states_duty`` or ``is_mismatch`` is
    derived, so agreement, gold and analysis measure the same indicator.
    """
    raw = max_b_level(checks)
    if raw != "none_stated" and imposed_or_mentioned == "mentioned" and not mentioned_counts_as_duty:
        return "none_stated"
    return raw


def has_support_error(categories: Iterable[str]) -> bool:
    """True if Variable A includes ``misrepresented`` or ``false_quote``."""
    cats = set(categories)
    return "misrepresented" in cats or "false_quote" in cats


def is_mismatch(categories: Iterable[str], max_b: str) -> bool | None:
    """Main mismatch definition (proposal; spec section 4).

    Returns ``None`` when max B is ``none_stated`` (such decisions are outside the
    main analysis), otherwise True iff A includes misrepresented or false_quote and
    max B is existence or citation.
    """
    if not states_duty(max_b):
        return None
    return has_support_error(categories) and max_b in MISMATCH_B_LEVELS


def is_mismatch_catch_matrix(categories: Iterable[str], checks: Iterable[str]) -> bool | None:
    """Stretch robustness definition: mismatch unless every core error is caught.

    fabricated <- existence or any higher check; misrepresented <- support;
    false_quote <- quotation. Returns ``None`` when no check is stated.
    """
    chk = {c for c in checks if c != "none_stated"}
    if not chk:
        return None
    cats = set(categories)
    caught = {
        "fabricated": bool(chk & set(VARIABLE_B_CHECKS)),
        "misrepresented": "support" in chk,
        "false_quote": "quotation" in chk,
    }
    return any(not caught[c] for c in CORE_CATEGORIES if c in cats)


# ---------------------------------------------------------------------------
# 3. File formats
# ---------------------------------------------------------------------------

#: Columns every consumer may rely on in data/interim/frame.parquet (one row per
#: Charlotin decision in the US-lawyer frame; extra columns are allowed).
FRAME_COLUMNS: tuple[str, ...] = (
    "decision_id",          # str, Charlotin case_id; stable key everywhere
    "case_name",
    "court_raw",
    "date",                 # datetime64 (normalised), NaT if invalid
    "year",                 # Int64
    "party_raw",
    "party_mixed",          # bool (D-014)
    "country_mixed",        # bool
    "charlotin_fabricated",     # bool, from item mapping (D-013)
    "charlotin_misrepresented", # bool
    "charlotin_false_quote",    # bool
    "charlotin_other",          # bool
    "items_json",           # JSON list of {"type","subtype","description","raw","category"}
    "alleged",              # Charlotin "Alleged" Yes/No as given
    "source_url",           # absolute URL or empty
    "source_kind",          # charlotin_pdf | external_pdf | external_other | missing
    "court_system",         # federal | state | territorial | tribal | non_judicial | unknown
    "court_level",          # trial | appellate | unknown
    "court_category",       # federal_trial | federal_appellate | state_trial | ... | unknown
    "outcome",
    "monetary_penalty",
    "professional_sanction",
)

#: data/interim/text_quality.csv columns (one row per decision with a fetched file);
#: further columns (quality_reason, source_sha256, ...) may follow these.
TEXT_QUALITY_COLUMNS: tuple[str, ...] = (
    "decision_id", "source_file", "pages", "chars", "chars_per_page", "empty_pages",
    "nondict_token_share", "ocr_used", "quality_flag",  # quality_flag: ok | low | failed
)


class Passage(TypedDict):
    """One merged keyword window. Offsets index into the RAW text file (``text/<id>.txt``)."""

    start: int              # inclusive character offset
    end: int                # exclusive character offset
    text: str               # raw_text[start:end]
    keywords: list[str]     # tagged patterns: "verification:<regex>" or "error:<regex>" (passages.split_tag)


class PassageFile(TypedDict):
    """Content of data/interim/passages/<decision_id>.json."""

    schema_version: str
    decision_id: str
    text_sha256: str        # sha256 of text/<id>.txt the offsets refer to
    window_chars: int
    keywords_config_hash: str
    passages: list[Passage]


#: Columns of data/samples/<set>.csv (practice, pilot20, validation50, validation30, flagged_review).
# Coder-visible sample file data/samples/<set>.csv. It carries no Charlotin-derived
# columns, so a coder who opens it learns nothing before blind Step 1 (D-029a).
SAMPLE_COLUMNS: tuple[str, ...] = (
    "decision_id", "set",
    "order",                # presentation order for coders (int, seeded shuffle)
)

# Sampling metadata, data/samples/<set>_strata.csv. Coders must not open it:
# error_profile and stratum are derived from Charlotin's labels (D-029a).
STRATA_COLUMNS: tuple[str, ...] = (
    "decision_id", "set", "stratum", "year_bucket", "court_system", "error_profile",
    "sampling_weight",      # 1.0 when no oversampling (D-017)
)


class VariableALabel(TypedDict):
    """Step-1 Variable A for one decision."""

    categories: list[str]               # subset of VARIABLE_A_OPTIONS; non-empty
    evidence: dict[str, str]            # category -> pasted supporting sentence (required per core category and 'other')
    other_description: str              # required if 'other' selected, else ""


class VariableBLabel(TypedDict):
    """Step-1 Variable B for one decision."""

    checks: list[str]                   # subset of VARIABLE_B_CHECKS, or ["none_stated"]
    max_level: str                      # derived with max_b_level(); stored for convenience
    explicitness: str | None            # EXPLICITNESS; None iff none_stated
    imposed_or_mentioned: str | None    # IMPOSED_OR_MENTIONED; None iff none_stated
    duty_source: list[str]              # subset of DUTY_SOURCES; [] iff none_stated
    evidence: str                       # supporting sentence(s); "" iff none_stated


class OtherFields(TypedDict):
    ai_disclosure_flag: bool
    sanction_type: list[str]            # subset of SANCTION_TYPES, non-empty
    ai_tool_confirmed: str              # "" if not named and confirmed by the court
    coder_confidence: str               # CONFIDENCE_LEVELS
    notes: str
    flag_for_discussion: bool
    multiple_filers_flag: bool          # decision addresses several filers; only the lawyer coded


class CharlotinJudgment(TypedDict):
    """Step-2 judgment for one core category."""

    charlotin_value: bool               # Charlotin's value shown to the coder
    judgment: str                       # CHARLOTIN_JUDGMENTS
    rationale: str                      # required (non-empty) when judgment == "reject"


class CodingRecord(TypedDict, total=False):
    """One line of coding/local/<coder>/<set>.jsonl (append-only; every save is a new line).

    The latest record per (decision_id, step) is current. A ``blind`` record holds
    Step 1. A ``reveal`` record holds Step 2 and may only exist after a complete
    ``blind`` record. An ``amend`` record holds a full replacement Step 1 plus
    ``amend_reason`` and ``supersedes``; the original blind record is never removed,
    and agreement statistics always use the latest ``blind`` record (pre-reveal).
    """

    schema_version: str
    record_id: str                      # uuid4 hex
    coder_id: str                       # from config project.coders
    set: str                            # SAMPLE_SETS
    decision_id: str
    step: str                           # CODING_STEPS
    saved_at: str                       # ISO-8601 UTC
    complete: bool                      # all required fields for this step present
    seconds_spent: float                # time on this decision since last save (timer)
    app_version: str
    codebook_version: str               # e.g. "v0"
    # Step 1 ("blind" and "amend")
    variable_a: VariableALabel
    variable_b: VariableBLabel
    other: OtherFields
    # Step 2 ("reveal")
    charlotin: dict[str, CharlotinJudgment]   # keys = CORE_CATEGORIES
    # "amend" only
    amend_reason: str
    supersedes: str                     # record_id of the record being amended
    # optional
    skipped: bool


#: Columns of data/processed/gold_<set>.parquet (one row per decision).
GOLD_COLUMNS: tuple[str, ...] = (
    "decision_id", "set",
    # Final Variable A per core category (D-010: set ONLY by the overrule rule)
    "a_fabricated", "a_misrepresented", "a_false_quote",
    "a_other",              # bool, resolved by discussion
    "a_cannot_determine",   # bool, resolved by discussion
    # Final Variable B (resolved by discussion of Step-1 disagreements)
    "b_checks",             # JSON list
    "b_max_level",
    "b_explicitness", "b_imposed_or_mentioned", "b_duty_source",  # duty_source JSON list
    "sanction_type",        # JSON list
    "ai_disclosure_flag", "ai_tool_confirmed",
    # Derived
    "states_duty", "mismatch",              # mismatch nullable (None when none_stated)
    "restricted_eligible",                  # has_support_error(final A)
    "resolution_source",    # "agreement" | "discussion" (Variable B/other fields) | "a_only" (flagged_review: A only, B empty)
    # Notes tags (D-036): True if EITHER coder's blind Step-1 notes carry the tag
    "derivative_decision",  # [derivative_decision]: later ruling about an earlier AI sanction (rulebook S2)
    "duty_implied_only",    # [duty_implied_only]: errors found, B1 = No (rulebook B1)
    # D-045: True only if BOTH coders answered S1 = Yes ([not_a_decision]); dropped from the analysis
    "not_a_decision",
)

#: Columns of results/override_log.csv (one row per decision x core category).
OVERRIDE_LOG_COLUMNS: tuple[str, ...] = (
    "decision_id", "set", "category", "charlotin_value",
    "coder1_id", "coder1_judgment", "coder1_rationale",
    "coder2_id", "coder2_judgment", "coder2_rationale",
    "n_reject", "final_value", "overruled",
    "supporting_sentence",
)


class LLMLabelOutput(TypedDict, total=False):
    """One line of llm_runs/<run_id>/outputs.jsonl.

    ``labels`` is the Step-1 payload the coding app would save for the same answers
    (:func:`simple_step1`, then ``coding_store.normalize_step1``; D-044), so the same
    agreement code compares LLM vs gold. ``answer`` holds the model's raw JSON answer to
    the rulebook questions. Every pasted sentence must be verbatim from the decision text;
    scripts/11 records the check result.
    """

    schema_version: str
    run_id: str
    decision_id: str
    model: str
    prompt_sha256: str
    rulebook_sha256: str                # sha256 of docs/rulebook.md as frozen for the run (D-044)
    input_mode: str                     # "passages" | "opening_excerpt" | "fulltext"
    labels: dict[str, Any]              # {"variable_a":..., "variable_b":..., "other":...}; other.form == simple_v1
    answer: dict[str, Any]              # raw model answer: excluded, derivative, answers, evidence, notes, flag
    valid_json: bool
    attempt: int                        # 1 label, 2 JSON retry, 3 evidence requeue, 4 requeue JSON retry
    evidence_check: dict[str, str]      # label path -> "exact" | "fuzzy" | "not_found" | "ellipsis" | "too_short" | "unresolved"
    status: str                         # "ok" | "invalid" | "api_error" | "refused" | "no_text"
    usage: dict[str, int]               # input/cached/cache_write/output tokens
    created_at: str


#: Columns of results/llm_spend.csv (running ledger).
LLM_SPEND_COLUMNS: tuple[str, ...] = (
    "run_id", "step", "model", "calls", "input_tokens", "cached_input_tokens",
    "cache_write_tokens", "output_tokens", "estimated_cost_usd",
    "cumulative_cost_usd", "approved_budget_usd", "timestamp",
)

# ---------------------------------------------------------------------------
# 4. Validation helpers
# ---------------------------------------------------------------------------


def _subset(values: Iterable[str], allowed: Iterable[str]) -> list[str]:
    allowed_set = set(allowed)
    return [v for v in values if v not in allowed_set]


def validate_step1(rec: Mapping[str, Any]) -> list[str]:
    """Return problems with the Step-1 fields of a coding record or LLM label set.

    Accepts any mapping with ``variable_a``, ``variable_b`` and ``other`` keys.
    Records made with the simple form (``other.form == "simple_v1"``) are checked by
    :func:`validate_simple_step1` instead.
    """
    if (rec.get("other") or {}).get("form") == FORM_SIMPLE:
        return validate_simple_step1(rec)
    problems: list[str] = []
    a = rec.get("variable_a") or {}
    b = rec.get("variable_b") or {}
    o = rec.get("other") or {}

    cats = list(a.get("categories") or [])
    if not cats:
        problems.append("variable_a.categories is empty")
    bad = _subset(cats, VARIABLE_A_OPTIONS)
    if bad:
        problems.append(f"variable_a.categories has unknown values {bad}")
    if "cannot_determine" in cats and len(cats) > 1:
        problems.append("cannot_determine must be the only Variable A category")
    ev = a.get("evidence") or {}
    for c in cats:
        if c in CORE_CATEGORIES + ("other",) and not str(ev.get(c, "")).strip():
            problems.append(f"variable_a.evidence missing for {c}")
    if "other" in cats and not str(a.get("other_description", "")).strip():
        problems.append("variable_a.other_description required when 'other' selected")

    checks = list(b.get("checks") or [])
    if not checks:
        problems.append("variable_b.checks is empty (use ['none_stated'])")
    if "none_stated" in checks and len(checks) > 1:
        problems.append("none_stated cannot be combined with other checks")
    bad = _subset(checks, VARIABLE_B_LEVELS)
    if bad:
        problems.append(f"variable_b.checks has unknown values {bad}")
    else:
        mx = max_b_level(checks)
        if b.get("max_level") not in (None, mx):
            problems.append(f"variable_b.max_level {b.get('max_level')!r} != derived {mx!r}")
        if states_duty(mx):
            if b.get("explicitness") not in EXPLICITNESS:
                problems.append("variable_b.explicitness required")
            if b.get("imposed_or_mentioned") not in IMPOSED_OR_MENTIONED:
                problems.append("variable_b.imposed_or_mentioned required")
            ds = list(b.get("duty_source") or [])
            if not ds or _subset(ds, DUTY_SOURCES):
                problems.append("variable_b.duty_source required (quoted_rule and/or judge_words)")
            if not str(b.get("evidence", "")).strip():
                problems.append("variable_b.evidence required")

    st = list(o.get("sanction_type") or [])
    if not st or _subset(st, SANCTION_TYPES):
        problems.append("other.sanction_type required (values from SANCTION_TYPES)")
    if o.get("coder_confidence") not in CONFIDENCE_LEVELS:
        problems.append("other.coder_confidence required")
    if not isinstance(o.get("ai_disclosure_flag"), bool):
        problems.append("other.ai_disclosure_flag must be true/false")
    return problems


def simple_answers_to_labels(answers: Mapping[str, Any], excluded: bool) -> tuple[list[str], list[str]]:
    """Variable A categories and Variable B checks implied by simple-form answers (D-041).

    * Excluded (rulebook S1): ``["cannot_determine"]`` and ``["none_stated"]``.
    * A: every core category answered "yes"; none -> ``["cannot_determine"]`` (no error found).
    * B: B1 "no" (or unanswered) -> ``["none_stated"]``. B1 "yes" -> ``["existence"]`` (the
      "check" level: existence or citation, not distinguished in this form), plus
      ``"support"`` if B2 is "yes" and ``"quotation"`` if B3 is "yes".
    """
    if excluded:
        return ["cannot_determine"], ["none_stated"]
    cats = [c for q, c in SIMPLE_A_QUESTIONS.items() if answers.get(q) == "yes"] or ["cannot_determine"]
    if answers.get("b_duty") != "yes":
        return cats, ["none_stated"]
    checks = ["existence"]
    if answers.get("b_read") == "yes":
        checks.append("support")
    if answers.get("b_quote") == "yes":
        checks.append("quotation")
    return cats, checks


def validate_simple_step1(rec: Mapping[str, Any]) -> list[str]:
    """Problems with a simple-form Step 1 (rulebook; D-041). Empty list = complete.

    Every question must be answered (B2 and B3 only when B1 is "yes"), every "yes" needs
    its pasted sentence, and the stored categories/checks must match the answers.
    An excluded decision needs nothing else.
    """
    problems: list[str] = []
    a = rec.get("variable_a") or {}
    b = rec.get("variable_b") or {}
    o = rec.get("other") or {}
    ans = o.get("answers") or {}
    excluded = bool(o.get("excluded", False))
    if not excluded:
        for q in SIMPLE_A_QUESTIONS:
            if ans.get(q) not in SIMPLE_ANSWERS:
                problems.append(f"answer required: {q}")
        if ans.get("b_duty") not in SIMPLE_ANSWERS:
            problems.append("answer required: b_duty")
        elif ans.get("b_duty") == "yes":
            for q in ("b_read", "b_quote"):
                if ans.get(q) not in SIMPLE_ANSWERS:
                    problems.append(f"answer required: {q}")
        ev_a = a.get("evidence") or {}
        for q, c in SIMPLE_A_QUESTIONS.items():
            if ans.get(q) == "yes" and not str(ev_a.get(c, "")).strip():
                problems.append(f"variable_a.evidence missing for {c}")
        parts = b.get("evidence_parts") or {}
        for q in SIMPLE_B_QUESTIONS:
            if ans.get("b_duty") == "yes" and ans.get(q) == "yes" and not str(parts.get(q, "")).strip():
                problems.append(f"evidence required: {q}")
    cats, checks = simple_answers_to_labels(ans, excluded)
    if list(a.get("categories") or []) != cats:
        problems.append(f"variable_a.categories {a.get('categories')!r} do not match the answers {cats!r}")
    if list(b.get("checks") or []) != checks:
        problems.append(f"variable_b.checks {b.get('checks')!r} do not match the answers {checks!r}")
    return problems


#: Tags written at the start of a simple-form record's Notes, so reconcile.notes_tags and the
#: analysis find them as they did with the full form (D-036, D-041). Rulebook section C.
SIMPLE_AUTO_TAGS: tuple[str, ...] = ("[not_a_decision]", "[derivative_decision]", "[duty_implied_only]")
SIMPLE_AUTO_TAG_RE = re.compile(r"^(?:\s*\[(?:not_a_decision|derivative_decision|duty_implied_only)\])+\s*",
                                re.IGNORECASE)


def strip_auto_tags(notes: Any) -> str:
    """Notes without the leading auto tags (so saving twice never duplicates them)."""
    return SIMPLE_AUTO_TAG_RE.sub("", str(notes or ""), count=1)


def simple_step1(*, excluded: bool, derivative: bool, answers: Mapping[str, Any],
                 evidence: Mapping[str, Any], notes: Any = "", flag_for_discussion: bool = False) -> dict[str, Any]:
    """The Step-1 payload for simple-form answers (rulebook; D-041, D-044).

    The one conversion used by both the coding app (``coding_helpers.simple_form_to_step1``)
    and the LLM labeller, so a human and an LLM giving the same answers produce the same
    record. Stores the result as the app saves it (before ``coding_store.normalize_step1``).

    * ``answers``: question id (``a_fabricated`` ... ``b_quote``) -> "yes" / "no"; anything
      else counts as unanswered. Ignored when ``excluded``; ``b_read`` / ``b_quote`` are
      dropped unless ``b_duty`` is "yes".
    * ``evidence``: question id -> pasted sentence. Kept only for "yes" answers:
      ``variable_a.evidence.<category>`` for A1-A3 and ``variable_b.evidence_parts.<question>``
      for B1-B3 (``variable_b.evidence`` joins the parts).
    * Labels follow mechanically from :func:`simple_answers_to_labels`. Fields the form does
      not ask are stored empty (sanction, disclosure, tool, confidence, explicitness, duty
      source); a stated duty is ``imposed``, because B1 counts only duties applied to this
      lawyer. Notes start with the auto tags ``[not_a_decision]``, ``[derivative_decision]``
      and ``[duty_implied_only]`` (rulebook section C).
    """
    excluded = bool(excluded)
    ans = {} if excluded else {q: answers.get(q) for q in tuple(SIMPLE_A_QUESTIONS) + SIMPLE_B_QUESTIONS
                               if answers.get(q) in SIMPLE_ANSWERS}
    if ans.get("b_duty") != "yes":
        ans.pop("b_read", None)
        ans.pop("b_quote", None)
    cats, checks = simple_answers_to_labels(ans, excluded)
    ev_a = {c: str(evidence.get(q) or "") for q, c in SIMPLE_A_QUESTIONS.items() if ans.get(q) == "yes"}
    duty = ans.get("b_duty") == "yes"
    parts = {q: str(evidence.get(q) or "") for q in SIMPLE_B_QUESTIONS if duty and ans.get(q) == "yes"}
    tags = []
    if excluded:
        tags.append("[not_a_decision]")
    if derivative and not excluded:
        tags.append("[derivative_decision]")
    if not excluded and ans.get("b_duty") == "no" and cats != ["cannot_determine"]:
        tags.append("[duty_implied_only]")
    user_notes = strip_auto_tags(notes).strip()
    return {
        "variable_a": {"categories": cats, "evidence": ev_a, "other_description": ""},
        "variable_b": {
            "checks": checks,
            "max_level": max_b_level(checks),
            "explicitness": None,
            "imposed_or_mentioned": "imposed" if duty else None,
            "duty_source": [],
            "evidence": "\n\n".join(v for v in parts.values() if v.strip()),
            "evidence_parts": parts,
        },
        "other": {
            "form": FORM_SIMPLE,
            "answers": ans,
            "excluded": excluded,
            "derivative": bool(derivative) and not excluded,
            "ai_disclosure_flag": None,
            "sanction_type": [],
            "ai_tool_confirmed": "",
            "coder_confidence": None,
            "notes": " ".join(tags + ([user_notes] if user_notes else [])),
            "flag_for_discussion": bool(flag_for_discussion),
            "multiple_filers_flag": False,
        },
    }


def validate_step2(rec: Mapping[str, Any]) -> list[str]:
    """Return problems with the Step-2 Charlotin judgments of a coding record."""
    problems: list[str] = []
    ch = rec.get("charlotin") or {}
    for c in CORE_CATEGORIES:
        j = ch.get(c)
        if not j:
            problems.append(f"charlotin judgment missing for {c}")
            continue
        if j.get("judgment") not in CHARLOTIN_JUDGMENTS:
            problems.append(f"charlotin.{c}.judgment must be accept/reject")
        if j.get("judgment") == "reject" and not str(j.get("rationale", "")).strip():
            problems.append(f"charlotin.{c}.rationale required for reject")
    return problems


def overrule(charlotin_value: bool, judgment_1: str, judgment_2: str) -> bool:
    """Final Variable A value for one category (instructor comment I-3; spec section 4).

    Charlotin's value is kept unless BOTH coders reject it, in which case it flips.
    """
    for j in (judgment_1, judgment_2):
        if j not in CHARLOTIN_JUDGMENTS:
            raise ValueError(f"unknown judgment: {j!r}")
    if judgment_1 == "reject" and judgment_2 == "reject":
        return not charlotin_value
    return charlotin_value
