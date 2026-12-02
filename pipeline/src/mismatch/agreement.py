"""Inter-annotator agreement (spec section 6.1) and reusable label comparison.

Two layers:

1. **Statistics** (pure functions on two equal-length label sequences):
   :func:`cohen_kappa` (unweighted / linear / quadratic), :func:`pabak`,
   :func:`prevalence`, :func:`raw_agreement`, :func:`confusion_table`, and the
   decision-level bootstrap :func:`bootstrap_ci`. Our kappa is cross-checked against
   ``sklearn.metrics.cohen_kappa_score`` in the tests; we keep our own version because
   sklearn warns or returns NaN inconsistently when a category is constant, and we need
   an explicit "undefined" result plus a fast resampling path.

2. **Label tables** (one row per decision) and :func:`compare_labels`, which computes
   every metric of spec 6.1 plus the gate table (D-016) for any two label tables:
   coder vs coder (scripts/08) or LLM vs gold (scripts/12).

Label table format (``LABEL_TABLE_COLUMNS``)
-------------------------------------------
One row per decision, built from Step-1 fields with :func:`step1_to_row`,
:func:`records_to_table` (coding records) or :func:`llm_outputs_to_table` (LLM outputs).
The reconciled gold parquet (``schemas.GOLD_COLUMNS``) already has these columns and
can be passed directly.

=========================  ===================================================
column                     type / values
=========================  ===================================================
decision_id                str (key)
a_fabricated               bool
a_misrepresented           bool
a_false_quote              bool
a_other                    bool
a_cannot_determine         bool
b_checks                   list[str] or JSON list string; subset of
                           VARIABLE_B_CHECKS, or ["none_stated"]
b_max_level                str in VARIABLE_B_LEVELS (recomputed from b_checks
                           if missing)
b_explicitness             "explicit" | "inferred" | None (None iff none_stated)
b_imposed_or_mentioned     "imposed" | "mentioned" | None
b_duty_source              list[str] / JSON list (subset of DUTY_SOURCES)
sanction_type              list[str] / JSON list (subset of SANCTION_TYPES)
ai_disclosure_flag         bool
ai_tool_confirmed          str ("" if none)
=========================  ===================================================

Derived columns are always recomputed from the columns above with the functions in
:mod:`mismatch.schemas`:

* ``b_effective_max_level``: :func:`schemas.effective_max_b` (a duty that is only
  *mentioned* counts as ``none_stated`` unless ``mentioned_counts_as_duty``; D-021d,
  D-028d; config ``analysis.mentioned_counts_as_duty``, default False).
* ``states_duty`` and ``mismatch``: from the EFFECTIVE max B, so agreement, gold and
  analysis measure the same indicator (D-028d).
* ``states_duty_raw`` and ``mismatch_raw``: from the raw coded max B (secondary only).
* ``support_error``: :func:`schemas.has_support_error`.

``b_max_level`` stays the raw coded maximum: the Variable B gate statistic measures
what the coders coded.
Optional evidence columns (``a_evidence_<category>``, ``a_other_description``,
``b_evidence``, ``notes``) are carried into ``disagreements.csv`` when present.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mismatch import schemas as S

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

A_COLS: tuple[str, ...] = tuple(f"a_{c}" for c in S.VARIABLE_A_OPTIONS)
CORE_A_COLS: tuple[str, ...] = tuple(f"a_{c}" for c in S.CORE_CATEGORIES)
LIST_COLS: tuple[str, ...] = ("b_checks", "b_duty_source", "sanction_type")

LABEL_TABLE_COLUMNS: tuple[str, ...] = (
    "decision_id",
    *A_COLS,
    "b_checks", "b_max_level", "b_explicitness", "b_imposed_or_mentioned", "b_duty_source",
    "sanction_type", "ai_disclosure_flag", "ai_tool_confirmed",
)
DERIVED_COLUMNS: tuple[str, ...] = (
    "b_effective_max_level", "states_duty", "mismatch", "states_duty_raw", "mismatch_raw", "support_error",
)
EVIDENCE_COLUMNS: tuple[str, ...] = (
    *(f"a_evidence_{c}" for c in S.CORE_CATEGORIES + ("other",)),
    "a_other_description", "b_evidence", "notes",
)

#: Fields where a human-human disagreement must be resolved by discussion before
#: scripts/09 builds the gold set (D-010: core Variable A is NOT among them).
RESOLVABLE_FIELDS: tuple[str, ...] = (
    "a_other", "a_cannot_determine",
    "b_checks", "b_explicitness", "b_imposed_or_mentioned", "b_duty_source",
    "sanction_type", "ai_disclosure_flag", "ai_tool_confirmed",
)
#: Fields listed in disagreements.csv for information/review only (gold value comes
#: from the overrule rule, D-010; D-016 asks for review of rare-category disagreements).
INFORMATIONAL_FIELDS: tuple[str, ...] = CORE_A_COLS

DISAGREEMENT_COLUMNS: tuple[str, ...] = (
    "decision_id", "field", "reason", "resolution_required",
    "coder1_id", "coder1_value", "coder1_evidence",
    "coder2_id", "coder2_value", "coder2_evidence",
    "amendments", "resolution", "resolution_rationale",
)

#: Token coders write in ``resolution`` to mean "empty / not applicable".
NA_TOKEN = "NA"

#: Share of bootstrap resamples with an undefined statistic above which the gate table
#: and report add a note (the CI then rests on the defined resamples only).
BOOT_UNDEFINED_NOTE_SHARE = 0.05

#: D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
#: ``--set validation30`` always means validation30 plus every ``validation_topup<k>``
#: that exists (D-011c); the outputs keep the name ``validation30``.
GATE_BASE_SET = "validation30"
TOPUP_PREFIX = "validation_topup"
#: D-011c top-up rule: fewer than this many decisions where both coders state a duty -> top-up.
TOPUP_MIN_DUTY_STATED = 25


def mentioned_counts_as_duty_from_config(cfg: Mapping[str, Any] | None) -> bool:
    """``analysis.mentioned_counts_as_duty`` (default False: mentioned-only duty = none_stated)."""
    return bool(((cfg or {}).get("analysis", {}) or {}).get("mentioned_counts_as_duty", False))


class LabelSetMismatch(ValueError):
    """The two label tables do not cover the same decision IDs."""


class SubmissionError(ValueError):
    """A submission file is missing, corrupted, incomplete or inconsistent."""


@dataclass
class GateConfig:
    """Gate thresholds (D-016). Read from ``config.yaml`` ``agreement:``."""

    kappa_threshold: float = 0.7
    pabak_threshold: float = 0.7
    rare_prevalence_threshold: float = 0.10
    #: "positive" = share of positive labels (D-016 as written);
    #: "minority" = min(p, 1-p), which also treats near-universal categories as rare.
    prevalence_definition: str = "positive"
    #: Which Variable B statistic is gated (D-041): "max_level" = the 5-level maximum
    #: (D-016, the default); "three_level" = none / check / read_or_quote, the scale the
    #: mismatch measure uses. The other one is still computed and reported.
    b_gate_scale: str = "max_level"

    def __post_init__(self) -> None:
        if self.b_gate_scale not in S.B_GATE_SCALES:
            raise ValueError(f"agreement.b_gate_scale must be one of {S.B_GATE_SCALES}, not {self.b_gate_scale!r}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "GateConfig":
        a = (cfg or {}).get("agreement", {}) or {}
        return cls(
            kappa_threshold=float(a.get("kappa_threshold", 0.7)),
            pabak_threshold=float(a.get("pabak_threshold", 0.7)),
            rare_prevalence_threshold=float(a.get("rare_prevalence_threshold", 0.10)),
            prevalence_definition=str(a.get("prevalence_definition", "positive")),
            b_gate_scale=str(a.get("b_gate_scale", "max_level")),
        )


# ---------------------------------------------------------------------------
# 1. Statistics
# ---------------------------------------------------------------------------


def _encode(y1: Sequence[Any], y2: Sequence[Any], labels: Sequence[Any] | None) -> tuple[np.ndarray, np.ndarray, list]:
    if len(y1) != len(y2):
        raise ValueError(f"label sequences differ in length: {len(y1)} vs {len(y2)}")
    if labels is None:
        labels = sorted(set(map(_hashable, y1)) | set(map(_hashable, y2)), key=lambda v: (str(type(v)), str(v)))
    labels = list(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    try:
        a = np.array([idx[_hashable(v)] for v in y1], dtype=np.int64)
        b = np.array([idx[_hashable(v)] for v in y2], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"label {exc.args[0]!r} not in labels {labels}") from None
    return a, b, labels


def _hashable(v: Any) -> Any:
    if isinstance(v, (list, tuple, set, frozenset)):
        return json.dumps(sorted(map(str, v)))
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _weight_matrix(k: int, weights: str | None) -> np.ndarray:
    i, j = np.indices((k, k))
    if weights is None:
        return (i != j).astype(float)
    if weights == "linear":
        return np.abs(i - j).astype(float)
    if weights == "quadratic":
        return ((i - j) ** 2).astype(float)
    raise ValueError(f"unknown weights {weights!r}")


def _kappa_codes(a: np.ndarray, b: np.ndarray, k: int, w: np.ndarray) -> float:
    """Kappa from integer codes; NaN when undefined (expected disagreement is zero)."""
    n = a.size
    if n == 0:
        return math.nan
    obs = np.bincount(a * k + b, minlength=k * k).reshape(k, k) / n
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    den = float((w * exp).sum())
    if den <= 1e-12:
        return math.nan
    return 1.0 - float((w * obs).sum()) / den


def cohen_kappa(
    y1: Sequence[Any], y2: Sequence[Any], labels: Sequence[Any] | None = None, weights: str | None = None
) -> float:
    """Cohen's kappa for two raters; ``NaN`` when undefined.

    ``weights``: None (unweighted), ``"linear"`` or ``"quadratic"``. For weighted kappa
    pass ``labels`` in their ordinal order (e.g. ``schemas.VARIABLE_B_LEVELS``).
    Kappa is undefined (NaN) when the expected disagreement is zero, i.e. both raters
    used one and the same category for every item (or there are no items).
    """
    a, b, labs = _encode(y1, y2, labels)
    if weights is not None and labels is None:
        raise ValueError("weighted kappa needs labels in ordinal order")
    k = max(len(labs), 1)
    return _kappa_codes(a, b, k, _weight_matrix(k, weights))


def raw_agreement(y1: Sequence[Any], y2: Sequence[Any]) -> float:
    """Share of items on which the two raters gave the same label (NaN if no items)."""
    a, b, _ = _encode(y1, y2, None)
    return float((a == b).mean()) if a.size else math.nan


def pabak(y1: Sequence[Any], y2: Sequence[Any], k: int = 2) -> float:
    """Prevalence- and bias-adjusted kappa (Byrt, Bishop & Carlin 1993): (k*p_o - 1)/(k - 1).

    For binary labels (k = 2) this is 2*p_o - 1.
    """
    po = raw_agreement(y1, y2)
    return (k * po - 1.0) / (k - 1.0) if not math.isnan(po) else math.nan


def prevalence(y1: Sequence[bool], y2: Sequence[bool]) -> float:
    """Share of positive labels across both raters (mean of the two positive rates)."""
    a = np.asarray(y1, dtype=bool)
    b = np.asarray(y2, dtype=bool)
    if a.size == 0:
        return math.nan
    return float((a.sum() + b.sum()) / (a.size + b.size))


def confusion_table(
    y1: Sequence[Any], y2: Sequence[Any], labels: Sequence[Any] | None = None,
    name_1: str = "rater1", name_2: str = "rater2",
) -> pd.DataFrame:
    """Confusion matrix as a DataFrame (rows = rater 1, columns = rater 2), with totals."""
    a, b, labs = _encode(y1, y2, labels)
    k = len(labs)
    m = np.bincount(a * k + b, minlength=k * k).reshape(k, k) if k else np.zeros((0, 0), int)
    df = pd.DataFrame(m, index=[str(x) for x in labs], columns=[str(x) for x in labs])
    df["total"] = df.sum(axis=1)
    df.loc["total"] = df.sum(axis=0)
    df.index.name = f"{name_1} \\ {name_2}"
    return df


def bootstrap_ci(
    stats: Mapping[str, Callable[[np.ndarray], float]],
    n: int,
    reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap CIs, resampling decisions (items) with replacement.

    ``stats`` maps a name to a function of an index array (length n, drawn with
    replacement from ``range(n)``) returning a float (NaN allowed). All statistics share
    the same resamples. Replicates where a statistic is NaN (e.g. kappa undefined in
    that resample) are dropped for that statistic and counted in ``n_undefined``.
    Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {k: [] for k in stats}
    if n > 0:
        for _ in range(reps):
            idx = rng.integers(0, n, size=n)
            for name, fn in stats.items():
                out[name].append(fn(idx))
    alpha = (1.0 - level) / 2.0
    res: dict[str, dict[str, float]] = {}
    for name, vals in out.items():
        arr = np.asarray(vals, dtype=float)
        ok = arr[~np.isnan(arr)]
        if ok.size == 0:
            lo = hi = math.nan
        else:
            lo, hi = (float(x) for x in np.quantile(ok, [alpha, 1.0 - alpha]))
        res[name] = {"ci_low": lo, "ci_high": hi, "n_reps": int(reps if n > 0 else 0),
                     "n_undefined": int(arr.size - ok.size)}
    return res


# ---------------------------------------------------------------------------
# 2. Label tables
# ---------------------------------------------------------------------------


def _as_list(v: Any) -> list[str]:
    """Parse a list field given as list/tuple/ndarray, JSON string, ';'-string or None."""
    if v is None:
        return []
    if isinstance(v, float) and math.isnan(v):
        return []
    if isinstance(v, (list, tuple, set, frozenset, np.ndarray)):
        return [str(x) for x in v]
    s = str(v).strip()
    if not s or s.upper() == NA_TOKEN:
        return []
    if s.startswith("["):
        return [str(x) for x in json.loads(s)]
    return [p.strip() for p in s.split(";") if p.strip()]


def _sorted_list(values: Iterable[str], order: Sequence[str]) -> list[str]:
    rank = {v: i for i, v in enumerate(order)}
    vals = list(dict.fromkeys(values))
    unknown = [v for v in vals if v not in rank]
    if unknown:
        raise ValueError(f"unknown values {unknown}; allowed {list(order)}")
    return sorted(vals, key=lambda v: rank[v])


def _none_if_blank(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    return s or None


def step1_to_row(decision_id: str, step1: Mapping[str, Any]) -> dict[str, Any]:
    """Convert Step-1 fields (``variable_a``, ``variable_b``, ``other``) to a label-table row.

    Works for a :class:`schemas.CodingRecord` (blind or amend) and for the ``labels``
    dict of an :class:`schemas.LLMLabelOutput`.
    """
    a = step1.get("variable_a") or {}
    b = step1.get("variable_b") or {}
    o = step1.get("other") or {}
    cats = set(a.get("categories") or [])
    unknown = cats - set(S.VARIABLE_A_OPTIONS)
    if unknown:
        raise ValueError(f"{decision_id}: unknown Variable A categories {sorted(unknown)}")
    checks = [c for c in (b.get("checks") or [])]
    checks = _sorted_list(checks, S.VARIABLE_B_LEVELS) or ["none_stated"]
    if "none_stated" in checks and len(checks) > 1:
        raise ValueError(f"{decision_id}: none_stated combined with other checks")
    ev = a.get("evidence") or {}
    row: dict[str, Any] = {"decision_id": str(decision_id)}
    for c in S.VARIABLE_A_OPTIONS:
        row[f"a_{c}"] = c in cats
    row.update(
        b_checks=checks,
        b_max_level=S.max_b_level(checks),
        b_explicitness=_none_if_blank(b.get("explicitness")),
        b_imposed_or_mentioned=_none_if_blank(b.get("imposed_or_mentioned")),
        b_duty_source=_sorted_list(b.get("duty_source") or [], S.DUTY_SOURCES),
        sanction_type=_sorted_list(o.get("sanction_type") or [], S.SANCTION_TYPES),
        ai_disclosure_flag=bool(o.get("ai_disclosure_flag", False)),
        ai_tool_confirmed=str(o.get("ai_tool_confirmed") or "").strip(),
    )
    for c in S.CORE_CATEGORIES + ("other",):
        row[f"a_evidence_{c}"] = str(ev.get(c, "") or "")
    row["a_other_description"] = str(a.get("other_description", "") or "")
    row["b_evidence"] = str(b.get("evidence", "") or "")
    row["notes"] = str(o.get("notes", "") or "")
    return row


def normalize_label_table(table: pd.DataFrame, mentioned_counts_as_duty: bool = False) -> pd.DataFrame:
    """Validate a label table, normalise list/bool columns and recompute derived columns.

    ``states_duty``/``mismatch`` use the effective max B (:func:`schemas.effective_max_b`
    with ``mentioned_counts_as_duty``); ``states_duty_raw``/``mismatch_raw`` use the raw
    coded max B. Returns a new DataFrame sorted by decision_id. Raises ``ValueError`` on
    missing columns, duplicate decision IDs or unknown vocabulary values.
    """
    missing = [c for c in LABEL_TABLE_COLUMNS if c not in table.columns and c != "b_max_level"]
    if missing:
        raise ValueError(f"label table is missing columns {missing}")
    t = table.copy()
    t["decision_id"] = t["decision_id"].astype(str)
    dup = t["decision_id"][t["decision_id"].duplicated()].tolist()
    if dup:
        raise ValueError(f"duplicate decision IDs in label table: {sorted(set(dup))}")
    for c in A_COLS + ("ai_disclosure_flag",):
        t[c] = t[c].map(_to_bool)
    t["b_checks"] = [(_sorted_list(_as_list(v), S.VARIABLE_B_LEVELS) or ["none_stated"]) for v in t["b_checks"]]
    t["b_duty_source"] = [_sorted_list(_as_list(v), S.DUTY_SOURCES) for v in t["b_duty_source"]]
    t["sanction_type"] = [_sorted_list(_as_list(v), S.SANCTION_TYPES) for v in t["sanction_type"]]
    t["b_max_level"] = [S.max_b_level(v) for v in t["b_checks"]]
    for c in ("b_explicitness", "b_imposed_or_mentioned"):
        t[c] = t[c].map(_none_if_blank).astype(object)
    bad = set(t["b_explicitness"].dropna()) - set(S.EXPLICITNESS)
    bad |= set(t["b_imposed_or_mentioned"].dropna()) - set(S.IMPOSED_OR_MENTIONED)
    if bad:
        raise ValueError(f"unknown explicitness/imposed values {sorted(bad)}")
    t["ai_tool_confirmed"] = t["ai_tool_confirmed"].fillna("").astype(str).str.strip()
    cats = [_categories(r) for r in t[list(A_COLS)].to_dict("records")]
    t["support_error"] = [S.has_support_error(c) for c in cats]
    t["b_effective_max_level"] = [S.effective_max_b(ch, im, mentioned_counts_as_duty)
                                  for ch, im in zip(t["b_checks"], t["b_imposed_or_mentioned"])]
    t["states_duty"] = [S.states_duty(m) for m in t["b_effective_max_level"]]
    t["mismatch"] = pd.Series([S.is_mismatch(c, m) for c, m in zip(cats, t["b_effective_max_level"])], dtype=object).values
    t["states_duty_raw"] = [S.states_duty(m) for m in t["b_max_level"]]
    t["mismatch_raw"] = pd.Series([S.is_mismatch(c, m) for c, m in zip(cats, t["b_max_level"])], dtype=object).values
    for c in EVIDENCE_COLUMNS:
        if c not in t.columns:
            t[c] = ""
        t[c] = t[c].fillna("").astype(str)
    return t.sort_values("decision_id").reset_index(drop=True)


def _to_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        raise ValueError("missing boolean value in label table")
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise ValueError(f"cannot parse boolean {v!r}")


def _categories(row: Mapping[str, Any]) -> list[str]:
    return [c for c in S.VARIABLE_A_OPTIONS if bool(row.get(f"a_{c}"))]


def latest_records(records: Iterable[Mapping[str, Any]], step: str) -> dict[str, Mapping[str, Any]]:
    """Latest record per decision for one step (by ``saved_at``, ties by file order).

    A record marked ``skipped`` is ignored only when it is incomplete (a skipped
    draft); a complete record is always used, even if it carries ``skipped``.
    """
    best: dict[str, tuple[str, int, Mapping[str, Any]]] = {}
    for i, r in enumerate(records):
        if r.get("step") != step or (r.get("skipped") and not r.get("complete", False)):
            continue
        key = (str(r.get("saved_at", "")), i)
        did = str(r["decision_id"])
        if did not in best or key >= best[did][:2]:
            best[did] = (key[0], key[1], r)
    return {d: v[2] for d, v in best.items()}


def records_to_table(records: Iterable[Mapping[str, Any]], step: str = "blind") -> pd.DataFrame:
    """Label table from coding records, using the latest record per decision for ``step``.

    Use ``step="blind"`` for agreement statistics (never ``amend``, spec 6.1).
    """
    latest = latest_records(records, step)
    rows = [step1_to_row(d, r) for d, r in sorted(latest.items())]
    if not rows:
        return pd.DataFrame(columns=list(LABEL_TABLE_COLUMNS) + list(EVIDENCE_COLUMNS))
    return normalize_label_table(pd.DataFrame(rows))


def llm_outputs_to_table(outputs: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Label table from LLM output records (``schemas.LLMLabelOutput``); last record per decision wins."""
    last: dict[str, Mapping[str, Any]] = {}
    for o in outputs:
        if o.get("valid_json", True) and o.get("labels"):
            last[str(o["decision_id"])] = o["labels"]
    rows = [step1_to_row(d, lab) for d, lab in sorted(last.items())]
    return normalize_label_table(pd.DataFrame(rows))


def charlotin_table(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Step-2 table from the latest ``reveal`` record per decision.

    Columns: decision_id, and for each core category ``<cat>_charlotin_value`` (bool),
    ``<cat>_judgment`` ("accept"/"reject"), ``<cat>_rationale``.
    """
    rows = []
    for d, r in sorted(latest_records(records, "reveal").items()):
        ch = r.get("charlotin") or {}
        row: dict[str, Any] = {"decision_id": d}
        for c in S.CORE_CATEGORIES:
            j = ch.get(c) or {}
            jud = j.get("judgment")
            if jud not in S.CHARLOTIN_JUDGMENTS:
                raise SubmissionError(f"{d}: Step-2 judgment for {c} is {jud!r} (need accept/reject)")
            row[f"{c}_charlotin_value"] = bool(j.get("charlotin_value"))
            row[f"{c}_judgment"] = jud
            row[f"{c}_rationale"] = str(j.get("rationale", "") or "")
        rows.append(row)
    cols = ["decision_id"] + [f"{c}_{s}" for c in S.CORE_CATEGORIES for s in ("charlotin_value", "judgment", "rationale")]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# 3. Submissions
# ---------------------------------------------------------------------------


def read_sha256_file(path: Path) -> str:
    """First whitespace-separated token of a ``.sha256`` file (``sha256sum`` format or bare hex)."""
    txt = Path(path).read_text(encoding="utf-8").strip()
    if not txt:
        raise SubmissionError(f"{path} is empty")
    return txt.split()[0].lower()


def load_submission(path: Path | str, verify_hash: bool = True) -> list[dict[str, Any]]:
    """Read a submission JSONL, verifying its ``.sha256`` companion file."""
    p = Path(path)
    if not p.is_file():
        raise SubmissionError(f"submission not found: {p}")
    if verify_hash:
        hp = p.with_name(p.name + ".sha256")
        if not hp.is_file():
            hp = p.with_suffix(".sha256")
        if not hp.is_file():
            raise SubmissionError(f"hash file missing for {p} (expected {p.name}.sha256)")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        expected = read_sha256_file(hp)
        if actual != expected:
            raise SubmissionError(
                f"{p} does not match its hash file {hp.name} (file changed after export?). "
                "Re-export from the coding app."
            )
    recs = []
    with open(p, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SubmissionError(f"{p}:{ln}: invalid JSON ({exc})") from None
    return recs


def submission_path(submissions_dir: Path, coder: str, set_name: str) -> Path:
    return Path(submissions_dir) / f"{coder}_{set_name}.jsonl"


def check_submission(
    records: Sequence[Mapping[str, Any]], coder: str, set_name: str,
    expected_ids: Iterable[str] | None = None, require_reveal: bool = True,
) -> list[str]:
    """Problems with one coder's submission (empty list = OK).

    Checks that every record carries ``coder_id`` == ``coder`` and ``set`` == ``set_name``
    (both required), that every decision has a complete ``blind`` record that
    passes :func:`schemas.validate_step1`, and (if ``require_reveal``) a complete
    ``reveal`` record passing :func:`schemas.validate_step2`. If ``expected_ids`` is
    given (the sample file), the decision set must equal it.
    """
    problems: list[str] = []
    for fld, want in (("coder_id", coder), ("set", set_name)):
        bad = [r for r in records if r.get(fld) != want]
        if bad:
            r0 = bad[0]
            problems.append(f"{coder}: {len(bad)} record(s) have {fld} != {want!r} (missing or different), "
                            f"e.g. record {r0.get('record_id')} has {fld} {r0.get(fld)!r}")
    blind = latest_records(records, "blind")
    reveal = latest_records(records, "reveal")
    ids = {str(r["decision_id"]) for r in records if "decision_id" in r}
    if expected_ids is not None:
        exp = {str(x) for x in expected_ids}
        for d in sorted(exp - set(blind)):
            problems.append(f"{coder}: no Step-1 (blind) record for {d}")
        for d in sorted(ids - exp):
            problems.append(f"{coder}: decision {d} is not in the {set_name} sample")
        ids = exp
    for d in sorted(ids):
        b = blind.get(d)
        if b is None:
            if expected_ids is None:
                problems.append(f"{coder}: no Step-1 (blind) record for {d}")
            continue
        if not b.get("complete", False):
            problems.append(f"{coder}: Step-1 record for {d} is not marked complete")
        for p in S.validate_step1(b):
            problems.append(f"{coder}: {d}: {p}")
        if require_reveal:
            rv = reveal.get(d)
            if rv is None:
                problems.append(f"{coder}: no Step-2 (reveal) record for {d}")
            else:
                for p in S.validate_step2(rv):
                    problems.append(f"{coder}: {d}: {p}")
    return problems


def check_same_ids(ids_1: Iterable[str], ids_2: Iterable[str], name_1: str = "coder1", name_2: str = "coder2") -> list[str]:
    """List decision IDs present for one side but not the other (empty list = identical)."""
    s1, s2 = {str(x) for x in ids_1}, {str(x) for x in ids_2}
    out = [f"{d}: coded by {name_1} but not by {name_2}" for d in sorted(s1 - s2)]
    out += [f"{d}: coded by {name_2} but not by {name_1}" for d in sorted(s2 - s1)]
    return out


# ---------------------------------------------------------------------------
# 4. Comparison of two label tables
# ---------------------------------------------------------------------------


@dataclass
class ComparisonResult:
    """Output of :func:`compare_labels`."""

    metrics: dict[str, Any]
    gate: pd.DataFrame
    confusion: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    n: int = 0


def _fmt(v: Any) -> Any:
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (np.floating,)):
        return None if math.isnan(float(v)) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


class _Collector:
    """Holds per-metric code arrays so all kappas share one bootstrap."""

    def __init__(self, n: int):
        self.n = n
        self.stats: dict[str, Callable[[np.ndarray], float]] = {}

    def add_kappa(self, name: str, a: np.ndarray, b: np.ndarray, k: int, weights: str | None, mask: np.ndarray) -> None:
        w = _weight_matrix(k, weights)
        def fn(idx: np.ndarray, a=a, b=b, k=k, w=w, mask=mask) -> float:
            sel = idx[mask[idx]]
            return _kappa_codes(a[sel], b[sel], k, w)
        self.stats[name] = fn

    def add_pabak(self, name: str, a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> None:
        def fn(idx: np.ndarray, a=a, b=b, mask=mask) -> float:
            sel = idx[mask[idx]]
            return 2.0 * float((a[sel] == b[sel]).mean()) - 1.0 if sel.size else math.nan
        self.stats[name] = fn


def _categorical_block(
    col: _Collector, name: str, v1: Sequence[Any], v2: Sequence[Any], mask: np.ndarray,
    labels: Sequence[Any] | None = None, weighted: bool = False,
) -> dict[str, Any]:
    """Unweighted (and optionally linear-weighted) kappa + raw agreement on masked rows."""
    full1 = [_hashable(x) for x in v1]
    full2 = [_hashable(x) for x in v2]
    labs = list(labels) if labels is not None else sorted(set(full1) | set(full2), key=str)
    a, b, labs = _encode(full1, full2, labs)
    k = max(len(labs), 1)
    sel = np.where(mask)[0]
    kap = _kappa_codes(a[sel], b[sel], k, _weight_matrix(k, None))
    out: dict[str, Any] = {
        "n": int(sel.size),
        "kappa": kap,
        "kappa_defined": not math.isnan(kap),
        "raw_agreement": float((a[sel] == b[sel]).mean()) if sel.size else math.nan,
        "n_disagree": int((a[sel] != b[sel]).sum()),
    }
    col.add_kappa(f"{name}.kappa", a, b, k, None, mask)
    if weighted:
        out["kappa_linear"] = _kappa_codes(a[sel], b[sel], k, _weight_matrix(k, "linear"))
        col.add_kappa(f"{name}.kappa_linear", a, b, k, "linear", mask)
    if not out["kappa_defined"] and sel.size:
        out["warning"] = f"{name}: kappa undefined (both raters used a single identical category on all {sel.size} items)"
    return out


def _binary_block(col: _Collector, name: str, v1: Sequence[bool], v2: Sequence[bool], mask: np.ndarray) -> dict[str, Any]:
    out = _categorical_block(col, name, [bool(x) for x in v1], [bool(x) for x in v2], mask, labels=[False, True])
    sel = np.where(mask)[0]
    a = np.asarray(v1, dtype=bool)
    b = np.asarray(v2, dtype=bool)
    out["prevalence"] = prevalence(a[sel], b[sel])
    # prevalence on side 2 alone: the reference (gold) side in LLM-vs-gold comparisons (D-028e)
    out["prevalence_reference"] = float(b[sel].mean()) if sel.size else math.nan
    out["pabak"] = 2.0 * out["raw_agreement"] - 1.0 if sel.size else math.nan
    out["n_positive_1"] = int(a[sel].sum())
    out["n_positive_2"] = int(b[sel].sum())
    # both sides used one and the same value on every item (kappa undefined, agreement perfect)
    out["constant_identical"] = bool(sel.size and bool((a[sel] == b[sel]).all()) and np.unique(a[sel]).size == 1)
    col.add_pabak(f"{name}.pabak", a.astype(np.int64), b.astype(np.int64), mask)
    return out


def _set_str(v: Sequence[str]) -> str:
    return "+".join(v) if v else "(none)"


def compare_labels(
    table_1: pd.DataFrame,
    table_2: pd.DataFrame,
    *,
    name_1: str = "coder1",
    name_2: str = "coder2",
    gate_config: GateConfig | None = None,
    n_boot: int = 2000,
    seed: int = 20261117,
    ci_level: float = 0.95,
    mentioned_counts_as_duty: bool = False,
    prevalence_from: str = "pooled",
) -> ComparisonResult:
    """Compute every spec-6.1 Step-1 metric and the D-016 gate table for two label tables.

    Parameters
    ----------
    table_1, table_2:
        Label tables (see module docstring for the columns; the gold parquet and the
        output of :func:`records_to_table` / :func:`llm_outputs_to_table` qualify).
        Both must cover exactly the same decision IDs, else :class:`LabelSetMismatch`.
    name_1, name_2:
        Labels for the two sides (e.g. ``"aj"``/``"benji"`` or ``"llm"``/``"gold"``).
    gate_config:
        Thresholds and the rare-category rule (default :class:`GateConfig`).
    n_boot, seed, ci_level:
        Decision-level percentile bootstrap settings (spec: >= 2,000 reps, fixed seed).
    mentioned_counts_as_duty:
        Config ``analysis.mentioned_counts_as_duty`` (default False). Drives the
        effective max B behind ``states_duty`` and ``mismatch`` (D-028d).
    prevalence_from:
        Which prevalence decides the D-016 rare-category rule. ``"pooled"`` (default;
        coder vs coder) = both sides pooled; ``"reference"`` = side 2 (``table_2``)
        only. Use ``"reference"`` for LLM vs gold with gold as ``table_2`` (D-028e).

    Returns
    -------
    ComparisonResult with ``metrics`` (JSON-serialisable dict), ``gate`` (DataFrame:
    statistic, measure, value, ci_low, ci_high, threshold, n, prevalence, result, note),
    ``confusion`` (name -> DataFrame) and ``warnings``.

    Metric conventions: Variable B, Variable A, ``states_duty`` and ``sanction_type`` use
    all decisions. The mismatch indicator uses only decisions where BOTH sides state a
    duty (effective max B, D-028d); ``mismatch_raw`` (secondary) uses raw max B. The
    duty-specific fields (explicitness, imposed/mentioned, duty source) use decisions
    where both sides CODED a duty (raw max B), because they are undefined otherwise and
    imposed/mentioned would be trivially "imposed" on the effective subset. ``n`` is
    reported for each metric. The block ``duty_stating_subset`` repeats the key metrics
    on the effective duty-stating subset.
    """
    gc = gate_config or GateConfig()
    if prevalence_from not in ("pooled", "reference"):
        raise ValueError(f"prevalence_from must be 'pooled' or 'reference', not {prevalence_from!r}")
    t1 = normalize_label_table(table_1, mentioned_counts_as_duty)
    t2 = normalize_label_table(table_2, mentioned_counts_as_duty)
    probs = check_same_ids(t1["decision_id"], t2["decision_id"], name_1, name_2)
    if probs:
        raise LabelSetMismatch("label tables cover different decisions:\n  " + "\n  ".join(probs))
    n = len(t1)
    col = _Collector(n)
    allm = np.ones(n, dtype=bool)
    duty = (t1["states_duty"].to_numpy(bool) & t2["states_duty"].to_numpy(bool))
    duty_raw = (t1["states_duty_raw"].to_numpy(bool) & t2["states_duty_raw"].to_numpy(bool))
    m: dict[str, Any] = {"n_decisions": n, "names": [name_1, name_2],
                         "n_both_state_duty": int(duty.sum()), "n_both_code_duty_raw": int(duty_raw.sum()),
                         "mentioned_counts_as_duty": bool(mentioned_counts_as_duty),
                         "prevalence_from": prevalence_from, "reference_side": name_2}
    confusion: dict[str, pd.DataFrame] = {}

    # Variable B (max level): gate statistic + linear-weighted
    m["variable_b_max"] = _categorical_block(col, "variable_b_max", t1["b_max_level"], t2["b_max_level"], allm,
                                             labels=S.VARIABLE_B_LEVELS, weighted=True)
    confusion["variable_b_max"] = confusion_table(t1["b_max_level"], t2["b_max_level"], S.VARIABLE_B_LEVELS, name_1, name_2)
    # Variable B on the 3-level scale (D-041): none / check / read_or_quote
    b3_1 = [S.b_level_3(x) for x in t1["b_max_level"]]
    b3_2 = [S.b_level_3(x) for x in t2["b_max_level"]]
    m["variable_b_3level"] = _categorical_block(col, "variable_b_3level", b3_1, b3_2, allm,
                                                labels=S.B3_LEVELS, weighted=True)
    confusion["variable_b_3level"] = confusion_table(b3_1, b3_2, S.B3_LEVELS, name_1, name_2)
    m["variable_b_checks"] = {c: _binary_block(col, f"b_check_{c}", [c in v for v in t1["b_checks"]],
                                               [c in v for v in t2["b_checks"]], allm) for c in S.VARIABLE_B_CHECKS}
    m["variable_b_checks"]["exact_set"] = _categorical_block(
        col, "b_checks_exact_set", [_set_str(v) for v in t1["b_checks"]], [_set_str(v) for v in t2["b_checks"]], allm)

    # Variable A
    m["variable_a"] = {}
    for c in S.VARIABLE_A_OPTIONS:
        m["variable_a"][c] = _binary_block(col, f"a_{c}", t1[f"a_{c}"], t2[f"a_{c}"], allm)
        confusion[f"a_{c}"] = confusion_table(t1[f"a_{c}"].tolist(), t2[f"a_{c}"].tolist(), [False, True], name_1, name_2)
    s1 = [_set_str(_categories(r)) for r in t1[list(A_COLS)].to_dict("records")]
    s2 = [_set_str(_categories(r)) for r in t2[list(A_COLS)].to_dict("records")]
    m["variable_a"]["exact_set"] = _categorical_block(col, "a_exact_set", s1, s2, allm)

    # Derived indicators
    m["states_duty"] = _binary_block(col, "states_duty", t1["states_duty"], t2["states_duty"], allm)
    confusion["states_duty"] = confusion_table(t1["states_duty"].tolist(), t2["states_duty"].tolist(), [False, True], name_1, name_2)
    mm1 = [bool(x) if x is not None else False for x in t1["mismatch"]]
    mm2 = [bool(x) if x is not None else False for x in t2["mismatch"]]
    m["mismatch"] = _binary_block(col, "mismatch", mm1, mm2, duty)
    m["mismatch"]["population"] = "decisions where both sides state a duty (effective max B, D-028d)"
    m["states_duty_raw"] = _binary_block(col, "states_duty_raw", t1["states_duty_raw"], t2["states_duty_raw"], allm)
    m["states_duty_raw"]["population"] = "all decisions; raw max B (mentioned-only duties count): secondary"
    mr1 = [bool(x) if x is not None else False for x in t1["mismatch_raw"]]
    mr2 = [bool(x) if x is not None else False for x in t2["mismatch_raw"]]
    m["mismatch_raw"] = _binary_block(col, "mismatch_raw", mr1, mr2, duty_raw)
    m["mismatch_raw"]["population"] = "decisions where both sides code a duty (raw max B): secondary"
    m["support_error"] = _binary_block(col, "support_error", t1["support_error"], t2["support_error"], allm)

    # Secondary fields
    sec: dict[str, Any] = {}
    for fld in ("b_explicitness", "b_imposed_or_mentioned"):
        sec[fld] = _categorical_block(col, fld, t1[fld].fillna("").tolist(), t2[fld].fillna("").tolist(), duty_raw)
        sec[fld]["population"] = "decisions where both sides code a duty (raw max B)"
    sec["b_duty_source"] = _categorical_block(col, "b_duty_source", [_set_str(v) for v in t1["b_duty_source"]],
                                              [_set_str(v) for v in t2["b_duty_source"]], duty_raw)
    sec["b_duty_source"]["population"] = "decisions where both sides code a duty (raw max B; exact set)"
    sec["b_duty_source"]["per_option"] = {
        o: _binary_block(col, f"duty_source_{o}", [o in v for v in t1["b_duty_source"]],
                         [o in v for v in t2["b_duty_source"]], duty_raw) for o in S.DUTY_SOURCES}
    sec["sanction_type"] = _categorical_block(col, "sanction_type", [_set_str(v) for v in t1["sanction_type"]],
                                              [_set_str(v) for v in t2["sanction_type"]], allm)
    sec["sanction_type"]["population"] = "all decisions (exact set)"
    sec["sanction_type"]["per_option"] = {
        o: _binary_block(col, f"sanction_{o}", [o in v for v in t1["sanction_type"]],
                         [o in v for v in t2["sanction_type"]], allm) for o in S.SANCTION_TYPES}
    sec["ai_disclosure_flag"] = _binary_block(col, "ai_disclosure_flag", t1["ai_disclosure_flag"], t2["ai_disclosure_flag"], allm)
    sec["ai_tool_confirmed"] = _categorical_block(
        col, "ai_tool_confirmed", t1["ai_tool_confirmed"].str.lower().tolist(), t2["ai_tool_confirmed"].str.lower().tolist(), allm)
    m["secondary"] = sec

    # Duty-stating subset (proposal: agreement among decisions that state a duty)
    sub: dict[str, Any] = {"population": "decisions where both sides state a duty", "n": int(duty.sum())}
    sub["variable_b_max"] = _categorical_block(col, "duty.variable_b_max", t1["b_max_level"], t2["b_max_level"], duty,
                                               labels=S.VARIABLE_B_LEVELS, weighted=True)
    sub["variable_a"] = {c: _binary_block(col, f"duty.a_{c}", t1[f"a_{c}"], t2[f"a_{c}"], duty) for c in S.CORE_CATEGORIES}
    m["duty_stating_subset"] = sub

    # Bootstrap every kappa (and PABAK) with one shared set of resamples
    ci = bootstrap_ci(col.stats, n, reps=n_boot, seed=seed, level=ci_level)
    m["bootstrap"] = {"reps": n_boot if n else 0, "seed": seed, "level": ci_level,
                      "method": "percentile, resampling decisions"}
    _attach_ci(m, ci)

    warns = _collect_warnings(m)
    gate = gate_table(m, gc, prevalence_from=prevalence_from)
    for r in gate.to_dict("records"):
        if r.get("boot_undefined_note"):
            warns.append(f"{r['statistic']}: {r['boot_undefined_note']}")
    return ComparisonResult(metrics=_jsonable(m), gate=gate, confusion=confusion, warnings=warns, n=n)


def _attach_ci(m: dict[str, Any], ci: dict[str, dict[str, float]]) -> None:
    """Attach CIs (keyed ``<block>.<stat>``) into the nested metric blocks."""
    index: dict[str, dict[str, Any]] = {}
    index.update({"variable_b_max": m["variable_b_max"], "variable_b_3level": m["variable_b_3level"], "b_checks_exact_set": m["variable_b_checks"]["exact_set"],
         "a_exact_set": m["variable_a"]["exact_set"], "states_duty": m["states_duty"], "mismatch": m["mismatch"],
         "support_error": m["support_error"], "duty.variable_b_max": m["duty_stating_subset"]["variable_b_max"],
         "states_duty_raw": m["states_duty_raw"], "mismatch_raw": m["mismatch_raw"]})
    for c in S.VARIABLE_B_CHECKS:
        index[f"b_check_{c}"] = m["variable_b_checks"][c]
    for c in S.VARIABLE_A_OPTIONS:
        index[f"a_{c}"] = m["variable_a"][c]
    for c in S.CORE_CATEGORIES:
        index[f"duty.a_{c}"] = m["duty_stating_subset"]["variable_a"][c]
    sec = m["secondary"]
    for k in ("b_explicitness", "b_imposed_or_mentioned", "b_duty_source", "sanction_type",
              "ai_disclosure_flag", "ai_tool_confirmed"):
        index[k] = sec[k]
    for o in S.DUTY_SOURCES:
        index[f"duty_source_{o}"] = sec["b_duty_source"]["per_option"][o]
    for o in S.SANCTION_TYPES:
        index[f"sanction_{o}"] = sec["sanction_type"]["per_option"][o]
    for key, val in ci.items():
        block, stat = key.rsplit(".", 1)
        tgt = index.get(block)
        if tgt is None:
            continue
        tgt[f"{stat}_ci_low"] = val["ci_low"]
        tgt[f"{stat}_ci_high"] = val["ci_high"]
        tgt[f"{stat}_bootstrap_undefined_reps"] = val["n_undefined"]


def _collect_warnings(m: Any) -> list[str]:
    out: list[str] = []
    def walk(d: Any) -> None:
        if isinstance(d, dict):
            if "warning" in d:
                out.append(d["warning"])
            for v in d.values():
                walk(v)
    walk(m)
    return sorted(set(out))


def _jsonable(d: Any) -> Any:
    if isinstance(d, dict):
        return {str(k): _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    return _fmt(d)


#: Gate-table row name for the 3-level Variable B statistic (D-041).
B3_GATE_ROW = "Variable B level (none / check / read_or_quote)"


def _is_rare(prev: float, gc: GateConfig) -> bool:
    if prev is None or (isinstance(prev, float) and math.isnan(prev)):
        return False
    p = min(prev, 1.0 - prev) if gc.prevalence_definition == "minority" else prev
    return p < gc.rare_prevalence_threshold


def gate_table(metrics: Mapping[str, Any], gc: GateConfig, prevalence_from: str = "pooled") -> pd.DataFrame:
    """Gate summary (D-016) from a metrics dict produced by :func:`compare_labels`.

    Rows: Variable B (unweighted kappa; the 5-level max, or the 3-level scale when
    ``gc.b_gate_scale == "three_level"``, D-041) and each core Variable A category.
    A category uses PABAK instead of kappa when

    * it is rare under ``gc.prevalence_definition``, with the prevalence taken from
      both sides pooled (``prevalence_from="pooled"``) or from side 2 only
      (``"reference"``, D-028e: gold in LLM vs gold); or
    * both sides are constant and identical (kappa undefined, agreement perfect):
      routed to PABAK whatever the prevalence definition (D-028 note), so a category
      present in 100% of decisions with perfect agreement does not fail the gate.

    ``result`` is PASS / FAIL on the point estimate (D-021e), or UNDEFINED when the
    statistic cannot be computed. The CI is reported, not used for the decision.
    ``n_boot_undefined`` counts bootstrap resamples where the statistic was undefined
    (dropped from the CI); a note is added above 5% of resamples.
    """
    reps = int((metrics.get("bootstrap") or {}).get("reps", 0) or 0)
    rows = []
    if gc.b_gate_scale == "three_level":
        b = metrics["variable_b_3level"]
        b_name = B3_GATE_ROW
    else:
        b = metrics["variable_b_max"]
        b_name = "Variable B max level"
    rows.append(_gate_row(b_name, "kappa (unweighted)", b.get("kappa"), b.get("kappa_ci_low"),
                          b.get("kappa_ci_high"), gc.kappa_threshold, b["n"], None, b.get("warning", ""),
                          b.get("kappa_bootstrap_undefined_reps"), reps))
    for c in S.CORE_CATEGORIES:
        a = metrics["variable_a"][c]
        prev = a.get("prevalence_reference") if prevalence_from == "reference" else a.get("prevalence")
        prev_label = (f"{metrics.get('reference_side', 'reference')} (reference) prevalence"
                      if prevalence_from == "reference" else "pooled prevalence")
        if _is_rare(prev, gc):
            note = (f"{prev_label} {prev:.1%} below {gc.rare_prevalence_threshold:.0%} ({gc.prevalence_definition} "
                    f"definition): PABAK used; review all {a['n_disagree']} raw disagreement(s) (D-016)")
            rows.append(_gate_row(f"Variable A: {c}", "PABAK", a.get("pabak"), a.get("pabak_ci_low"),
                                  a.get("pabak_ci_high"), gc.pabak_threshold, a["n"], prev, note,
                                  a.get("pabak_bootstrap_undefined_reps"), reps))
        elif a.get("constant_identical"):
            note = (f"both sides constant and identical ({prev_label} {prev:.1%}): kappa undefined, PABAK used "
                    "whatever the prevalence definition (D-028 note)")
            rows.append(_gate_row(f"Variable A: {c}", "PABAK", a.get("pabak"), a.get("pabak_ci_low"),
                                  a.get("pabak_ci_high"), gc.pabak_threshold, a["n"], prev, note,
                                  a.get("pabak_bootstrap_undefined_reps"), reps))
        else:
            note = a.get("warning", "")
            rows.append(_gate_row(f"Variable A: {c}", "kappa", a.get("kappa"), a.get("kappa_ci_low"),
                                  a.get("kappa_ci_high"), gc.kappa_threshold, a["n"], prev, note,
                                  a.get("kappa_bootstrap_undefined_reps"), reps))
    return pd.DataFrame(rows)


def _gate_row(stat: str, measure: str, value: Any, lo: Any, hi: Any, thr: float, n: int, prev: Any, note: str,
              n_undef: Any = None, reps: int = 0) -> dict[str, Any]:
    v = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
    if v is None:
        result = "UNDEFINED"
        note = (note + "; " if note else "") + "statistic undefined: treat as not passed and review"
    else:
        result = "PASS" if v >= thr - 1e-12 else "FAIL"
    nu = int(n_undef) if n_undef is not None and not _missing(n_undef) else 0
    boot_note = ""
    if reps and nu / reps > BOOT_UNDEFINED_NOTE_SHARE:
        boot_note = (f"{measure} undefined in {nu} of {reps} bootstrap resamples ({nu / reps:.1%} > "
                     f"{BOOT_UNDEFINED_NOTE_SHARE:.0%}); the CI uses only the defined resamples and may be optimistic")
        note = (note + "; " if note else "") + boot_note
    return {"statistic": stat, "measure": measure, "value": v, "ci_low": _fmt(lo), "ci_high": _fmt(hi),
            "threshold": thr, "n": n, "prevalence": _fmt(prev), "result": result,
            "n_boot_undefined": nu, "n_boot": int(reps), "boot_undefined_note": boot_note, "note": note}


# ---------------------------------------------------------------------------
# 5. Charlotin (Step 2) judgments
# ---------------------------------------------------------------------------


def compare_charlotin(ch_1: pd.DataFrame, ch_2: pd.DataFrame, *, name_1: str = "coder1", name_2: str = "coder2",
                      n_boot: int = 2000, seed: int = 20261117, ci_level: float = 0.95) -> dict[str, Any]:
    """Per core category: both-accept / one-reject / both-reject counts and kappa on accept/reject.

    Inputs are :func:`charlotin_table` outputs covering the same decisions. Each block
    carries ``kappa_ci_low/high`` and ``kappa_bootstrap_undefined_reps``.
    """
    probs = check_same_ids(ch_1["decision_id"], ch_2["decision_id"], name_1, name_2)
    if probs:
        raise LabelSetMismatch("Step-2 tables cover different decisions:\n  " + "\n  ".join(probs))
    c1 = ch_1.sort_values("decision_id").reset_index(drop=True)
    c2 = ch_2.sort_values("decision_id").reset_index(drop=True)
    n = len(c1)
    col = _Collector(n)
    allm = np.ones(n, dtype=bool)
    out: dict[str, Any] = {"n_decisions": n}
    for c in S.CORE_CATEGORIES:
        j1 = c1[f"{c}_judgment"].to_numpy()
        j2 = c2[f"{c}_judgment"].to_numpy()
        nrej = (j1 == "reject").astype(int) + (j2 == "reject").astype(int)
        blk = _categorical_block(col, c, list(j1), list(j2), allm, labels=list(S.CHARLOTIN_JUDGMENTS))
        val1 = c1[f"{c}_charlotin_value"].to_numpy(bool)
        val2 = c2[f"{c}_charlotin_value"].to_numpy(bool)
        blk.update(
            both_accept=int((nrej == 0).sum()), one_reject=int((nrej == 1).sum()), both_reject=int((nrej == 2).sum()),
            both_reject_charlotin_true=int(((nrej == 2) & val1).sum()),
            both_reject_charlotin_false=int(((nrej == 2) & ~val1).sum()),
            charlotin_value_inconsistent=int((val1 != val2).sum()),
        )
        out[c] = blk
    ci = bootstrap_ci(col.stats, n, reps=n_boot, seed=seed, level=ci_level)
    for key, val in ci.items():
        block, stat = key.rsplit(".", 1)
        out[block][f"{stat}_ci_low"] = val["ci_low"]
        out[block][f"{stat}_ci_high"] = val["ci_high"]
        out[block][f"{stat}_bootstrap_undefined_reps"] = val["n_undefined"]
    out["bootstrap"] = {"reps": n_boot if n else 0, "seed": seed, "level": ci_level}
    tot_pairs = n * len(S.CORE_CATEGORIES)
    tot_over = sum(out[c]["both_reject"] for c in S.CORE_CATEGORIES)
    out["overall"] = {"pairs": tot_pairs, "both_reject": tot_over,
                      "overrule_rate": (tot_over / tot_pairs) if tot_pairs else math.nan}
    return _jsonable(out)


# ---------------------------------------------------------------------------
# 6. Disagreements
# ---------------------------------------------------------------------------


def format_value(v: Any) -> str:
    """Serialise a label value for disagreements.csv (lists as JSON, None as NA)."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return json.dumps([str(x) for x in v])
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return NA_TOKEN
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    s = str(v)
    return s if s else NA_TOKEN


def _field_equal(fld: str, v1: Any, v2: Any) -> bool:
    if fld == "ai_tool_confirmed":
        return str(v1 or "").strip().lower() == str(v2 or "").strip().lower()
    return format_value(v1) == format_value(v2)


def _evidence(row: Mapping[str, Any], fld: str) -> str:
    if fld.startswith("a_"):
        cat = fld[2:]
        if cat == "other":
            return " / ".join(x for x in (row.get("a_evidence_other", ""), row.get("a_other_description", "")) if x)
        return str(row.get(f"a_evidence_{cat}", "") or "")
    if fld.startswith("b_"):
        return str(row.get("b_evidence", "") or "")
    return str(row.get("notes", "") or "")


def build_disagreements(
    table_1: pd.DataFrame, table_2: pd.DataFrame, *, name_1: str, name_2: str,
    amend_1: pd.DataFrame | None = None, amend_2: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per decision x field to discuss (columns ``DISAGREEMENT_COLUMNS``).

    ``reason`` values:
      * ``blind_disagreement``: Step-1 values differ on a resolvable field
        (``resolution_required`` = True).
      * ``amended_after_reveal``: the Step-1 values agreed, but a coder later amended
        this field (latest ``amend`` record); the agreed blind value would otherwise go
        into the gold set, so it must be confirmed (``resolution_required`` = True).
      * ``variable_a_for_review``: core Variable A differs; listed for review only,
        because the gold value comes from the overrule rule (D-010)
        (``resolution_required`` = False).
    """
    t1 = normalize_label_table(table_1).set_index("decision_id", drop=False)
    t2 = normalize_label_table(table_2).set_index("decision_id", drop=False)
    probs = check_same_ids(t1.index, t2.index, name_1, name_2)
    if probs:
        raise LabelSetMismatch("\n".join(probs))
    am = {}
    for nm, a in ((name_1, amend_1), (name_2, amend_2)):
        am[nm] = normalize_label_table(a).set_index("decision_id", drop=False) if a is not None and len(a) else None
    rows = []
    for d in sorted(t1.index):
        r1, r2 = t1.loc[d].to_dict(), t2.loc[d].to_dict()
        for fld in INFORMATIONAL_FIELDS + RESOLVABLE_FIELDS:
            differ = not _field_equal(fld, r1[fld], r2[fld])
            amended = []
            for nm, r in ((name_1, r1), (name_2, r2)):
                at = am[nm]
                if at is not None and d in at.index and not _field_equal(fld, at.loc[d, fld], r[fld]):
                    amended.append(f"{nm} amended to {format_value(at.loc[d, fld])}")
            if fld in INFORMATIONAL_FIELDS:
                if not differ:
                    continue
                reason, req = "variable_a_for_review", False
            elif differ:
                reason, req = "blind_disagreement", True
            elif amended:
                reason, req = "amended_after_reveal", True
            else:
                continue
            rows.append({
                "decision_id": d, "field": fld, "reason": reason, "resolution_required": req,
                "coder1_id": name_1, "coder1_value": format_value(r1[fld]), "coder1_evidence": _evidence(r1, fld),
                "coder2_id": name_2, "coder2_value": format_value(r2[fld]), "coder2_evidence": _evidence(r2, fld),
                "amendments": "; ".join(amended), "resolution": "", "resolution_rationale": "",
            })
    return pd.DataFrame(rows, columns=list(DISAGREEMENT_COLUMNS))


# ---------------------------------------------------------------------------
# 7. Report rendering
# ---------------------------------------------------------------------------


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, (float, np.floating)) and math.isnan(float(v)))


def _f(v: Any, pct: bool = False) -> str:
    if _missing(v):
        return "undefined"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _ci(blk: Mapping[str, Any], stat: str = "kappa") -> str:
    lo, hi = blk.get(f"{stat}_ci_low"), blk.get(f"{stat}_ci_high")
    if _missing(lo) or _missing(hi):
        return "n/a"
    return f"[{lo:.3f}, {hi:.3f}]"


def topup_rule_note(n_both_state_duty: int, n_decisions: int, threshold: int = TOPUP_MIN_DUTY_STATED) -> str:
    """D-011c top-up rule, reported (not enforced) on validation30 + top-ups (D-042)."""
    verdict = "a top-up IS indicated" if n_both_state_duty < threshold else "no top-up is needed"
    return (f"D-011c top-up rule: both coders state a duty in {n_both_state_duty} of {n_decisions} decisions "
            f"(rule: fewer than {threshold} -> top-up): {verdict}. Reported, not enforced; the gold-set count after "
            "reconciliation may differ slightly.")


def render_report(set_name: str, res: ComparisonResult, charl: Mapping[str, Any] | None,
                  n_disagreements: int, n_required: int, extra_notes: Sequence[str] = ()) -> str:
    """Markdown agreement report (descriptive only; the script does not decide what happens next)."""
    m = res.metrics
    n1, n2 = m["names"]
    L = [f"# Inter-annotator agreement: `{set_name}`", "",
         f"Coders: **{n1}** vs **{n2}**. Decisions: n = {m['n_decisions']}. "
         f"Both coders state a duty: n = {m['n_both_state_duty']}.",
         "All statistics use Step-1 (blind) labels except the Charlotin section (Step 2).",
         f"95% CIs: {m['bootstrap']['method']}, {m['bootstrap']['reps']} replicates, seed {m['bootstrap']['seed']}.",
         "This report describes agreement; it does not decide what happens next.", "",
         "## Gate summary (D-016)", "",
         f"Rare-category rule uses {'the ' + str(m.get('reference_side')) + ' (reference) side' if m.get('prevalence_from') == 'reference' else 'both sides pooled'} "
         "for prevalence. `undefined resamples` = bootstrap resamples where the statistic was undefined (excluded from the CI).",
         "",
         "| statistic | measure | value | 95% CI | threshold | n | prevalence | undefined resamples | result | note |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.gate.to_dict("records"):
        ci = "n/a" if _missing(r["ci_low"]) else f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        prev = "" if _missing(r["prevalence"]) else f"{r['prevalence']:.1%}"
        und = f"{r.get('n_boot_undefined', 0)} of {r.get('n_boot', 0)}"
        L.append(f"| {r['statistic']} | {r['measure']} | {_f(r['value'])} | {ci} | {r['threshold']} | {r['n']} | {prev} | {und} | **{r['result']}** | {r['note']} |")
    b = m["variable_b_max"]
    L += ["", "## Variable B (maximum prescribed check)", "",
          f"n = {b['n']}. Unweighted kappa {_f(b['kappa'])} {_ci(b)}; linear-weighted kappa {_f(b['kappa_linear'])} "
          f"{_ci(b, 'kappa_linear')}; raw agreement {_f(b['raw_agreement'], True)} ({b['n_disagree']} disagreements).",
          "Confusion matrix: `confusion_variable_b_max.csv`.", ""]
    b3 = m.get("variable_b_3level")
    if b3:
        L += [f"3-level scale (none / check / read_or_quote; the scale the mismatch measure uses, D-041): "
              f"unweighted kappa {_f(b3['kappa'])} {_ci(b3)}; raw agreement {_f(b3['raw_agreement'], True)} "
              f"({b3['n_disagree']} disagreements). Confusion matrix: `confusion_variable_b_3level.csv`.", ""]
    L += [
          "| check (any prescribed) | n | kappa | 95% CI | raw agreement | prevalence | PABAK |", "|---|---|---|---|---|---|---|"]
    for c in S.VARIABLE_B_CHECKS:
        x = m["variable_b_checks"][c]
        L.append(f"| {c} | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} | {_f(x['prevalence'], True)} | {_f(x['pabak'])} |")
    x = m["variable_b_checks"]["exact_set"]
    L.append(f"| exact set of checks | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} | | |")
    L += ["", "## Variable A (error categories found by the court)", "",
          "| category | n | kappa | 95% CI | raw agreement | prevalence | PABAK | PABAK 95% CI | disagreements |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in S.VARIABLE_A_OPTIONS:
        x = m["variable_a"][c]
        L.append(f"| {c} | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} | {_f(x['prevalence'], True)} | "
                 f"{_f(x['pabak'])} | {_ci(x, 'pabak')} | {x['n_disagree']} |")
    x = m["variable_a"]["exact_set"]
    L.append(f"| exact set (all options) | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} | | | | {x['n_disagree']} |")
    L += ["", "## Derived indicators", "", "| indicator | population | n | kappa | 95% CI | raw agreement | prevalence |", "|---|---|---|---|---|---|---|"]
    for k, pop in (("states_duty", "all decisions (effective max B)"), ("mismatch", "both state a duty (effective max B)"),
                   ("support_error", "all decisions"),
                   ("states_duty_raw", "secondary: all decisions, raw max B"),
                   ("mismatch_raw", "secondary: both code a duty, raw max B")):
        x = m[k]
        L.append(f"| {k} | {pop} | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} | {_f(x['prevalence'], True)} |")
    L += ["", f"Effective max B: a duty only *mentioned* (not imposed) counts as none_stated "
              f"(mentioned_counts_as_duty = {m.get('mentioned_counts_as_duty', False)}; D-021d, D-028d). "
              "The `_raw` rows ignore that rule and are reported as secondary statistics only."]
    L += ["", "## Secondary fields", "", "| field | population | n | kappa | 95% CI | raw agreement |", "|---|---|---|---|---|---|"]
    sec = m["secondary"]
    for k in ("b_explicitness", "b_imposed_or_mentioned", "b_duty_source", "sanction_type", "ai_disclosure_flag", "ai_tool_confirmed"):
        x = sec[k]
        L.append(f"| {k} | {x.get('population', 'all decisions')} | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} |")
    for o in S.SANCTION_TYPES:
        x = sec["sanction_type"]["per_option"][o]
        L.append(f"| sanction_type = {o} | all decisions | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} |")
    sub = m["duty_stating_subset"]
    L += ["", "## Restricted to decisions where both coders state a duty", "", f"n = {sub['n']}.", "",
          "| statistic | n | kappa | 95% CI | raw agreement |", "|---|---|---|---|---|"]
    x = sub["variable_b_max"]
    L.append(f"| Variable B max (unweighted) | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} |")
    L.append(f"| Variable B max (linear-weighted) | {x['n']} | {_f(x['kappa_linear'])} | {_ci(x, 'kappa_linear')} | |")
    for c in S.CORE_CATEGORIES:
        x = sub["variable_a"][c]
        L.append(f"| Variable A: {c} | {x['n']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} |")
    if charl:
        L += ["", "## Charlotin labels (Step 2: accept / reject)", "",
              f"n = {charl['n_decisions']} decisions.", "",
              "| category | both accept | one reject (retained) | both reject (overruled) | kappa on accept/reject | 95% CI | raw agreement |",
              "|---|---|---|---|---|---|---|"]
        for c in S.CORE_CATEGORIES:
            x = charl[c]
            L.append(f"| {c} | {x['both_accept']} | {x['one_reject']} | {x['both_reject']} | {_f(x['kappa'])} | {_ci(x)} | {_f(x['raw_agreement'], True)} |")
        reps = (charl.get("bootstrap") or {}).get("reps", 0)
        und = "; ".join(f"{c} {charl[c].get('kappa_bootstrap_undefined_reps', 0)}" for c in S.CORE_CATEGORIES)
        L.append(f"\nBootstrap resamples with kappa undefined (of {reps}): {und}.")
        o = charl["overall"]
        L.append(f"\nOverrule rate: {o['both_reject']} of {o['pairs']} decision-category pairs = {_f(o['overrule_rate'], True)} "
                 "(D-011a trigger: more than 20%; reported, not enforced).")
    if res.warnings:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in res.warnings]
    L += ["", "## Disagreements", "",
          f"`disagreements.csv` lists {n_disagreements} decision x field rows, of which {n_required} need a resolution "
          "before `scripts/09_reconcile.py` will run. Core Variable A rows are resolved too: gold Variable A is the "
          f"coders' agreed reading (`make reconcile`, D-049). Fill `resolution` with the agreed value (lists as JSON, e.g. [\"existence\",\"support\"]; "
          f"`{NA_TOKEN}` for empty; `=<coder_id>` to take that coder's value) and `resolution_rationale`."]
    if extra_notes:
        L += ["", "## Notes", ""] + [f"- {x}" for x in extra_notes]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# 8. Loading a double-coded set (used by scripts/08 and scripts/09)
# ---------------------------------------------------------------------------


def expected_ids_for_set(samples_dir: Path | str, set_name: str) -> list[str] | None:
    """Decision IDs of ``data/samples/<set>.csv`` (None if the file does not exist)."""
    p = Path(samples_dir) / f"{set_name}.csv"
    if not p.is_file():
        return None
    return pd.read_csv(p, dtype={"decision_id": str})["decision_id"].astype(str).tolist()


@dataclass
class LoadedSet:
    """Both coders' records and derived tables for one set (or several pooled sets)."""

    coders: tuple[str, str]
    records: dict[str, list[dict[str, Any]]]
    blind: dict[str, pd.DataFrame]
    amend: dict[str, pd.DataFrame]
    charlotin: dict[str, pd.DataFrame]
    paths: list[Path]
    #: decision_id -> sample set it came from (filled for every load)
    set_of: dict[str, str] = field(default_factory=dict)


def _topup_k(name: str) -> int:
    return int(name[len(TOPUP_PREFIX):])


def discover_topup_sets(samples_dir: Path | str | None = None, submissions_dir: Path | str | None = None,
                        coders: Sequence[str] = ()) -> list[str]:
    """Names of existing ``validation_topup<k>`` sets, sorted by k.

    A top-up set exists if ``<samples_dir>/validation_topup<k>.csv`` exists, or if any
    listed coder has ``<submissions_dir>/<coder>_validation_topup<k>.jsonl``. Only names
    accepted by :func:`schemas.is_known_set` are returned.
    """
    found: set[str] = set()
    if samples_dir is not None and Path(samples_dir).is_dir():
        for p in Path(samples_dir).glob(f"{TOPUP_PREFIX}*.csv"):
            if S.is_known_set(p.stem):
                found.add(p.stem)
    if submissions_dir is not None and Path(submissions_dir).is_dir():
        for c in coders:
            pre = f"{c}_"
            for p in Path(submissions_dir).glob(f"{pre}{TOPUP_PREFIX}*.jsonl"):
                name = p.stem[len(pre):]
                if S.is_known_set(name):
                    found.add(name)
    return sorted(found, key=_topup_k)


def member_sets(name: str, samples_dir: Path | str | None = None,
                submissions_dir: Path | str | None = None, coders: Sequence[str] = ()) -> list[str]:
    """The sets a ``--set`` name covers.

    D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only. So
    ``validation30`` gives ``[validation30, validation_topup1, ...]`` (every top-up that
    exists, D-011c); any other known set gives ``[name]``. Raises ``ValueError`` for an
    unknown set name.
    """
    if not S.is_known_set(name):
        raise ValueError(f"unknown set {name!r}: use one of {list(S.SAMPLE_SETS)} or validation_topup<k>")
    if name == GATE_BASE_SET:
        return [name] + discover_topup_sets(samples_dir, submissions_dir, coders)
    return [name]


def load_pooled_sets(
    submissions_dir: Path | str, coders: Sequence[str], set_names: Sequence[str],
    samples_dir: Path | str | None = None, require_reveal: bool = True,
) -> tuple[LoadedSet, dict[str, LoadedSet]]:
    """Load several double-coded sets and concatenate their tables (validation30 + top-ups, D-042).

    Each set is loaded and checked on its own (:func:`load_double_coded_set`, with the
    expected IDs from its sample file if ``samples_dir`` has one); then blind, amend and
    Step-2 tables are concatenated. A decision ID that appears in two sets is an error.
    Returns ``(pooled, per_set)``. Problems from every set are reported together.
    """
    per: dict[str, LoadedSet] = {}
    problems: list[str] = []
    for sname in set_names:
        exp = expected_ids_for_set(samples_dir, sname) if samples_dir is not None else None
        try:
            per[sname] = load_double_coded_set(submissions_dir, coders, sname, exp, require_reveal=require_reveal)
        except SubmissionError as exc:
            problems.append(f"[{sname}] {exc}")
    if problems:
        raise SubmissionError("\n".join(problems))
    set_of: dict[str, str] = {}
    for sname, ls in per.items():
        for d in ls.set_of:
            if d in set_of:
                problems.append(f"decision {d} appears in both {set_of[d]} and {sname}")
            set_of.setdefault(d, sname)
    if problems:
        raise SubmissionError("pooled sets overlap:\n  " + "\n  ".join(problems))
    first = per[set_names[0]]
    c1, c2 = first.coders

    def cat(attr: str, c: str, empty: pd.DataFrame) -> pd.DataFrame:
        frames = [getattr(ls, attr)[c] for ls in per.values() if len(getattr(ls, attr)[c])]
        if not frames:
            return empty
        out = pd.concat(frames, ignore_index=True)
        return normalize_label_table(out) if attr in ("blind", "amend") else out.sort_values("decision_id").reset_index(drop=True)

    pooled = LoadedSet(
        coders=(c1, c2),
        records={c: [r for ls in per.values() for r in ls.records[c]] for c in (c1, c2)},
        blind={c: cat("blind", c, first.blind[c]) for c in (c1, c2)},
        amend={c: cat("amend", c, first.amend[c]) for c in (c1, c2)},
        charlotin={c: cat("charlotin", c, first.charlotin[c]) for c in (c1, c2)},
        paths=[p for ls in per.values() for p in ls.paths],
        set_of=set_of,
    )
    return pooled, per


def load_double_coded_set(
    submissions_dir: Path | str, coders: Sequence[str], set_name: str,
    expected_ids: Iterable[str] | None = None, require_reveal: bool = True,
) -> LoadedSet:
    """Load and check both coders' submissions; raise :class:`SubmissionError` listing every problem.

    Checks: files and hashes exist and match; each submission is complete and valid;
    both coders cover the same decision IDs (and the sample file's IDs, if given).
    """
    if len(coders) != 2:
        raise SubmissionError(f"exactly two coders are needed, config lists {list(coders)}")
    if not S.is_known_set(set_name):
        raise SubmissionError(f"unknown set {set_name!r}: use one of {list(S.SAMPLE_SETS)} or validation_topup<k>")
    c1, c2 = str(coders[0]), str(coders[1])
    problems: list[str] = []
    recs: dict[str, list[dict[str, Any]]] = {}
    paths = []
    for c in (c1, c2):
        p = submission_path(Path(submissions_dir), c, set_name)
        paths.append(p)
        try:
            recs[c] = load_submission(p)
        except SubmissionError as exc:
            problems.append(str(exc))
    if problems:
        raise SubmissionError("cannot load submissions:\n  " + "\n  ".join(problems))
    exp = list(expected_ids) if expected_ids is not None else None
    for c in (c1, c2):
        problems += check_submission(recs[c], c, set_name, exp, require_reveal=require_reveal)
    ids = {c: set(latest_records(recs[c], "blind")) for c in (c1, c2)}
    problems += check_same_ids(ids[c1], ids[c2], c1, c2)
    if problems:
        raise SubmissionError(f"{len(problems)} problem(s) with the {set_name} submissions:\n  " + "\n  ".join(problems))
    return LoadedSet(
        coders=(c1, c2), records=recs,
        blind={c: records_to_table(recs[c], "blind") for c in (c1, c2)},
        amend={c: records_to_table(recs[c], "amend") for c in (c1, c2)},
        charlotin={c: charlotin_table(recs[c]) for c in (c1, c2)},
        paths=paths,
        set_of={d: set_name for d in sorted(ids[c1])},
    )


class ResolutionConflict(ValueError):
    """The same (decision_id, field) has different non-empty resolutions in two files."""


def combine_resolution_sources(sources: Mapping[str, pd.DataFrame | None]) -> pd.DataFrame | None:
    """Union of several filled disagreements tables (e.g. a top-up's own file and the validation30 file).

    Only rows with a non-empty ``resolution`` or ``resolution_rationale`` are kept.
    Identical resolutions in two files are fine; different non-empty ``resolution``
    values for the same (decision_id, field) raise :class:`ResolutionConflict` listing
    every conflict and the files involved. Returns None if no source has any.
    """
    seen: dict[tuple[str, str], tuple[str, str, str]] = {}
    conflicts: list[str] = []
    rows: list[dict[str, str]] = []
    for name, df in sources.items():
        if df is None or not len(df):
            continue
        ex = df.fillna("").astype(str)
        for r in ex.to_dict("records"):
            res, why = r.get("resolution", "").strip(), r.get("resolution_rationale", "").strip()
            if not res and not why:
                continue
            k = (r["decision_id"], r["field"])
            if k in seen:
                pres, pwhy, pname = seen[k]
                if res and pres and res != pres:
                    conflicts.append(f"{k[0]} / {k[1]}: {pname} says {pres!r}, {name} says {res!r}")
                    continue
                if pres or not res:
                    continue           # keep the first non-empty resolution
                rows = [x for x in rows if (x["decision_id"], x["field"]) != k]
            seen[k] = (res, why, name)
            rows.append({"decision_id": k[0], "field": k[1], "resolution": res, "resolution_rationale": why,
                         "reason": r.get("reason", ""), "set": r.get("set", ""),
                         "resolution_required": r.get("resolution_required", "")})
    if conflicts:
        raise ResolutionConflict("conflicting resolutions for the same decision and field; make the files agree:\n  "
                                 + "\n  ".join(conflicts))
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["decision_id", "field", "resolution", "resolution_rationale",
                                       "reason", "set", "resolution_required"])


#: ``reason`` values that :func:`build_disagreements` writes; any other reason marks a row
#: the coders added by hand, which re-running the agreement step must keep.
GENERATED_REASONS: tuple[str, ...] = ("blind_disagreement", "amended_after_reveal", "variable_a_for_review")


def merge_existing_resolutions(new: pd.DataFrame, existing: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """Carry already-written resolutions into a regenerated disagreements table.

    Returns the merged table and a list of (decision_id, field) keys whose resolution
    no longer matches any current disagreement (reported, not silently dropped).
    """
    if existing is None or not len(existing):
        return new, []
    ex = existing.fillna("").astype(str)
    ex = ex[(ex["resolution"].str.strip() != "") | (ex["resolution_rationale"].str.strip() != "")]
    keep = {(r["decision_id"], r["field"]): (r["resolution"], r["resolution_rationale"]) for r in ex.to_dict("records")}
    out = new.copy()
    used = set()
    for i, r in out.iterrows():
        k = (str(r["decision_id"]), str(r["field"]))
        if k in keep:
            out.at[i, "resolution"], out.at[i, "resolution_rationale"] = keep[k]
            used.add(k)
    # Rows the coders added by hand (D-046/D-049: e.g. an `s1_excluded` override, or core-A
    # answers for a decision both excluded blind) have a reason this function never generates.
    # Keep them unchanged so re-running the agreement step does not silently drop them.
    manual = ex[(ex["reason"].str.strip() != "") & ~ex["reason"].isin(GENERATED_REASONS) & ~ex.apply(
        lambda r: (r["decision_id"], r["field"]) in used, axis=1)] if "reason" in ex.columns else ex.iloc[0:0]
    if len(manual):
        out = pd.concat([out, manual[[c for c in out.columns if c in manual.columns]]], ignore_index=True)
        used |= {(r["decision_id"], r["field"]) for r in manual.to_dict("records")}
    orphans = [f"{d} / {f}" for d, f in keep if (d, f) not in used]
    return out, orphans
