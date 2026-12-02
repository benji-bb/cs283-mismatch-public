"""Final analysis (spec section 8).

Analysis table format (``ANALYSIS_COLUMNS``; one row per coded decision)
-----------------------------------------------------------------------
=========================  ====================================================
column                     meaning
=========================  ====================================================
decision_id                Charlotin ID
source                     "gold" (hand-coded, reconciled), "llm" (LLM labels),
                           or "flagged_review" (LLM labels with Variable A from
                           the two coders' flagged review + overrule rule)
date                       decision date (datetime or ISO string; NaT allowed)
court_raw                  court string (used for "courts present throughout")
court_level                trial | appellate | unknown (from frame.parquet)
court_category             from frame.parquet
party_mixed                bool (D-014), for the mixed-party robustness check
alleged                    OPTIONAL: Charlotin "Alleged" Yes/No from frame.parquet,
                           for the "Alleged rows excluded" robustness check
b_unresolved               OPTIONAL bool (default False): LLM Variable B evidence could
                           not be found in the text (D-030c). False for gold rows; a
                           flagged_review row carries the LLM flag when its B is the LLM's
a_unresolved               OPTIONAL bool (default False): an LLM row still carries an
                           a_*_unresolved flag (flagged review not done yet; D-030c)
derivative_decision        OPTIONAL bool (default False; D-036, rulebook S2): later
                           ruling about an earlier AI sanction. Gold: either coder
                           tagged it. flagged_review: flagged gold OR LLM. LLM: its column
not_a_decision             OPTIONAL bool (default False; D-045, rulebook S1): not a court ruling about
                           a lawyer's filing. Dropped before any rate is computed (attrition step
                           'in_scope'). Gold: both coders answered S1 = Yes. flagged_review: flagged
                           gold OR LLM. LLM: its S1 answer
duty_implied_only          OPTIONAL bool (default False; D-036, rulebook B1 = No): errors
                           described but no check prescribed. Follows the source of
                           Variable B (flagged_review: flagged gold if it has B, else LLM)
a_fabricated, a_misrepresented, a_false_quote, a_other, a_cannot_determine
                           bool, final Variable A
b_checks                   JSON list or list (all prescribed checks)
b_max_level                VARIABLE_B_LEVELS (recomputed from b_checks)
b_explicitness             explicit | inferred | None
b_imposed_or_mentioned     imposed | mentioned | None
=========================  ====================================================

Rows include decisions coded ``none_stated``: the "states a verification duty" filter
is applied here so its attrition can be reported. :func:`assemble_analysis_table`
builds the table from gold parquet files, an LLM label table and flagged-review gold.

Everything here is a pure function of the table plus settings; ``write_outputs``
does the file I/O for scripts/14.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mismatch import schemas as S
from mismatch.agreement import _as_list, _sorted_list

ANALYSIS_COLUMNS: tuple[str, ...] = (
    "decision_id", "source", "date", "court_raw", "court_level", "court_category", "party_mixed",
    "a_fabricated", "a_misrepresented", "a_false_quote", "a_other", "a_cannot_determine",
    "b_checks", "b_max_level", "b_explicitness", "b_imposed_or_mentioned",
)
SOURCES: tuple[str, ...] = ("gold", "llm", "flagged_review")
FRAME_META: tuple[str, ...] = ("date", "court_raw", "court_level", "court_category", "party_mixed")
#: Frame columns copied into the analysis table when the frame has them (not required).
OPTIONAL_FRAME_META: tuple[str, ...] = ("alleged",)
#: Code default for ``analysis.gold_sets`` (fnmatch patterns). D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
DEFAULT_GOLD_SETS: tuple[str, ...] = ("validation30", "validation_topup*")
#: Evidence flags carried from the LLM label table (scripts/13; D-030c).
UNRESOLVED_COLUMNS: tuple[str, ...] = ("b_unresolved", "a_unresolved")
A_UNRESOLVED_SOURCE: tuple[str, ...] = tuple(f"a_{c}_unresolved" for c in S.CORE_CATEGORIES + ("other",))
#: Notes-tag flags (D-036) carried from gold / flagged gold / LLM tables; missing -> False.
TAG_COLUMNS: tuple[str, ...] = ("derivative_decision", "duty_implied_only", "not_a_decision")
#: D-048: where Variable A comes from for LLM-labelled rows (config ``analysis.a_source``).
A_SOURCES: tuple[str, ...] = ("llm", "charlotin")


@dataclass
class AnalysisSettings:
    """Settings from ``config.yaml`` ``analysis:`` (defaults shown)."""

    period_start: str = "2023-01-01"
    period_end: str = "2026-12-31"
    min_n_per_quarter: int = 20
    mentioned_counts_as_duty: bool = False      # spec 4: only imposed duties count
    courts_present_years: tuple[int, ...] = (2025, 2026)
    court_control: str = "court_level"
    reference_court_level: str = "trial"         # D-028c: fixed reference level in every model
    min_events_for_regression: int = 1
    ci_level: float = 0.95

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "AnalysisSettings":
        a = (cfg or {}).get("analysis", {}) or {}
        d = cls()
        return cls(
            period_start=str(a.get("period_start", d.period_start)),
            period_end=str(a.get("period_end", d.period_end)),
            min_n_per_quarter=int(a.get("min_n_per_quarter", d.min_n_per_quarter)),
            mentioned_counts_as_duty=bool(a.get("mentioned_counts_as_duty", d.mentioned_counts_as_duty)),
            courts_present_years=tuple(int(x) for x in a.get("courts_present_years", d.courts_present_years)),
            court_control=str(a.get("court_control", d.court_control)),
            reference_court_level=str(a.get("reference_court_level", d.reference_court_level)),
            min_events_for_regression=int(a.get("min_events_for_regression", d.min_events_for_regression)),
            ci_level=float(a.get("ci_level", d.ci_level)),
        )


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (statsmodels); (nan, nan) if n = 0."""
    if n <= 0:
        return (math.nan, math.nan)
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(int(k), int(n), alpha=1.0 - level, method="wilson")
    return float(lo), float(hi)


def rate_row(label: str, indicator: Iterable[bool], definition: str = "", level: float = 0.95, note: str = "") -> dict[str, Any]:
    """A rate with Wilson CI: dict(variant, definition, n, k, rate, ci_low, ci_high, note)."""
    arr = np.asarray(list(indicator), dtype=bool)
    n, k = int(arr.size), int(arr.sum())
    lo, hi = wilson_ci(k, n, level)
    return {"variant": label, "definition": definition, "n": n, "k": k,
            "rate": (k / n) if n else math.nan, "ci_low": lo, "ci_high": hi, "note": note}


def _bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    return str(v).strip().lower() in ("true", "1", "yes", "y", "t")


def prepare_table(table: pd.DataFrame, settings: AnalysisSettings) -> pd.DataFrame:
    """Validate the analysis table and add derived columns.

    Added: ``cats`` (list of A categories), ``support_error``, ``eff_max`` (max B after
    the imposed/mentioned rule), ``eff_checks``, ``states_duty``, ``mismatch`` (main,
    NaN-free bool; meaningful only where states_duty), ``quarter`` (pandas Period or NaT),
    ``t`` (quarters since period start), ``court_level_ctl``.
    """
    missing = [c for c in ANALYSIS_COLUMNS if c not in table.columns and c != "b_max_level"]
    if missing:
        raise ValueError(f"analysis table is missing columns {missing}")
    t = table.copy()
    t["decision_id"] = t["decision_id"].astype(str)
    if t["decision_id"].duplicated().any():
        raise ValueError(f"duplicate decision IDs: {sorted(set(t.loc[t.decision_id.duplicated(), 'decision_id']))}")
    bad = set(t["source"].astype(str)) - set(SOURCES)
    if bad:
        raise ValueError(f"unknown source values {sorted(bad)}; allowed {SOURCES}")
    for c in ("a_fabricated", "a_misrepresented", "a_false_quote", "a_other", "a_cannot_determine", "party_mixed"):
        t[c] = t[c].map(_bool)
    t["b_checks"] = [(_sorted_list(_as_list(v), S.VARIABLE_B_LEVELS) or ["none_stated"]) for v in t["b_checks"]]
    t["b_max_level"] = [S.max_b_level(v) for v in t["b_checks"]]
    t["cats"] = [[c for c in S.VARIABLE_A_OPTIONS if r[f"a_{c}"]] for r in t.to_dict("records")]
    t["support_error"] = [S.has_support_error(c) for c in t["cats"]]
    t["mentioned_only"] = (t["b_max_level"] != "none_stated") & (t["b_imposed_or_mentioned"].astype(str) == "mentioned")
    eff = t.apply(lambda r: effective_b(r, settings.mentioned_counts_as_duty, strict=False), axis=1, result_type="expand")
    t["eff_max"], t["eff_checks"] = eff[0], eff[1]
    t["states_duty"] = t["eff_max"] != "none_stated"
    t["mismatch"] = [bool(S.is_mismatch(c, m)) if m != "none_stated" else False for c, m in zip(t["cats"], t["eff_max"])]
    t["date"] = pd.to_datetime(t["date"], errors="coerce")
    start, end = pd.Timestamp(settings.period_start), pd.Timestamp(settings.period_end)
    in_p = t["date"].notna() & (t["date"] >= start) & (t["date"] <= end)
    t["quarter"] = pd.Series([d.to_period("Q") if ok else pd.NaT for d, ok in zip(t["date"], in_p)], index=t.index, dtype=object)
    sp = start.to_period("Q")
    t["t"] = [((q - sp).n if isinstance(q, pd.Period) else math.nan) for q in t["quarter"]]
    t["court_level"] = t["court_level"].fillna("unknown").astype(str)
    t["court_level_ctl"] = t[settings.court_control].fillna("unknown").astype(str) if settings.court_control in t.columns else "unknown"
    # Charlotin "Alleged" flag (optional): None = not available for this row
    if "alleged" in t.columns and t["alleged"].notna().any():
        t["alleged_flag"] = [None if (v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "")
                             else str(v).strip().lower() in ("yes", "true", "1", "y") for v in t["alleged"]]
    else:
        t["alleged_flag"] = None
    for c in UNRESOLVED_COLUMNS + TAG_COLUMNS:
        t[c] = t[c].map(_bool) if c in t.columns else False
    return t


def keep_readable(table: pd.DataFrame, text_status: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rows whose decision has ``text_status == "readable"`` (attrition steps 4 and 4b; D-053).

    Returns ``(kept_table, dropped_ids)``. Decisions missing from ``text_status`` are kept
    (gold decisions were all read by the coders).
    """
    st = text_status.astype({"decision_id": str}).set_index("decision_id")["text_status"]
    ids = table["decision_id"].astype(str)
    bad = ids.map(st).fillna("readable") != "readable"
    return table[~bad].reset_index(drop=True), sorted(ids[bad].tolist(), key=lambda x: (len(x), x))


def effective_b(row: Mapping[str, Any], mentioned_counts: bool, strict: bool) -> tuple[str, list[str]]:
    """Max B and checks after applying the imposed/mentioned and (optionally) strict rules.

    * If the duty was only *mentioned* and ``mentioned_counts`` is False, it does not
      count (spec 4: "Only imposed duties count toward Variable B") -> none_stated.
    * If ``strict`` and the duty is *inferred*, it does not count -> none_stated.
    """
    checks = [c for c in row["b_checks"] if c != "none_stated"]
    if not checks:
        return "none_stated", []
    im = row.get("b_imposed_or_mentioned")
    if S.effective_max_b(checks, None if im is None else str(im), mentioned_counts) == "none_stated":
        return "none_stated", []
    if strict and str(row.get("b_explicitness")) != "explicit":
        return "none_stated", []
    return S.max_b_level(checks), checks


# ---------------------------------------------------------------------------
# Assembling the analysis table
# ---------------------------------------------------------------------------


def assemble_analysis_table(
    frame: pd.DataFrame,
    gold: Sequence[pd.DataFrame] = (),
    llm: pd.DataFrame | None = None,
    flagged: pd.DataFrame | None = None,
    a_source: str = "llm",
) -> pd.DataFrame:
    """Combine labels into the analysis table, with metadata from ``frame``.

    Precedence per decision: gold (hand-coded) > flagged_review > llm.
    * ``gold``: gold parquet tables (``GOLD_COLUMNS``); IDs must not repeat across sets.
    * ``flagged``: gold parquet of the flagged_review set (may be A-only). Its core
      Variable A replaces the LLM's; every other field comes from the LLM row (or from
      the flagged gold row if it has non-empty Variable B).
    * ``llm``: label table (``agreement.LABEL_TABLE_COLUMNS``) from the full LLM run.
    * ``a_source`` (D-048): ``"llm"`` takes Variable A for LLM rows from the LLM;
      ``"charlotin"`` takes it from Charlotin's labels in ``frame``
      (``charlotin_<category>``), the same source gold Variable A starts from (D-010).
      Variable B and the tags still come from the LLM.
    """
    if a_source not in A_SOURCES:
        raise ValueError(f"a_source must be one of {A_SOURCES}, got {a_source!r}")
    rows: dict[str, dict[str, Any]] = {}
    lab_cols = [c for c in ANALYSIS_COLUMNS if c.startswith(("a_", "b_"))]
    for g in gold:
        for r in g.to_dict("records"):
            d = str(r["decision_id"])
            if d in rows:
                raise ValueError(f"decision {d} appears in more than one gold set")
            if r.get("b_checks") is None:
                raise ValueError(f"gold row {d} has no Variable B (A-only gold cannot be used as source 'gold')")
            rows[d] = {"decision_id": d, "source": "gold", **{c: r.get(c) for c in lab_cols},
                       "b_unresolved": False, "a_unresolved": False,
                       **{c: _bool(r.get(c, False)) for c in TAG_COLUMNS}}
    llm_idx = llm.astype({"decision_id": str}).set_index("decision_id") if llm is not None else None
    if flagged is not None:
        for r in flagged.to_dict("records"):
            d = str(r["decision_id"])
            if d in rows:
                continue
            has_b = r.get("b_checks") is not None and not (isinstance(r.get("b_checks"), float) and math.isnan(r["b_checks"]))
            b_unres = False
            llm_row = llm_idx.loc[d] if llm_idx is not None and d in llm_idx.index else None
            deriv = _bool(r.get("derivative_decision", False)) or (
                llm_row is not None and _bool(llm_row.get("derivative_decision", False)))
            if has_b:
                base = {c: r.get(c) for c in lab_cols}
                implied = _bool(r.get("duty_implied_only", False))
            elif llm_row is not None:
                base = {c: llm_idx.loc[d].get(c) for c in lab_cols}
                for c in S.CORE_CATEGORIES:
                    base[f"a_{c}"] = r[f"a_{c}"]
                # Variable B still comes from the LLM, so its evidence flag carries over (D-030c)
                b_unres = _bool(llm_idx.loc[d].get("b_unresolved", False))
                # duty_implied_only describes Variable B, so it follows B's source (the LLM)
                implied = _bool(llm_row.get("duty_implied_only", False))
            else:
                raise ValueError(f"flagged-review decision {d} has no Variable B in the flagged gold or the LLM table")
            rows[d] = {"decision_id": d, "source": "flagged_review", **base,
                       "b_unresolved": b_unres, "a_unresolved": False,
                       "derivative_decision": deriv, "duty_implied_only": implied,
                       "not_a_decision": _bool(r.get("not_a_decision", False)) or (
                           llm_row is not None and _bool(llm_row.get("not_a_decision", False)))}
    fr = frame.astype({"decision_id": str}).set_index("decision_id")
    if a_source == "charlotin":
        need = [f"charlotin_{c}" for c in S.CORE_CATEGORIES + ("other",)]
        miss = [c for c in need if c not in fr.columns]
        if miss:
            raise ValueError(f"a_source = charlotin needs frame columns {miss}")
    if llm_idx is not None:
        for d, r in llm_idx.iterrows():
            if d not in rows:
                row = {"decision_id": d, "source": "llm", **{c: r.get(c) for c in lab_cols},
                       "b_unresolved": _bool(r.get("b_unresolved", False)),
                       "a_unresolved": any(_bool(r.get(c, False)) for c in A_UNRESOLVED_SOURCE),
                       **{c: _bool(r.get(c, False)) for c in TAG_COLUMNS}}
                if a_source == "charlotin":
                    if d not in fr.index:
                        raise ValueError(f"LLM decision {d} is not in the frame")
                    for c in S.CORE_CATEGORIES + ("other",):
                        row[f"a_{c}"] = _bool(fr.loc[d, f"charlotin_{c}"])
                    row["a_cannot_determine"] = not any(row[f"a_{c}"] for c in S.CORE_CATEGORIES + ("other",))
                    row["a_unresolved"] = False   # Charlotin's A has no LLM evidence to check
                rows[d] = row
    out = pd.DataFrame(list(rows.values()))
    if out.empty:
        return pd.DataFrame(columns=list(ANALYSIS_COLUMNS))
    missing = sorted(set(out["decision_id"]) - set(fr.index))
    if missing:
        raise ValueError(f"{len(missing)} labelled decisions are not in the frame: {missing[:10]}")
    for c in FRAME_META:
        out[c] = out["decision_id"].map(fr[c]) if c in fr.columns else None
    extra = [c for c in OPTIONAL_FRAME_META if c in fr.columns]
    for c in extra:
        out[c] = out["decision_id"].map(fr[c])
    for c in ("b_checks",):
        out[c] = [json.dumps(_as_list(v)) for v in out[c]]
    return out[list(ANALYSIS_COLUMNS) + list(UNRESOLVED_COLUMNS) + list(TAG_COLUMNS) + extra].sort_values("decision_id").reset_index(drop=True)


def resolve_gold_sets(gold_dir: Path | str, patterns: Sequence[str] | None = None) -> tuple[list[tuple[str, Path]], list[str]]:
    """Gold files matching ``analysis.gold_sets`` (fnmatch patterns such as ``validation_topup*``).

    Returns ``([(set_name, path), ...] sorted, notes)``. A literal name (no wildcard)
    without a file gives a note; a pattern with no match gives none. ``flagged_review``
    is never matched (it is handled separately). Default patterns: DEFAULT_GOLD_SETS.
    """
    import fnmatch

    pats = list(DEFAULT_GOLD_SETS if patterns is None else patterns)
    gd = Path(gold_dir)
    avail = {p.stem[len("gold_"):]: p for p in sorted(gd.glob("gold_*.parquet"))} if gd.is_dir() else {}
    found: dict[str, Path] = {}
    notes: list[str] = []
    for pat in pats:
        hits = [n for n in avail if fnmatch.fnmatchcase(n, pat) and S.is_known_set(n) and n != "flagged_review"]
        if not hits and not any(ch in pat for ch in "*?["):
            notes.append(f"{gd / f'gold_{pat}.parquet'} not found; set {pat} skipped.")
        for n in hits:
            found[n] = avail[n]
    return sorted(found.items()), notes


# ---------------------------------------------------------------------------
# Attrition, main, cross-tab
# ---------------------------------------------------------------------------


def _numeric(v: Any) -> bool:
    try:
        return not math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def attrition_table(t: pd.DataFrame, prior: pd.DataFrame | None, settings: AnalysisSettings,
                    n_excluded: int = 0) -> pd.DataFrame:
    """Prior frame attrition (results/attrition.csv) plus coding-stage steps.

    Rows of ``prior`` without a numeric ``n_out`` are placeholders (scripts/02 always
    writes a ``5_states_duty`` row with empty counts, "applied at analysis time"); they
    are dropped and the chain continues from the last row with a numeric ``n_out``. The
    states-duty step is then filled in here from the analysis table.

    ``t`` is the in-scope table; ``n_excluded`` decisions answered S1 = Yes (not a court
    ruling about a lawyer's filing, D-045) were removed before it and get their own step.
    """
    cols = ["step", "rule", "n_in", "n_removed", "n_out", "reason"]
    rows = []
    if prior is not None:
        rows = [dict(r) for r in prior[cols].to_dict("records") if _numeric(r.get("n_out"))]
        for r in rows:
            for c in ("n_in", "n_removed", "n_out"):
                r[c] = int(float(r[c])) if _numeric(r.get(c)) else None
    n_prev = int(rows[-1]["n_out"]) if rows else len(t) + n_excluded
    n_coded = len(t) + n_excluded
    if n_coded > n_prev:
        # e.g. step 4 is PROVISIONAL (texts not yet fetched) while more decisions are already labelled
        rows.append({"step": "coded", "rule": "decision has final labels in the analysis table",
                     "n_in": n_prev, "n_removed": None, "n_out": n_coded,
                     "reason": (f"{n_coded} labelled decisions exceed the {n_prev} left after the previous step: that step "
                                "is provisional / out of date (re-run the frame and text steps); no removal computed")})
    else:
        rows.append({"step": "coded", "rule": "decision has final labels in the analysis table",
                     "n_in": n_prev, "n_removed": n_prev - n_coded, "n_out": n_coded,
                     "reason": "not (yet) coded, or text not retrievable (see earlier steps)"})
    rows.append({"step": "in_scope", "rule": "not excluded under rulebook S1 (a court ruling about errors in a lawyer's filing; D-045)",
                 "n_in": n_coded, "n_removed": n_excluded, "n_out": len(t),
                 "reason": "not a court ruling about a lawyer's filing (gold: both coders; LLM: its S1 answer)"})
    n_coded = len(t)
    n_none = int((t["b_max_level"] == "none_stated").sum())
    n_ment = int((t["mentioned_only"] & ~t["states_duty"]).sum())
    n_duty = int(t["states_duty"].sum())
    reason = f"court states no verification duty (coded none_stated: {n_none}"
    if not settings.mentioned_counts_as_duty:
        reason += f"; duty only mentioned, not imposed: {n_ment}"
    reason += ")"
    rows.append({"step": "states_duty", "rule": "effective max Variable B is not none_stated (only imposed duties count; D-028d)"
                 if not settings.mentioned_counts_as_duty else "max Variable B is not none_stated",
                 "n_in": n_coded, "n_removed": n_coded - n_duty, "n_out": n_duty, "reason": reason})
    out = pd.DataFrame(rows, columns=cols)
    for c in ("n_in", "n_removed", "n_out"):
        out[c] = pd.array([None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v) for v in out[c]],
                          dtype="Int64")
    return out


def crosstab(t: pd.DataFrame) -> pd.DataFrame:
    """Error category (rows, multi-label) x max prescribed check (columns), counts.

    A decision with several categories appears in several rows; the
    ``all decisions`` row counts each decision once. ``none_stated`` is shown for
    completeness but is outside the main analysis.
    """
    groups = {
        "fabricated": t["a_fabricated"],
        "misrepresented": t["a_misrepresented"],
        "false_quote": t["a_false_quote"],
        "misrepresented or false_quote": t["support_error"],
        "fabricated only (no misrepresented/false_quote)": t["a_fabricated"] & ~t["support_error"],
        "other": t["a_other"],
        "cannot_determine": t["a_cannot_determine"],
        "all decisions": pd.Series(True, index=t.index),
    }
    rows = []
    for name, mask in groups.items():
        sub = t[mask.astype(bool)]
        r = {"error_category": name}
        for lvl in S.VARIABLE_B_LEVELS:
            r[lvl] = int((sub["eff_max"] == lvl).sum())
        r["total_states_duty"] = int(sub["states_duty"].sum())
        r["total"] = int(len(sub))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------


def period_bins(counts: Mapping[pd.Period, int], start: str, end: str, min_n: int) -> dict[pd.Period, str]:
    """Map each quarter in [start, end] to a period label (D-028b).

    A quarter keeps its own label (``2025Q3``) unless it OR its half-year partner (Q1
    with Q2, Q3 with Q4) has fewer than ``min_n`` decisions, in which case both quarters
    are merged into the half-year (``2025H2``). So a quarter with n >= ``min_n`` can be
    merged because its partner is small. Spec 8 says "any quarter with fewer than 20
    decisions is merged into its half-year"; merging both quarters of the half keeps the
    periods non-overlapping (D-028b). A merged half-year may still be below ``min_n``;
    the trend table marks it ``low_n``. Half-years are never merged further.
    """
    qs = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="Q")
    out: dict[pd.Period, str] = {}
    for q in qs:
        first = q if q.quarter in (1, 3) else q - 1
        pair = (first, first + 1)
        if any(counts.get(p, 0) < min_n for p in pair):
            out[q] = f"{q.year}H{1 if q.quarter <= 2 else 2}"
        else:
            out[q] = str(q)
    return out


def trend_table(t: pd.DataFrame, settings: AnalysisSettings) -> pd.DataFrame:
    """Per period (duty-stating decisions with a date in range): shares with Wilson CIs."""
    d = t[t["states_duty"] & t["quarter"].map(lambda q: isinstance(q, pd.Period))]
    counts = d["quarter"].value_counts().to_dict()
    bins = period_bins(counts, settings.period_start, settings.period_end, settings.min_n_per_quarter)
    d = d.assign(period=d["quarter"].map(bins))
    order = list(dict.fromkeys(bins.values()))
    rows = []
    for p in order:
        g = d[d["period"] == p]
        n = len(g)
        if n == 0:
            continue
        r: dict[str, Any] = {"period": p, "n": n, "low_n": n < settings.min_n_per_quarter,
                             "t_mean": float(g["t"].mean())}
        for name, ind in (("support_error", g["support_error"]),
                          ("existence_or_citation_only", g["eff_max"].isin(S.MISMATCH_B_LEVELS)),
                          ("mismatch", g["mismatch"])):
            k = int(ind.sum())
            lo, hi = wilson_ci(k, n, settings.ci_level)
            r.update({f"k_{name}": k, f"share_{name}": k / n, f"{name}_ci_low": lo, f"{name}_ci_high": hi})
        rows.append(r)
    return pd.DataFrame(rows)


def logit_trend(t: pd.DataFrame, settings: AnalysisSettings, label: str = "main", control: bool = True) -> dict[str, Any]:
    """Logistic regression of mismatch on time (quarters, continuous) + court level.

    Population: duty-stating decisions with a date in the period. Falls back to the
    model without the court-level control if the full model cannot be estimated
    (separation, singular design, non-convergence), and returns ``status`` =
    "not_estimable" with a message if neither can. Never raises for data reasons.
    """
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationError, PerfectSeparationWarning

    d = t[t["states_duty"] & t["t"].notna()].copy()
    d["y"] = d["mismatch"].astype(int)
    base = {"model": label, "n": int(len(d)), "n_events": int(d["y"].sum()),
            "n_excluded_no_date": int((t["states_duty"] & t["t"].isna()).sum())}
    if len(d) < 3 or d["y"].nunique() < 2 or d["t"].nunique() < 2 or base["n_events"] < settings.min_events_for_regression:
        return {**base, "status": "not_estimable", "formula": None, "coefficients": [],
                "court_control_dropped": False, "court_control_drop_reason": "",
                "message": (f"not estimable: n={len(d)}, events={base['n_events']}, distinct quarters={d['t'].nunique()} "
                            "(need both outcomes and at least two time points)")}
    levels = d["court_level_ctl"].value_counts()
    formulas = []
    ref_note = ""
    drop_reason = ""
    if not control:
        drop_reason = "control not requested"
    elif levels.size < 2:
        drop_reason = f"only one court level in the data ({', '.join(map(str, levels.index)) or 'none'})"
    else:
        ref = settings.reference_court_level
        if ref not in levels.index:
            ref = str(levels.index[0])
            ref_note = (f"reference court level {settings.reference_court_level!r} absent from the data; "
                        f"used {ref!r} instead")
        formulas.append(f"y ~ t + C(court_level_ctl, Treatment(reference='{ref}'))")
    formulas.append("y ~ t")
    msgs: list[str] = [ref_note] if ref_note else []
    for f in formulas:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", PerfectSeparationWarning)
                warnings.simplefilter("error", ConvergenceWarning)
                warnings.simplefilter("ignore", RuntimeWarning)
                res = smf.logit(f, data=d).fit(disp=0, maxiter=200)
            if not res.mle_retvals.get("converged", True):
                raise RuntimeError("did not converge")
            params, ci, se, pv = res.params, res.conf_int(alpha=1 - settings.ci_level), res.bse, res.pvalues
            if not np.all(np.isfinite(se.to_numpy())) or (np.abs(params) > 15).any():
                raise RuntimeError("quasi-separation (infinite or huge coefficients / standard errors)")
            coefs = [{"term": k, "coef": float(params[k]), "se": float(se[k]), "ci_low": float(ci.loc[k, 0]),
                      "ci_high": float(ci.loc[k, 1]), "p_value": float(pv[k]), "odds_ratio": float(np.exp(params[k])),
                      "or_ci_low": float(np.exp(ci.loc[k, 0])), "or_ci_high": float(np.exp(ci.loc[k, 1]))}
                     for k in params.index]
            n_params = len(params)
            msg = "; ".join(msgs)
            if base["n_events"] < 10 * (n_params - 1):
                msg = (msg + "; " if msg else "") + (f"few events per parameter ({base['n_events']} events, "
                                                     f"{n_params - 1} predictors): interpret with caution")
            dropped = "court_level_ctl" not in f
            if dropped and not drop_reason:
                drop_reason = "the model with court level could not be estimated (see message)"
            return {**base, "status": "ok", "formula": f, "coefficients": coefs, "message": msg,
                    "court_level_counts": {str(k): int(v) for k, v in levels.items()},
                    "court_control_dropped": dropped and control, "court_control_drop_reason": drop_reason if dropped else "",
                    "reference_court_level": None if dropped else f.split("reference='")[1].split("'")[0]}
        except (PerfectSeparationError, PerfectSeparationWarning, ConvergenceWarning, np.linalg.LinAlgError,
                RuntimeError, ValueError) as exc:
            msgs.append(f"model '{f}' not estimable ({type(exc).__name__}: {exc})")
    return {**base, "status": "not_estimable", "formula": None, "coefficients": [], "message": "; ".join(msgs),
            "court_control_dropped": False, "court_control_drop_reason": ""}


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    attrition: pd.DataFrame
    main: dict[str, Any]
    restricted: dict[str, Any]
    crosstab: pd.DataFrame
    trend: pd.DataFrame
    regression: list[dict[str, Any]]
    robustness: pd.DataFrame
    trend_present: pd.DataFrame
    n_by_source: dict[str, int]
    notes: list[str] = field(default_factory=list)
    tags: dict[str, Any] = field(default_factory=dict)


def courts_present_throughout(t: pd.DataFrame, years: Sequence[int]) -> set[str]:
    """Courts (court_raw) with at least one coded decision in every listed year."""
    yrs = t["date"].dt.year
    sets = [set(t.loc[yrs == y, "court_raw"].dropna().astype(str)) for y in years]
    return set.intersection(*sets) if sets else set()


def run_analysis(table: pd.DataFrame, settings: AnalysisSettings, prior_attrition: pd.DataFrame | None = None,
                 stretch: bool = False) -> AnalysisResult:
    """Every spec-8 output as data (no file I/O)."""
    t_all = prepare_table(table, settings)
    n_excluded = int(t_all["not_a_decision"].sum())
    t = t_all[~t_all["not_a_decision"]].copy()   # D-045: excluded decisions never enter any rate
    lvl = settings.ci_level
    duty = t[t["states_duty"]]
    notes: list[str] = []
    main = rate_row("main", duty["mismatch"], "A has misrepresented/false_quote AND max B in {existence, citation}; "
                    "duty-stating decisions", lvl)
    rsub = duty[duty["support_error"]]
    restricted = rate_row("restricted", rsub["mismatch"], "same, among duty-stating decisions with misrepresented/false_quote", lvl)
    rob = [main, restricted]
    hand = duty[duty["source"] == "gold"]
    rob.append(rate_row("hand-coded only", hand["mismatch"], "main definition, source = gold", lvl))
    for cl in ("trial", "appellate"):
        sub = duty[duty["court_level"] == cl]
        rob.append(rate_row(f"{cl} courts", sub["mismatch"], f"main definition, court_level = {cl}", lvl))
    present = courts_present_throughout(t, settings.courts_present_years)
    tp = t[t["court_raw"].astype(str).isin(present)]
    rob.append(rate_row("courts present throughout", tp.loc[tp["states_duty"], "mismatch"],
                        f"main definition, courts with decisions in every year {list(settings.courts_present_years)}", lvl,
                        note=f"{len(present)} courts"))
    # Excluding LLM labels whose Variable B evidence was not found (D-030c)
    unres_b = duty["b_unresolved"] & (duty["source"] != "gold")
    rob.append(rate_row("excluding LLM labels with unresolved Variable B evidence", duty.loc[~unres_b, "mismatch"],
                        "main definition, rows whose Variable B is an LLM label with b_unresolved dropped "
                        "(source llm, or flagged_review taking B from the LLM)", lvl,
                        note=f"{int(unres_b.sum())} duty-stating decision(s) dropped"))
    # Excluding derivative decisions (D-036: later rulings about an earlier AI sanction)
    der = duty["derivative_decision"]
    rob.append(rate_row("excluding derivative decisions ([derivative_decision], D-036)", duty.loc[~der, "mismatch"],
                        "main definition, decisions tagged [derivative_decision] (rulebook S2) dropped", lvl,
                        note=f"{int(der.sum())} duty-stating decision(s) dropped"))
    # Mentioned duties count as duties (raw max B, ignoring the D-021d/D-028d rule)
    raw_duty = t[t["b_max_level"] != "none_stated"]
    rob.append(rate_row("mentioned duties count as duties (raw B)",
                        [bool(S.is_mismatch(c, m)) for c, m in zip(raw_duty["cats"], raw_duty["b_max_level"])],
                        "main definition on raw max B: a duty only mentioned (not imposed) counts as a duty", lvl,
                        note=f"{int(t['mentioned_only'].sum())} mentioned-only decision(s) added back"))
    # Charlotin 'Alleged' rows excluded (added in fix round 1; not in the proposal)
    if t["alleged_flag"].isna().all():
        rob.append({"variant": "Charlotin 'Alleged' rows excluded", "definition": "main definition, alleged != Yes",
                    "n": 0, "k": 0, "rate": math.nan, "ci_low": math.nan, "ci_high": math.nan,
                    "note": "not available: frame lacks Alleged flag"})
    else:
        al = duty[duty["alleged_flag"].map(lambda v: v is not True)]
        n_al = int(duty["alleged_flag"].map(lambda v: v is True).sum())
        n_unk = int(duty["alleged_flag"].isna().sum())
        rob.append(rate_row("Charlotin 'Alleged' rows excluded", al["mismatch"],
                            "main definition, Charlotin Alleged != Yes", lvl,
                            note=f"{n_al} Alleged duty-stating decision(s) dropped"
                                 + (f"; {n_unk} with no Alleged value kept" if n_unk else "")))
    regs = [logit_trend(t, settings, "main"),
            logit_trend(t[t["source"] == "gold"], settings, "hand-coded only"),
            logit_trend(tp, settings, "courts present throughout")]
    if stretch:
        # none_stated counted as mismatch (peer review point 2): all coded decisions
        ind = [m if sd else True for m, sd in zip(t["mismatch"], t["states_duty"])]
        rob.append(rate_row("stretch: none_stated as mismatch", ind, "all coded decisions; none_stated counts as mismatch", lvl))
        se = t["support_error"].to_numpy(bool)
        ind_r = [x for x, keep in zip(ind, se) if keep]
        rob.append(rate_row("stretch: none_stated as mismatch, restricted", ind_r,
                            "decisions with misrepresented/false_quote; none_stated counts as mismatch", lvl))
        # strict (explicit duties only); lenient = main
        strict = t.apply(lambda r: effective_b(r, settings.mentioned_counts_as_duty, strict=True)[0], axis=1)
        sm = [bool(S.is_mismatch(c, m)) for c, m in zip(t["cats"], strict) if m != "none_stated"]
        rob.append(rate_row("stretch: strict (explicit duties only)", sm,
                            "main definition; inferred duties treated as none_stated", lvl,
                            note=f"{int((strict == 'none_stated').sum() - (~t['states_duty']).sum())} inferred-duty decisions dropped"))
        rob.append(rate_row("stretch: lenient (explicit + inferred)", duty["mismatch"], "same as main", lvl))
        cm = [S.is_mismatch_catch_matrix(c, ch) for c, ch in zip(duty["cats"], duty["eff_checks"])]
        rob.append(rate_row("stretch: catch-matrix", [bool(x) for x in cm],
                            "mismatch unless every core error is caught by a prescribed check", lvl))
        nm = duty[~duty["party_mixed"]]
        rob.append(rate_row("stretch: mixed-party rows excluded", nm["mismatch"], "main definition, party_mixed = False", lvl))
    n_by_source = {s: int((t["source"] == s).sum()) for s in SOURCES}
    none_raw = t["b_max_level"] == "none_stated"
    tags = {"n_coded": int(len(t)),
            "n_derivative_decision": int(t["derivative_decision"].sum()),
            "n_none_stated": int(none_raw.sum()),
            "n_duty_implied_only_among_none_stated": int((t["duty_implied_only"] & none_raw).sum()),
            "n_duty_implied_only_not_none_stated": int((t["duty_implied_only"] & ~none_raw).sum())}
    if tags["n_duty_implied_only_not_none_stated"]:
        notes.append(f"{tags['n_duty_implied_only_not_none_stated']} decision(s) are tagged [duty_implied_only] but their "
                     "final Variable B is not none_stated (the tag applies only to none_stated); check the tags.")
    n_a_unres = int((t["a_unresolved"] & (t["source"] == "llm")).sum())
    if n_a_unres:
        notes.insert(0, f"FLAGGED REVIEW INCOMPLETE: {n_a_unres} LLM-labelled decision(s) still have unresolved Variable A "
                        "evidence (a_*_unresolved) and no flagged-review gold; their Variable A is the LLM's unverified "
                        "label. Complete the flagged review (scripts/09 --set flagged_review --a-only) and re-run.")
    if not settings.mentioned_counts_as_duty and int(t["mentioned_only"].sum()):
        notes.append(f"{int(t['mentioned_only'].sum())} decision(s) with a duty only mentioned (not imposed) are treated as "
                     "none_stated (spec 4: only imposed duties count).")
    dropped = [r["model"] for r in regs if r.get("court_control_dropped")]
    if dropped:
        notes.insert(0, "COURT-LEVEL CONTROL DROPPED in: " + "; ".join(
            f"{r['model']} ({r['court_control_drop_reason']})" for r in regs if r.get("court_control_dropped")))
    nodate = int((t["states_duty"] & t["t"].isna()).sum())
    if nodate:
        notes.append(f"{nodate} duty-stating decision(s) have no date in {settings.period_start}..{settings.period_end} "
                     "and are excluded from the trend and the regressions.")
    return AnalysisResult(
        attrition=attrition_table(t, prior_attrition, settings, n_excluded=n_excluded),
        main=main, restricted=restricted, crosstab=crosstab(t),
        trend=trend_table(t, settings), regression=regs, robustness=pd.DataFrame(rob),
        trend_present=trend_table(tp, settings), n_by_source=n_by_source, notes=notes, tags=tags,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _pct(r: Mapping[str, Any]) -> str:
    if not r["n"]:
        return f"undefined (n = 0)"
    return f"{r['rate']:.1%} (95% Wilson CI {r['ci_low']:.1%} to {r['ci_high']:.1%}; k = {r['k']}, n = {r['n']})"


def regression_frame(regs: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in regs:
        if r["status"] != "ok":
            rows.append({"model": r["model"], "status": r["status"], "n": r["n"], "n_events": r["n_events"],
                         "formula": r["formula"], "term": None, "message": r["message"]})
            continue
        for c in r["coefficients"]:
            rows.append({"model": r["model"], "status": r["status"], "n": r["n"], "n_events": r["n_events"],
                         "formula": r["formula"], **c, "message": r["message"]})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    def cell(v: Any) -> str:
        if v is None or v is pd.NA:
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(float(v)) else format(float(v), floatfmt)
        return str(v).replace("|", "/")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def render_summary(res: AnalysisResult, settings: AnalysisSettings, stretch: bool) -> str:
    L = ["# Analysis summary", ""]
    dropped = [r for r in res.regression if r.get("court_control_dropped")]
    if dropped:
        L += ["> **WARNING: court-level control dropped** in the regression for: "
              + "; ".join(f"{r['model']} ({r['court_control_drop_reason']})" for r in dropped)
              + ". Those models estimate mismatch ~ time only (D-028c).", ""]
    for x in res.notes:
        if x.startswith("FLAGGED REVIEW INCOMPLETE"):
            L += [f"> **WARNING: {x}**", ""]
    L += [f"Labelled decisions by source: " + ", ".join(f"{k} n = {v}" for k, v in res.n_by_source.items()) + ".",
          f"Duty-stating decisions (main analysis population): n = {res.main['n']}. "
          "A duty only mentioned (not imposed) counts as none_stated "
          f"(mentioned_counts_as_duty = {settings.mentioned_counts_as_duty}; D-021d, D-028d).", ""]
    L += ["## Attrition", "", md_table(res.attrition), ""]
    tg = res.tags
    if tg:
        L += [f"Courts leaving the duty implicit (D-036, [duty_implied_only]): {tg['n_duty_implied_only_among_none_stated']} of "
              f"n = {tg['n_none_stated']} decisions coded none_stated are tagged `[duty_implied_only]` (descriptive count, "
              "no test). "
              f"Derivative decisions (`[derivative_decision]`, rulebook S2): {tg['n_derivative_decision']} of "
              f"n = {tg['n_coded']} coded decisions.", ""]
    L += ["## Main result", "", f"- Mismatch rate: {_pct(res.main)}.",
          f"- Restricted mismatch rate (among decisions with misrepresented/false_quote): {_pct(res.restricted)}.", "",
          "## Cross-tabulation (error category x max prescribed check; counts)", "",
          md_table(res.crosstab), "",
          "Rows overlap (a decision can have several categories); `all decisions` counts each once. "
          "`none_stated` is outside the main analysis.", ""]
    L += ["## Trend", "",
          f"Periods: quarters {settings.period_start[:4]}-{settings.period_end[:4]}. Merging rule (D-028b): if either "
          f"quarter of a half-year (Q1+Q2 or Q3+Q4) has fewer than {settings.min_n_per_quarter} duty-stating decisions, "
          "BOTH quarters are merged into that half-year, so a quarter can be merged because its partner is small and "
          "periods never overlap. `low_n` marks periods still below the minimum after merging.", ""]
    if len(res.trend):
        cols = ["period", "n", "low_n", "k_support_error", "share_support_error", "k_existence_or_citation_only",
                "share_existence_or_citation_only", "k_mismatch", "share_mismatch"]
        L += [md_table(res.trend[cols]), ""]
    else:
        L += ["No dated duty-stating decisions.", ""]
    L += ["### Logistic regression: mismatch ~ time (quarters) + court level", "",
          f"Configured reference court level: `{settings.reference_court_level}` (D-028c). "
          "Each model below states the reference it actually used.", ""]
    for r in res.regression:
        flag = " **[court-level control dropped]**" if r.get("court_control_dropped") else ""
        if r["status"] == "ok":
            ref_used = r.get("reference_court_level")
            flag += f" (reference court level: `{ref_used}`)" if ref_used else " (no court-level term)"
        L.append(f"**{r['model']}**{flag} (n = {r['n']}, events = {r['n_events']}): " +
                 (f"`{r['formula']}`" if r["status"] == "ok" else "not estimable") +
                 (f". {r['message']}" if r["message"] else ""))
        for c in r["coefficients"]:
            L.append(f"- {c['term']}: coef {c['coef']:.3f} (95% CI {c['ci_low']:.3f} to {c['ci_high']:.3f}), "
                     f"OR {c['odds_ratio']:.3f}, p = {c['p_value']:.3g}")
        L.append("")
    L += ["## Robustness", "", "| variant | definition | rate | 95% CI | k | n | note |", "|---|---|---|---|---|---|---|"]
    for r in res.robustness.to_dict("records"):
        rate = ("not available" if str(r["note"]).startswith("not available") else "undefined") if not r["n"] else f"{r['rate']:.1%}"
        ci = "" if not r["n"] else f"{r['ci_low']:.1%} to {r['ci_high']:.1%}"
        L.append(f"| {r['variant']} | {r['definition']} | {rate} | {ci} | {r['k']} | {r['n']} | {r['note']} |")
    if not stretch:
        L += ["", "Stretch robustness checks were not run (use `--stretch`)."]
    if len(res.trend_present):
        L += ["", f"### Trend, courts present in every year {list(settings.courts_present_years)}", "",
              md_table(res.trend_present[["period", "n", "k_mismatch", "share_mismatch"]])]
    if res.notes:
        L += ["", "## Notes", ""] + [f"- {x}" for x in res.notes]
    return "\n".join(L) + "\n"


def write_outputs(res: AnalysisResult, out_dir: Path, settings: AnalysisSettings, stretch: bool) -> list[Path]:
    """Write CSV/JSON/PNG/MD outputs; returns the paths written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def save_csv(df: pd.DataFrame, name: str, d: Path = out_dir) -> None:
        p = d / name
        df.to_csv(p, index=False)
        paths.append(p)

    save_csv(res.attrition, "attrition.csv")
    save_csv(res.crosstab, "crosstab.csv")
    save_csv(res.trend, "trend.csv")
    save_csv(res.trend_present, "trend_courts_present.csv")
    save_csv(regression_frame(res.regression), "regression.csv")
    save_csv(res.robustness, "robustness.csv")
    p = out_dir / "results.json"
    p.write_text(json.dumps({"main": res.main, "restricted": res.restricted, "n_by_source": res.n_by_source,
                             "notes_tags": res.tags, "regression": res.regression, "notes": res.notes}, indent=2, default=_json_default))
    paths.append(p)

    # Figure 1: trend shares
    if len(res.trend):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(res.trend))
        for col, lab in (("support_error", "misrepresented or false quote"),
                         ("existence_or_citation_only", "prescribes only existence/citation"),
                         ("mismatch", "mismatch")):
            ax.plot(x, res.trend[f"share_{col}"], marker="o", label=lab)
        ax.set_xticks(x, [f"{p}\nn={n}" for p, n in zip(res.trend["period"], res.trend["n"])], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("share of duty-stating decisions")
        ax.legend(fontsize=8)
        ax.set_title("Trend by period")
        fig.tight_layout()
        fig.savefig(fig_dir / "trend.png", dpi=150)
        plt.close(fig)
        paths.append(fig_dir / "trend.png")
        save_csv(res.trend, "trend.csv", fig_dir)

    # Figure 2: cross-tab heatmap (duty-stating columns)
    ct = res.crosstab.set_index("error_category")[list(S.VARIABLE_B_CHECKS)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(ct.to_numpy(), cmap="Blues")
    ax.set_xticks(range(ct.shape[1]), ct.columns)
    ax.set_yticks(range(ct.shape[0]), ct.index, fontsize=8)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, int(ct.iat[i, j]), ha="center", va="center", fontsize=8)
    ax.set_xlabel("max prescribed check")
    ax.set_title(f"Error category x max prescribed check (n = {res.main['n']} duty-stating)")
    fig.tight_layout()
    fig.savefig(fig_dir / "crosstab.png", dpi=150)
    plt.close(fig)
    paths.append(fig_dir / "crosstab.png")
    save_csv(ct.reset_index(), "crosstab.csv", fig_dir)

    # Figure 3: rates with CIs
    rb = res.robustness[res.robustness["n"] > 0]
    if len(rb):
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(rb) + 1.2))
        y = np.arange(len(rb))[::-1]
        ax.errorbar(rb["rate"], y, xerr=[rb["rate"] - rb["ci_low"], rb["ci_high"] - rb["rate"]], fmt="o", capsize=3)
        ax.set_yticks(y, [f"{v} (n={n})" for v, n in zip(rb["variant"], rb["n"])], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("mismatch rate (95% Wilson CI)")
        fig.tight_layout()
        fig.savefig(fig_dir / "rates.png", dpi=150)
        plt.close(fig)
        paths.append(fig_dir / "rates.png")
        save_csv(rb, "rates.csv", fig_dir)

    p = out_dir / "summary.md"
    p.write_text(render_summary(res, settings, stretch))
    paths.append(p)
    return paths


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
