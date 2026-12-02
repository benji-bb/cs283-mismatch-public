"""Reconciliation into the gold set (spec section 6.2; D-010, D-011a).

* Core Variable A (fabricated / misrepresented / false_quote) comes ONLY from the
  Charlotin overrule rule, applied mechanically per decision x category with
  :func:`mismatch.schemas.overrule` (final = Charlotin unless both coders reject).
* Every other field comes from the coders' Step-1 (blind) labels: the agreed value
  where they agree, or the resolution written into ``disagreements.csv`` (by
  discussion) where they disagree or a coder amended the field after reveal.
* The function refuses to build anything while a required resolution is missing.

``a_only=True`` (for the ``flagged_review`` set, where only Variable A is under review)
skips the non-A fields: they are left empty and ``resolution_source`` is ``"a_only"``.
If Step-1 tables are given, their evidence still fills ``supporting_sentence``.

``derivative_decision`` / ``duty_implied_only`` (D-036) are True when EITHER coder's
latest blind Step-1 ``notes`` contain ``[derivative_decision]`` / ``[duty_implied_only]``
(:func:`notes_tags`). They are flags, not resolvable fields: no discussion is needed.
In ``a_only`` mode they come from the Step-1 tables when given, else False.

``states_duty`` and ``mismatch`` in the gold set use the EFFECTIVE max B
(:func:`schemas.effective_max_b`: a mentioned-only duty counts as none_stated unless
``mentioned_counts_as_duty``; D-021d, D-028d). ``b_max_level`` stays the raw coded max.

D-011a fallback ("code Variable A ourselves")
---------------------------------------------
If more than 20% of decision-category pairs are overruled, D-011a replaces the overrule
rule: both coders code Variable A for every decision and disagreements are resolved by
discussion. That is a SEPARATE mode, ``a_by_discussion=True`` (scripts/09
``--a-by-discussion``). It is refused unless the trigger is exceeded. In that mode the
core Variable A disagreements in ``disagreements.csv`` (reason ``variable_a_for_review``)
must be resolved too, and gold Variable A comes from the agreed / resolved Step-1
labels. The override log is still written with the overrule rule's values for
transparency, and the summary counts where the two differ.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

from mismatch import schemas as S
from mismatch.agreement import (
    CORE_A_COLS, NA_TOKEN, RESOLVABLE_FIELDS, build_disagreements, check_same_ids,
    normalize_label_table, _as_list, _sorted_list,
)


#: Notes tags (D-036; rulebook S2 and B1, added automatically by schemas.simple_step1) -> gold column.
NOTES_TAGS: tuple[str, ...] = ("derivative_decision", "duty_implied_only")
_TAG_RE = {t: re.compile(r"\[\s*" + t + r"\s*\]", re.IGNORECASE) for t in NOTES_TAGS}


def notes_tags(notes: Any) -> dict[str, bool]:
    """Which D-036 tags appear in a Step-1 ``notes`` string.

    Matching is case-insensitive, tolerates spaces inside the brackets, and works
    anywhere in the text and in any order (``[Duty_Implied_Only] ... [derivative_decision]``).
    Blank / missing notes give all False.
    """
    s = "" if notes is None or (isinstance(notes, float) and math.isnan(notes)) else str(notes)
    return {t: bool(rx.search(s)) for t, rx in _TAG_RE.items()}


def _tags_either(d: str, tables: tuple[pd.DataFrame | None, ...]) -> dict[str, bool]:
    """OR of the tags over the coders' Step-1 notes for decision ``d`` (absent table/row = no tag)."""
    out = {t: False for t in NOTES_TAGS}
    for bt in tables:
        if bt is not None and d in bt.index and "notes" in bt.columns:
            for t, v in notes_tags(bt.loc[d, "notes"]).items():
                out[t] = out[t] or v
    return out


#: D-045: a gold decision is excluded (rulebook S1) only if BOTH coders answered S1 = Yes.
NOT_A_DECISION_RE = re.compile(r"\[\s*not_a_decision\s*\]", re.IGNORECASE)
#: D-046: field name for a resolution row that overrides the D-045 exclusion rule.
S1_OVERRIDE_FIELD = "s1_excluded"


def _excluded_by(d: str, tables: tuple[pd.DataFrame | None, ...]) -> list[bool]:
    """Per coder table: did that coder's Step-1 notes carry ``[not_a_decision]`` for ``d``?"""
    out = []
    for bt in tables:
        notes = bt.loc[d, "notes"] if bt is not None and d in bt.index and "notes" in bt.columns else ""
        s = "" if notes is None or (isinstance(notes, float) and math.isnan(notes)) else str(notes)
        out.append(bool(NOT_A_DECISION_RE.search(s)))
    return out


class UnresolvedDisagreements(RuntimeError):
    """Raised when required resolutions are missing or invalid."""


class FallbackNotAllowed(UnresolvedDisagreements):
    """``a_by_discussion`` requested but the D-011a trigger is not exceeded."""


@dataclass
class ReconcileResult:
    gold: pd.DataFrame
    override_log: pd.DataFrame
    summary: dict[str, Any]


# ---------------------------------------------------------------------------
# Resolution parsing
# ---------------------------------------------------------------------------


def parse_resolution(field: str, text: str, coder_values: Mapping[str, Any]) -> Any:
    """Parse a coder-written resolution for ``field`` into a typed value.

    ``text`` may be ``=<coder_id>`` (take that coder's Step-1 value), ``NA`` (empty /
    not applicable), a JSON list or ';'-separated list for list fields, true/false for
    booleans, or a vocabulary value. Raises ``ValueError`` with a readable message.
    """
    s = str(text).strip()
    if s.startswith("="):
        cid = s[1:].strip()
        if cid not in coder_values:
            raise ValueError(f"'{s}': unknown coder (use one of {['=' + c for c in coder_values]})")
        return coder_values[cid]
    if field in ("b_checks", "b_duty_source", "sanction_type"):
        order = {"b_checks": S.VARIABLE_B_LEVELS, "b_duty_source": S.DUTY_SOURCES, "sanction_type": S.SANCTION_TYPES}[field]
        vals = _sorted_list(_as_list(s), order)
        if field == "b_checks":
            vals = vals or ["none_stated"]
            if "none_stated" in vals and len(vals) > 1:
                raise ValueError("none_stated cannot be combined with other checks")
        if field == "sanction_type" and not vals:
            raise ValueError("sanction_type needs at least one value")
        return vals
    if field in ("a_other", "a_cannot_determine", "ai_disclosure_flag") or field in CORE_A_COLS:
        low = s.lower()
        if low in ("true", "yes", "1", "y"):
            return True
        if low in ("false", "no", "0", "n"):
            return False
        raise ValueError(f"'{s}' is not true/false")
    if field == "b_explicitness":
        if s.upper() == NA_TOKEN:
            return None
        if s not in S.EXPLICITNESS:
            raise ValueError(f"'{s}' not in {list(S.EXPLICITNESS)} or {NA_TOKEN}")
        return s
    if field == "b_imposed_or_mentioned":
        if s.upper() == NA_TOKEN:
            return None
        if s not in S.IMPOSED_OR_MENTIONED:
            raise ValueError(f"'{s}' not in {list(S.IMPOSED_OR_MENTIONED)} or {NA_TOKEN}")
        return s
    if field == "ai_tool_confirmed":
        return "" if s.upper() == NA_TOKEN else s
    raise ValueError(f"field {field!r} is not resolvable")


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


def _gold_consistency(row: Mapping[str, Any], simple_form: bool = False) -> list[str]:
    """Problems with a reconciled row (Variable B internal consistency, A exclusivity).

    ``simple_form``: both coders used the simple form (D-041), which does not record
    explicitness, duty source or sanction type, so those are not required.
    """
    p: list[str] = []
    mx = S.max_b_level(row["b_checks"])
    if S.states_duty(mx):
        if row["b_explicitness"] not in S.EXPLICITNESS and not simple_form:
            p.append("b_explicitness must be explicit/inferred when a duty is stated")
        if row["b_imposed_or_mentioned"] not in S.IMPOSED_OR_MENTIONED:
            p.append("b_imposed_or_mentioned must be imposed/mentioned when a duty is stated")
        if not row["b_duty_source"] and not simple_form:
            p.append("b_duty_source must be non-empty when a duty is stated")
    else:
        if row["b_explicitness"] is not None or row["b_imposed_or_mentioned"] is not None or row["b_duty_source"]:
            p.append("b_checks is none_stated but explicitness/imposed/duty_source are set (resolve them to NA)")
    if not row["sanction_type"] and not simple_form:
        p.append("sanction_type is empty")
    return p


def _simple_form_decision(d: str, tables: tuple[pd.DataFrame, ...]) -> bool:
    """True if no coder recorded a sanction type for ``d``.

    The full form requires a sanction type on every record, so a decision where both
    coders left it empty was coded on the simple form (D-041).
    """
    return all(not (bt.loc[d, "sanction_type"] if d in bt.index else []) for bt in tables)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def reconcile(
    set_name: str,
    blind_1: pd.DataFrame | None,
    blind_2: pd.DataFrame | None,
    charl_1: pd.DataFrame,
    charl_2: pd.DataFrame,
    resolutions: pd.DataFrame | None,
    *,
    coder_1: str,
    coder_2: str,
    amend_1: pd.DataFrame | None = None,
    amend_2: pd.DataFrame | None = None,
    frame_charlotin: pd.DataFrame | None = None,
    overrule_trigger: float = 0.20,
    a_only: bool = False,
    mentioned_counts_as_duty: bool = False,
    a_by_discussion: bool = False,
    trigger_exceeded: bool | None = None,
) -> ReconcileResult:
    """Build gold labels, the override log and the override summary.

    Parameters
    ----------
    blind_1, blind_2: label tables of the two coders' latest ``blind`` records
        (:func:`agreement.records_to_table`). May be None only with ``a_only``.
    charl_1, charl_2: Step-2 tables (:func:`agreement.charlotin_table`).
    resolutions: the filled ``disagreements.csv`` (columns decision_id, field,
        resolution, resolution_rationale at least). Required rows are recomputed from
        the label tables, so a stale or partial file cannot slip through.
    amend_1, amend_2: label tables of latest ``amend`` records (optional).
    frame_charlotin: optional frame rows (decision_id + charlotin_<cat>) to cross-check
        the Charlotin values shown to coders.
    overrule_trigger: D-011a threshold (reported; it also gates ``a_by_discussion``).
    a_only: reconcile Variable A only (flagged_review); Step-1 tables optional and used
        only for ``supporting_sentence``.
    mentioned_counts_as_duty: config ``analysis.mentioned_counts_as_duty`` (default
        False); drives the effective max B behind ``states_duty``/``mismatch``.
    a_by_discussion: D-011a fallback mode (see module docstring). Refused with
        :class:`FallbackNotAllowed` unless the trigger is exceeded.
    trigger_exceeded: override for the trigger check in ``a_by_discussion`` mode: the
        result for the whole validation set when this call covers one batch of it
        (D-042: the rate on validation30 + top-ups together). None = use this set's own
        overrule rate.

    Raises :class:`UnresolvedDisagreements` listing every missing/invalid resolution.
    Non-blocking findings are returned in ``summary["warnings"]``:
    resolutions written on core Variable A rows (ignored per D-010 unless
    ``a_by_discussion``) and decisions with ``a_cannot_determine`` alongside a core
    category in the final labels.
    """
    if a_by_discussion and a_only:
        raise ValueError("a_by_discussion and a_only cannot be combined")
    problems: list[str] = []
    ids = sorted(set(charl_1["decision_id"].astype(str)))
    problems += check_same_ids(charl_1["decision_id"], charl_2["decision_id"], coder_1, coder_2)
    b1 = b2 = None
    if not a_only:
        if blind_1 is None or blind_2 is None:
            raise ValueError("Step-1 label tables are required unless a_only=True")
        b1 = normalize_label_table(blind_1, mentioned_counts_as_duty).set_index("decision_id", drop=False)
        b2 = normalize_label_table(blind_2, mentioned_counts_as_duty).set_index("decision_id", drop=False)
        problems += check_same_ids(b1.index, b2.index, coder_1, coder_2)
        problems += check_same_ids(b1.index, ids, f"{coder_1} Step 1", f"{coder_1} Step 2")
    else:
        # A-only: Step-1 tables, when present, only supply the supporting sentences
        if blind_1 is not None and len(blind_1):
            b1 = normalize_label_table(blind_1, mentioned_counts_as_duty).set_index("decision_id", drop=False)
        if blind_2 is not None and len(blind_2):
            b2 = normalize_label_table(blind_2, mentioned_counts_as_duty).set_index("decision_id", drop=False)
    if problems:
        raise UnresolvedDisagreements("decision sets do not match:\n  " + "\n  ".join(problems))

    c1 = charl_1.astype({"decision_id": str}).set_index("decision_id")
    c2 = charl_2.astype({"decision_id": str}).set_index("decision_id")

    # Charlotin value consistency
    for d in ids:
        for c in S.CORE_CATEGORIES:
            v1, v2 = bool(c1.loc[d, f"{c}_charlotin_value"]), bool(c2.loc[d, f"{c}_charlotin_value"])
            if v1 != v2:
                problems.append(f"{d}/{c}: Charlotin value shown differs between coders ({v1} vs {v2})")
    if frame_charlotin is not None:
        fr = frame_charlotin.astype({"decision_id": str}).set_index("decision_id")
        for d in ids:
            if d not in fr.index:
                problems.append(f"{d}: not in the frame")
                continue
            for c in S.CORE_CATEGORIES:
                if bool(fr.loc[d, f"charlotin_{c}"]) != bool(c1.loc[d, f"{c}_charlotin_value"]):
                    problems.append(f"{d}/{c}: Charlotin value in submissions differs from frame.parquet")
    if problems:
        raise UnresolvedDisagreements("Charlotin values are inconsistent:\n  " + "\n  ".join(problems))

    # Override log and summary by the overrule rule (always computed: it decides the
    # D-011a trigger and is written for transparency even in a_by_discussion mode)
    warnings_out: list[str] = []
    log_rows: list[dict[str, Any]] = []
    overrule_a: dict[str, dict[str, bool]] = {}
    for d in ids:
        overrule_a[d] = {}
        for c in S.CORE_CATEGORIES:
            cv = bool(c1.loc[d, f"{c}_charlotin_value"])
            j1, j2 = c1.loc[d, f"{c}_judgment"], c2.loc[d, f"{c}_judgment"]
            final = S.overrule(cv, j1, j2)
            overrule_a[d][c] = final
            ev = []
            for nm, bt in ((coder_1, b1), (coder_2, b2)):
                if bt is not None and d in bt.index:
                    sent = str(bt.loc[d, f"a_evidence_{c}"] or "").strip()
                    if sent:
                        ev.append(f"{nm}: {sent}")
            nrej = int(j1 == "reject") + int(j2 == "reject")
            log_rows.append({
                "decision_id": d, "set": set_name, "category": c, "charlotin_value": cv,
                "coder1_id": coder_1, "coder1_judgment": j1, "coder1_rationale": c1.loc[d, f"{c}_rationale"],
                "coder2_id": coder_2, "coder2_judgment": j2, "coder2_rationale": c2.loc[d, f"{c}_rationale"],
                "n_reject": nrej, "final_value": final, "overruled": final != cv,
                "supporting_sentence": " | ".join(ev),
            })
    log = pd.DataFrame(log_rows, columns=list(S.OVERRIDE_LOG_COLUMNS))
    summary = override_summary(log, set_name, overrule_trigger)
    if a_by_discussion:
        exceeded = summary["overall"]["trigger_exceeded"] if trigger_exceeded is None else bool(trigger_exceeded)
        if not exceeded:
            raise FallbackNotAllowed(
                f"--a-by-discussion (D-011a fallback) is only allowed when more than {overrule_trigger:.0%} of "
                f"decision-category pairs are overruled; {set_name}: {summary['overall']['both_reject_overruled']} of "
                f"{summary['overall']['pairs']} pairs"
                + ("" if trigger_exceeded is None else " (trigger on validation30 + top-ups not exceeded)") + ".")

    # Resolutions (non-A fields; plus core A in a_by_discussion mode)
    resolved: dict[tuple[str, str], tuple[Any, str]] = {}
    s1_override: dict[str, bool] = {}
    required = pd.DataFrame()
    res_map: dict[tuple[str, str], tuple[str, str]] = {}
    if resolutions is not None and len(resolutions):
        for r in resolutions.fillna("").astype(str).to_dict("records"):
            res_map[(r["decision_id"], r["field"])] = (r.get("resolution", "").strip(), r.get("resolution_rationale", "").strip())
    ids_set = set(ids)
    ignored_core_a = sorted(f"{d} / {f}" for (d, f), (txt, _) in res_map.items()
                            if f in CORE_A_COLS and txt and d in ids_set)
    if ignored_core_a and not a_by_discussion:
        warnings_out.append(
            f"{len(ignored_core_a)} resolution(s) were written on core Variable A rows and are IGNORED: gold core "
            "Variable A comes only from the overrule rule (D-010). Rows: " + "; ".join(ignored_core_a))
    if not a_only:
        required = build_disagreements(b1.reset_index(drop=True), b2.reset_index(drop=True), name_1=coder_1, name_2=coder_2,
                                       amend_1=amend_1, amend_2=amend_2)
        if a_by_discussion:
            required = required[required["resolution_required"].astype(bool) | required["field"].isin(CORE_A_COLS)]
        else:
            required = required[required["resolution_required"].astype(bool)]
        for r in required.to_dict("records"):
            key = (r["decision_id"], r["field"])
            text, why = res_map.get(key, ("", ""))
            if not text:
                problems.append(f"{key[0]} / {key[1]}: no resolution ({coder_1}={r['coder1_value']}, {coder_2}={r['coder2_value']})")
                continue
            try:
                val = parse_resolution(key[1], text, {coder_1: b1.loc[key[0], key[1]], coder_2: b2.loc[key[0], key[1]]})
            except ValueError as exc:
                problems.append(f"{key[0]} / {key[1]}: invalid resolution {text!r}: {exc}")
                continue
            resolved[key] = (val, why)
        # D-049: in a_by_discussion mode a resolution may also be written on a core Variable A
        # row where the coders agreed (e.g. both excluded blind, but the decision is in scope).
        if a_by_discussion:
            for (d, f), (txt, why) in res_map.items():
                if f in CORE_A_COLS and d in ids_set and txt and (d, f) not in resolved:
                    if not why:
                        problems.append(f"{d} / {f}: a resolution_rationale is required")
                        continue
                    try:
                        resolved[(d, f)] = (parse_resolution(f, txt, {coder_1: b1.loc[d, f], coder_2: b2.loc[d, f]}), why)
                    except ValueError as exc:
                        problems.append(f"{d} / {f}: invalid resolution {txt!r}: {exc}")
        # D-046: an optional row with field `s1_excluded` (true/false) overrides the
        # both-coders exclusion rule (D-045) for that decision, e.g. when both coders
        # excluded blind but the discussion finds the decision in scope.
        for (d, f), (txt, why) in res_map.items():
            if f != S1_OVERRIDE_FIELD or d not in ids_set or not txt:
                continue
            low = txt.lower()
            if low not in ("true", "false"):
                problems.append(f"{d} / {S1_OVERRIDE_FIELD}: invalid resolution {txt!r}: use true or false")
            elif not why:
                problems.append(f"{d} / {S1_OVERRIDE_FIELD}: a resolution_rationale is required")
            else:
                s1_override[d] = low == "true"
        if problems:
            raise UnresolvedDisagreements(
                f"{len(problems)} disagreement(s) unresolved or invalid in {set_name}; fill `resolution` in "
                f"results/agreement/{set_name}/disagreements.csv (for a top-up: results/agreement/validation30/):\n  "
                + "\n  ".join(problems))

    gold_rows: list[dict[str, Any]] = []
    excluded_one_coder: list[str] = []
    n_a_differs = 0
    for d in ids:
        row: dict[str, Any] = {"decision_id": d, "set": set_name}
        tags = _tags_either(d, (b1, b2))
        excl = _excluded_by(d, (b1, b2))
        tags["not_a_decision"] = all(excl) and bool(excl)
        if any(excl) and not all(excl):
            excluded_one_coder.append(d)
        if d in s1_override:
            tags["not_a_decision"] = s1_override[d]
        for c in S.CORE_CATEGORIES:
            if a_by_discussion:
                fld = f"a_{c}"
                val = resolved[(d, fld)][0] if (d, fld) in resolved else bool(b1.loc[d, fld])
                row[fld] = bool(val)
                n_a_differs += int(bool(val) != overrule_a[d][c])
            else:
                row[f"a_{c}"] = overrule_a[d][c]
        if a_only:
            row.update(a_other=None, a_cannot_determine=None, b_checks=None, b_max_level=None, b_explicitness=None,
                       b_imposed_or_mentioned=None, b_duty_source=None, sanction_type=None, ai_disclosure_flag=None,
                       ai_tool_confirmed=None, states_duty=None, mismatch=None,
                       restricted_eligible=S.has_support_error([c for c in S.CORE_CATEGORIES if row[f"a_{c}"]]),
                       resolution_source="a_only")
        else:
            used_discussion = False
            vals: dict[str, Any] = {}
            for fld in RESOLVABLE_FIELDS:
                if (d, fld) in resolved:
                    vals[fld] = resolved[(d, fld)][0]
                    used_discussion = True
                else:
                    vals[fld] = b1.loc[d, fld]
            if a_by_discussion and any((d, f) in resolved for f in CORE_A_COLS):
                used_discussion = True
            for fld in ("b_explicitness", "b_imposed_or_mentioned"):
                if _blank(vals[fld]):
                    vals[fld] = None
            cons = _gold_consistency(vals, simple_form=_simple_form_decision(d, (b1, b2)))
            if cons:
                problems += [f"{d}: {p}" for p in cons]
            cats = [c for c in S.CORE_CATEGORIES if row[f"a_{c}"]]
            if vals["a_other"]:
                cats.append("other")
            mx = S.max_b_level(vals["b_checks"])
            eff = S.effective_max_b(vals["b_checks"], vals["b_imposed_or_mentioned"], mentioned_counts_as_duty)
            row.update(
                a_other=bool(vals["a_other"]), a_cannot_determine=bool(vals["a_cannot_determine"]),
                b_checks=json.dumps(list(vals["b_checks"])), b_max_level=mx,
                b_explicitness=vals["b_explicitness"], b_imposed_or_mentioned=vals["b_imposed_or_mentioned"],
                b_duty_source=json.dumps(list(vals["b_duty_source"])), sanction_type=json.dumps(list(vals["sanction_type"])),
                ai_disclosure_flag=bool(vals["ai_disclosure_flag"]), ai_tool_confirmed=str(vals["ai_tool_confirmed"] or ""),
                states_duty=S.states_duty(eff), mismatch=S.is_mismatch(cats, eff),
                restricted_eligible=S.has_support_error(cats),
                resolution_source="discussion" if used_discussion else "agreement",
            )
        row.update(tags)
        gold_rows.append(row)
    if problems:
        raise UnresolvedDisagreements("reconciled labels are inconsistent; fix the resolutions:\n  " + "\n  ".join(problems))

    gold = pd.DataFrame(gold_rows, columns=list(S.GOLD_COLUMNS))
    gold["mismatch"] = gold["mismatch"].astype(object)
    cd_core = [r["decision_id"] for r in gold_rows
               if r.get("a_cannot_determine") and any(r[f"a_{c}"] for c in S.CORE_CATEGORIES)]
    if cd_core:
        warnings_out.append(
            f"{len(cd_core)} decision(s) have a_cannot_determine = True together with a core Variable A category "
            "(the overrule rule sets core A independently of cannot_determine); review, not blocking: " + ", ".join(cd_core))
    summary["n_decisions"] = len(ids)
    summary["n_resolved_fields"] = len(resolved)
    summary["a_only"] = a_only
    summary["a_source"] = "discussion (D-011a fallback)" if a_by_discussion else "overrule rule (D-010)"
    summary["n_gold_a_differs_from_overrule"] = n_a_differs if a_by_discussion else 0
    summary["ignored_core_a_resolutions"] = [] if a_by_discussion else ignored_core_a
    summary["cannot_determine_with_core_a"] = cd_core
    summary["mentioned_counts_as_duty"] = bool(mentioned_counts_as_duty)
    summary["notes_tags"] = {t: int(sum(bool(r[t]) for r in gold_rows)) for t in NOTES_TAGS}
    summary["n_not_a_decision"] = int(sum(bool(r["not_a_decision"]) for r in gold_rows))
    summary["excluded_by_one_coder_only"] = excluded_one_coder   # D-045: kept in the analysis; listed for review
    summary["warnings"] = warnings_out
    return ReconcileResult(gold=gold, override_log=log, summary=summary)


def override_summary(log: pd.DataFrame, set_name: str, trigger: float = 0.20) -> dict[str, Any]:
    """Counts both-accept / one-reject / both-reject per category and the overrule rate (D-011a).

    For the gate set the log covers validation30 + every top-up (D-042), so the rate
    decides the D-011a trigger on the whole validation set.
    """
    out: dict[str, Any] = {"set": set_name, "per_category": {}}
    for c in S.CORE_CATEGORIES:
        g = log[log["category"] == c]
        out["per_category"][c] = {
            "pairs": int(len(g)),
            "both_accept": int((g["n_reject"] == 0).sum()),
            "one_reject_retained": int((g["n_reject"] == 1).sum()),
            "both_reject_overruled": int((g["n_reject"] == 2).sum()),
            "flipped_true_to_false": int((g["overruled"] & g["charlotin_value"].astype(bool)).sum()),
            "flipped_false_to_true": int((g["overruled"] & ~g["charlotin_value"].astype(bool)).sum()),
        }
    pairs = int(len(log))
    over = int(log["overruled"].sum()) if pairs else 0
    rate = over / pairs if pairs else math.nan
    out["overall"] = {
        "pairs": pairs, "both_accept": int((log["n_reject"] == 0).sum()),
        "one_reject_retained": int((log["n_reject"] == 1).sum()),
        "both_reject_overruled": over, "overrule_rate": rate,
        "trigger": trigger, "trigger_exceeded": bool(pairs and rate > trigger),
        "note": ("D-011a: if more than 20% of decision-category pairs in the validation set are overruled, "
                 "Charlotin labels are deemed unreliable and the fallback applies (both coders code Variable A, "
                 "disagreements resolved by discussion). Reported here, not enforced: the fallback is a separate "
                 "mode, scripts/09 --a-by-discussion, allowed only when the trigger is exceeded."),
    }
    return out


def render_summary_md(summary: Mapping[str, Any]) -> str:
    """Markdown override summary."""
    o = summary["overall"]
    L = [f"# Override summary: `{summary['set']}`", "",
         f"Decisions: n = {summary.get('n_decisions')}; decision-category pairs: n = {o['pairs']}.",
         "Rule (instructor comment I-3, spec section 4): final = Charlotin's value unless BOTH coders reject it.", "",
         "| category | pairs | both accept | one reject (retained) | both reject (overruled) | flipped true->false | flipped false->true |",
         "|---|---|---|---|---|---|---|"]
    for c, x in summary["per_category"].items():
        L.append(f"| {c} | {x['pairs']} | {x['both_accept']} | {x['one_reject_retained']} | {x['both_reject_overruled']} | "
                 f"{x['flipped_true_to_false']} | {x['flipped_false_to_true']} |")
    rate = o["overrule_rate"]
    rate_s = "undefined" if rate is None or (isinstance(rate, float) and math.isnan(rate)) else f"{rate:.1%}"
    if summary.get("sets_pooled"):
        L += ["", "Sets: " + " + ".join(summary["sets_pooled"]) + " (D-042: the D-011a trigger is decided on all of them together)."]
    L += ["", f"Overall: both accept {o['both_accept']}, one reject {o['one_reject_retained']}, "
              f"both reject {o['both_reject_overruled']} of {o['pairs']} pairs. Overrule rate {rate_s} "
              f"(trigger > {o['trigger']:.0%}: {'EXCEEDED' if o['trigger_exceeded'] else 'not exceeded'}).",
          "", o["note"]]
    if o["trigger_exceeded"] and "discussion" not in str(summary.get("a_source", "")):
        L += ["", "**The D-011a trigger is exceeded.** The fallback (\"code Variable A ourselves\") is a separate mode: "
                  "resolve every core Variable A row in disagreements.csv, then re-run scripts/09 with --a-by-discussion. "
                  "Deciding whether to apply it is a checkpoint question for the user."]
    if summary.get("a_source"):
        L += ["", f"Gold core Variable A source: {summary['a_source']}."]
        if "discussion" in str(summary["a_source"]):
            L.append(f"Gold core Variable A differs from the overrule rule in {summary.get('n_gold_a_differs_from_overrule', 0)} "
                     "decision-category pair(s). The override log above still shows the overrule rule's values.")
    nt = summary.get("notes_tags")
    if nt:
        L += ["", "Notes tags (D-036; either coder): " + ", ".join(f"`[{k}]` n = {v}" for k, v in nt.items())
              + f" of {summary.get('n_decisions')} decisions."]
    if summary.get("a_only"):
        L += ["", "A-only mode: only Variable A was reconciled; Variable B and other fields are empty in the gold file."]
    ign = summary.get("ignored_core_a_resolutions") or []
    if ign:
        L += ["", f"## Ignored resolutions on core Variable A rows ({len(ign)})", "",
              "Gold core Variable A comes only from the overrule rule (D-010), so these resolutions were not used:", ""]
        L += [f"- {x}" for x in ign]
    cd = summary.get("cannot_determine_with_core_a") or []
    if cd:
        L += ["", f"## cannot_determine together with a core category ({len(cd)})", "",
              "Not blocking; review whether `a_cannot_determine` should stay true:", ""]
        L += [f"- {x}" for x in cd]
    return "\n".join(L) + "\n"


def merge_override_log(existing: pd.DataFrame | None, new: pd.DataFrame, set_name: str) -> pd.DataFrame:
    """Replace the rows of ``set_name`` in the shared override log (idempotent re-runs)."""
    if existing is None or not len(existing):
        return new.reset_index(drop=True)
    keep = existing[existing["set"].astype(str) != set_name]
    return pd.concat([keep, new], ignore_index=True)[list(S.OVERRIDE_LOG_COLUMNS)]
