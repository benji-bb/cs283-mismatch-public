"""Deterministic, disjoint sample draws (spec section 3.6; D-017, D-011c).

Order of draws (each from what is left after the previous ones):

1. ``practice``: simple random sample (SRS), for learning the app; never analysed.
2. ``pilot20``: SRS; double-coded; calibration only (D-042), used to revise the coding rules (v0.3 coding manual, then the rulebook).
3. ``validation50``: stratified by year bucket x court system x Charlotin error profile.
   Proportional allocation to the strata of the *readable frame*, at least one decision
   per non-empty stratum, no oversampling (every ``sampling_weight`` is 1.0).
4. Optional top-up batches (D-011c), drawn the same way from what is still left.
5. ``validation30`` (D-038): a stratified 30-decision subsample *of validation50*
   (allocation proportional to validation50's strata), drawn only on request
   (``scripts/06_draw_samples.py --validation30``). It never changes validation50.

Determinism: every draw uses ``numpy.random.default_rng([seed, set_index])`` on the
frame sorted by decision_id, so the same seed and frame always give the same files.

Two files per set (D-029a): ``<set>.csv`` has only ``schemas.SAMPLE_COLUMNS``
(decision_id, set, order) and is what the coding app reads; ``<set>_strata.csv`` has
``schemas.STRATA_COLUMNS`` (stratum, year bucket, court system, Charlotin error profile,
sampling weight). The strata file reveals Charlotin's error profile, so coders must not
open it before they finish blind Step 1.

Strata (D-017):
* year bucket from ``sampling.year_buckets`` (default 2023-24 / 2025 / 2026); a year
  outside every bucket or missing gets ``unknown``;
* court system: ``federal``; ``state`` (territorial courts grouped with state); anything
  else (tribal / unknown) gets its own ``unknown`` stratum so it is never silently merged;
* error profile from Charlotin's items: ``misrep_or_false_quote`` (any misrepresented or
  false-quote item), ``fabricated_only`` (fabricated but neither of those), ``none``.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .schemas import SAMPLE_COLUMNS, STRATA_COLUMNS

SET_INDEX = {"practice": 0, "pilot20": 1, "validation50": 2, "validation30": 3}
TOPUP_INDEX_BASE = 100
STRATUM_COLUMNS = ["year_bucket", "court_system", "error_profile"]


class SamplingError(RuntimeError):
    """The draw cannot be made as configured (frame too small, too many strata, ...)."""


# ---------------------------------------------------------------------- strata
def year_bucket(year: Any, buckets: Mapping[str, list[int]]) -> str:
    if year is None or (isinstance(year, float) and math.isnan(year)) or pd.isna(year):
        return "unknown"
    for name, years in buckets.items():
        if int(year) in {int(y) for y in years}:
            return str(name)
    return "unknown"


def court_system_stratum(system: Any) -> str:
    s = str(system or "")
    if s == "federal":
        return "federal"
    if s in ("state", "territorial"):
        return "state"
    return "unknown"


def error_profile(fabricated: bool, misrepresented: bool, false_quote: bool) -> str:
    if bool(misrepresented) or bool(false_quote):
        return "misrep_or_false_quote"
    if bool(fabricated):
        return "fabricated_only"
    return "none"


def _id_sort_key(s: pd.Series) -> pd.Series:
    """Numeric order for numeric ids, string order otherwise (stable and deterministic)."""
    return s.map(lambda v: (0, int(v), "") if str(v).isdigit() else (1, 0, str(v)))


def sort_by_id(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(_k=_id_sort_key(df["decision_id"])).sort_values("_k").drop(columns="_k").reset_index(drop=True)


def sampling_frame(frame: pd.DataFrame, text_status: pd.DataFrame, buckets: Mapping[str, list[int]]) -> pd.DataFrame:
    """Frame rows with readable text, with stratum columns added, sorted by decision_id."""
    readable = set(text_status.loc[text_status["text_status"] == "readable", "decision_id"].astype(str))
    df = frame[frame["decision_id"].astype(str).isin(readable)].copy()
    df["decision_id"] = df["decision_id"].astype(str)
    df["year_bucket"] = [year_bucket(y, buckets) for y in df["year"]]
    df["court_system_raw"] = df["court_system"]
    df["court_system"] = [court_system_stratum(s) for s in df["court_system_raw"]]
    df["error_profile"] = [error_profile(a, b, c) for a, b, c in
                           zip(df["charlotin_fabricated"], df["charlotin_misrepresented"], df["charlotin_false_quote"])]
    df["stratum"] = df["year_bucket"] + "|" + df["court_system"] + "|" + df["error_profile"]
    return sort_by_id(df)


def frame_hash(sframe: pd.DataFrame) -> str:
    """SHA-256 of the canonical readable frame (ids + strata), independent of file formats."""
    canon = sort_by_id(sframe)[["decision_id"] + STRATUM_COLUMNS].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canon.encode()).hexdigest()


# ---------------------------------------------------------------------- allocation
def allocate(frame_counts: Mapping[str, int], n: int, available: Mapping[str, int] | None = None,
             min_per_stratum: int = 1) -> dict[str, int]:
    """Proportional allocation with a floor of ``min_per_stratum`` per non-empty stratum.

    Quotas q_h = n * N_h / N. Start from max(floor(q_h), min) (capped at what is
    available), then hand out the remaining units by largest remainder q_h - n_h, or take
    surplus units back from strata with the largest n_h - q_h (never below the floor).
    Ties break by stratum name, so the result is deterministic.
    """
    counts = {h: int(c) for h, c in frame_counts.items() if int(c) > 0}
    avail = {h: int((available or counts).get(h, 0)) for h in counts}
    N = sum(counts.values())
    if n <= 0 or N == 0:
        return {h: 0 for h in counts}
    nonempty = [h for h in counts if avail[h] > 0]
    if min_per_stratum * len(nonempty) > n:
        raise SamplingError(f"{len(nonempty)} non-empty strata need at least {min_per_stratum * len(nonempty)} "
                            f"decisions but the set size is {n}.")
    if sum(avail.values()) < n:
        raise SamplingError(f"only {sum(avail.values())} decisions available for a set of {n}.")
    quota = {h: n * counts[h] / N for h in counts}
    alloc = {h: min(avail[h], max(math.floor(quota[h]), min_per_stratum if avail[h] > 0 else 0)) for h in counts}
    total = sum(alloc.values())
    while total < n:
        cands = sorted((h for h in counts if alloc[h] < avail[h]), key=lambda h: (-(quota[h] - alloc[h]), h))
        alloc[cands[0]] += 1
        total += 1
    while total > n:
        floor = {h: (min_per_stratum if avail[h] > 0 else 0) for h in counts}
        cands = sorted((h for h in counts if alloc[h] > floor[h]), key=lambda h: (-(alloc[h] - quota[h]), h))
        alloc[cands[0]] -= 1
        total -= 1
    return alloc


# ---------------------------------------------------------------------- draws
def rng_for(seed: int, set_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(set_index)])


def srs(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    pool = sort_by_id(pool)
    if n > len(pool):
        raise SamplingError(f"cannot draw {n} from {len(pool)} remaining decisions.")
    idx = rng.choice(len(pool), size=n, replace=False)
    return sort_by_id(pool.iloc[sorted(idx)])


def stratified(pool: pd.DataFrame, alloc: Mapping[str, int], rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for h in sorted(alloc):
        k = alloc[h]
        if k <= 0:
            continue
        sub = sort_by_id(pool[pool["stratum"] == h])
        idx = rng.choice(len(sub), size=k, replace=False)
        parts.append(sub.iloc[sorted(idx)])
    return sort_by_id(pd.concat(parts)) if parts else pool.iloc[0:0]


def to_sample_table(df: pd.DataFrame, set_name: str, rng: np.random.Generator) -> pd.DataFrame:
    """Rows in ``schemas.SAMPLE_COLUMNS`` with a seeded presentation order (1..n)."""
    out = sort_by_id(df)[["decision_id"]].copy()
    out.insert(1, "set", set_name)
    out["order"] = rng.permutation(len(out)) + 1 if len(out) else []
    return out[list(SAMPLE_COLUMNS)].sort_values("order").reset_index(drop=True)


def strata_table(sframe: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """``schemas.STRATA_COLUMNS`` rows for the decisions of one sample table, sorted by id.

    ``sframe`` is the output of :func:`sampling_frame`. Every sample decision must be in it.
    """
    names = set(sample["set"]) if len(sample) else set()
    if len(names) > 1:
        raise SamplingError(f"sample table mixes sets {sorted(names)}")
    f = sframe.set_index("decision_id")
    ids = [str(d) for d in sample["decision_id"]]
    missing = [d for d in ids if d not in f.index]
    if missing:
        raise SamplingError(f"{len(missing)} sample decisions are not in the readable frame: {missing[:5]}")
    out = f.loc[ids, ["stratum"] + STRATUM_COLUMNS].reset_index()
    out.insert(1, "set", names.pop() if names else "")
    out["sampling_weight"] = 1.0
    return sort_by_id(out)[list(STRATA_COLUMNS)]


def allocation_table(sframe: pd.DataFrame, pool: pd.DataFrame, alloc: Mapping[str, int]) -> pd.DataFrame:
    N = len(sframe)
    n = sum(alloc.values())
    rows = []
    fc = sframe["stratum"].value_counts()
    pc = pool["stratum"].value_counts()
    for h in sorted(fc.index):
        yb, cs, ep = h.split("|")
        rows.append({"stratum": h, "year_bucket": yb, "court_system": cs, "error_profile": ep,
                     "N_frame": int(fc[h]), "share_frame": round(fc[h] / N, 4),
                     "quota_exact": round(n * fc[h] / N, 3), "n_alloc": int(alloc.get(h, 0)),
                     "N_available": int(pc.get(h, 0))})
    return pd.DataFrame(rows)


def draw_main(sframe: pd.DataFrame, sizes: Mapping[str, int], seed: int) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Draw practice, pilot20 (SRS) and validation50 (stratified), disjointly and in that order."""
    need = sum(int(sizes[k]) for k in ("practice", "pilot20", "validation50"))
    if need > len(sframe):
        raise SamplingError(f"the readable frame has {len(sframe)} decisions but the sets need {need}.")
    pool = sframe
    sets: dict[str, pd.DataFrame] = {}
    for name in ("practice", "pilot20"):
        rng = rng_for(seed, SET_INDEX[name])
        picked = srs(pool, int(sizes[name]), rng)
        sets[name] = to_sample_table(picked, name, rng)
        pool = pool[~pool["decision_id"].isin(picked["decision_id"])]
    rng = rng_for(seed, SET_INDEX["validation50"])
    n_val = int(sizes["validation50"])
    alloc = allocate(sframe["stratum"].value_counts().to_dict(), n_val, pool["stratum"].value_counts().to_dict())
    alloc_tab = allocation_table(sframe, pool, alloc)
    picked = stratified(pool, alloc, rng)
    sets["validation50"] = to_sample_table(picked, "validation50", rng)
    return sets, alloc_tab


def draw_topup(sframe: pd.DataFrame, exclude_ids: set[str], n: int, seed: int, batch: int,
               name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An extra stratified batch (D-011c) from decisions not in any existing set."""
    pool = sframe[~sframe["decision_id"].isin(exclude_ids)]
    fc = sframe["stratum"].value_counts().to_dict()
    pc = pool["stratum"].value_counts().to_dict()
    nonempty = sum(1 for h in fc if pc.get(h, 0) > 0)
    alloc = allocate(fc, n, pc, min_per_stratum=1 if n >= nonempty else 0)
    rng = rng_for(seed, TOPUP_INDEX_BASE + batch)
    picked = stratified(pool, alloc, rng)
    return to_sample_table(picked, name, rng), allocation_table(sframe, pool, alloc)


def draw_subsample(sframe: pd.DataFrame, parent_ids: set[str], n: int, seed: int,
                   name: str = "validation30") -> tuple[pd.DataFrame, pd.DataFrame]:
    """A stratified subsample of an existing set (D-038: validation30 from validation50).

    Allocation is proportional to the parent set's strata (not the frame's), with at least
    one decision per parent stratum when ``n`` allows it; the largest-remainder rule of
    :func:`allocate` makes it deterministic. The RNG stream is
    ``rng_for(seed, SET_INDEX[name])``. Returns ``(sample_table, allocation_table)``; the
    allocation table's ``N_frame``/``share_frame`` columns describe the *parent* set.
    """
    parent = sframe[sframe["decision_id"].isin(parent_ids)]
    missing = sorted(set(parent_ids) - set(parent["decision_id"]))
    if missing:
        raise SamplingError(f"{len(missing)} decisions of the parent set are not in the readable frame: {missing[:5]}")
    if n > len(parent):
        raise SamplingError(f"cannot draw {n} from a parent set of {len(parent)} decisions.")
    pc = parent["stratum"].value_counts().to_dict()
    alloc = allocate(pc, n, pc, min_per_stratum=1 if n >= len(pc) else 0)
    rng = rng_for(seed, SET_INDEX[name])
    picked = stratified(parent, alloc, rng)
    return to_sample_table(picked, name, rng), allocation_table(parent, parent, alloc)


# ---------------------------------------------------------------------- comparison report
def _dist(values: pd.Series) -> pd.Series:
    return values.fillna("(missing)").astype(str).value_counts()


def compare_table(var: str, frame_vals: pd.Series, set_vals: Mapping[str, pd.Series], top: int | None = None) -> str:
    fd = _dist(frame_vals)
    cats = list(fd.index)
    if top is not None and len(cats) > top:
        keep = cats[:top]
        frame_vals = frame_vals.fillna("(missing)").astype(str).where(lambda s: s.isin(keep), "(other)")
        set_vals = {k: v.fillna("(missing)").astype(str).where(lambda s: s.isin(keep), "(other)") for k, v in set_vals.items()}
        fd = _dist(frame_vals)
        cats = keep + (["(other)"] if "(other)" in fd.index else [])
    names = list(set_vals)
    head = f"| {var} | frame n (%) | " + " | ".join(f"{n} n (%)" for n in names) + " |"
    sep = "|" + "---|" * (2 + len(names))
    lines = [head, sep]
    N = len(frame_vals)
    for c in cats:
        cells = [f"{int(fd.get(c, 0))} ({100 * fd.get(c, 0) / N:.1f}%)" if N else "0"]
        for n in names:
            d = _dist(set_vals[n])
            m = len(set_vals[n])
            cells.append(f"{int(d.get(c, 0))} ({100 * d.get(c, 0) / m:.1f}%)" if m else "0")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append(f"| **total** | {N} | " + " | ".join(str(len(set_vals[n])) for n in names) + " |")
    return "\n".join(lines)


def sample_vs_frame_md(sframe: pd.DataFrame, sets: Mapping[str, pd.DataFrame], meta: Mapping[str, Any],
                       alloc_tab: pd.DataFrame | None) -> str:
    """Markdown comparing each set with the readable frame (year, court level, error profile, sanction)."""
    f = sframe.set_index("decision_id")
    sv = {k: f.loc[v["decision_id"]] for k, v in sets.items()}
    money = lambda d: d["monetary_penalty"].fillna("").astype(str).str.strip().ne("").map({True: "yes", False: "no"})  # noqa: E731
    prof = lambda d: d["professional_sanction"].map({True: "yes", False: "no"})  # noqa: E731
    parts = [
        "# Sample vs frame comparison",
        "",
        f"Generated by scripts/06_draw_samples.py. Seed {meta['seed']}; readable frame n = {len(sframe)}; "
        f"frame hash `{meta['frame_hash'][:16]}…`; snapshot {meta.get('snapshot_date')}.",
        "",
        "Validation strata (D-017): year bucket x court system (territorial grouped with state) x Charlotin error "
        "profile; proportional allocation with at least one decision per non-empty stratum; no oversampling "
        "weights (sampling_weight = 1.0). The one-per-stratum floor slightly over-represents very small strata "
        "relative to strict proportionality; compare the quota_exact and n_alloc columns below.",
        "",
        "Outcome and sanction rows use Charlotin's raw fields (no recoding): `professional_sanction` (Yes/No), "
        "whether `Monetary Penalty` is filled in, and the most frequent raw `Outcome` strings.",
        "",
    ]
    for title, fn, top in (
        ("Year", lambda d: d["year"].astype("Int64").astype(str), None),
        ("Year bucket", lambda d: d["year_bucket"], None),
        ("Court system (stratum)", lambda d: d["court_system"], None),
        ("Court level (court_category)", lambda d: d["court_category"], None),
        ("Charlotin error profile", lambda d: d["error_profile"], None),
        ("Professional sanction", prof, None),
        ("Monetary penalty recorded", money, None),
        ("Outcome (raw, top 8)", lambda d: d["outcome"], 8),
    ):
        parts += [f"## {title}", "", compare_table(title, fn(sframe), {k: fn(v) for k, v in sv.items()}, top), ""]
    if alloc_tab is not None:
        parts += ["## Validation allocation table", "", df_to_markdown(alloc_tab), ""]
    return "\n".join(parts)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Plain pipe table (no optional dependency, identical output everywhere)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
