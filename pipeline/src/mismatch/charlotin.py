"""Read and parse the Charlotin AI Hallucination Cases CSV snapshot.

Column names are taken from ``config.charlotin.columns`` (verified against the
2026-11-17 header) and checked on load; a missing column stops the run with a clear
message rather than silently producing empty fields.

Notes verified against the 2026-11-17 snapshot:

* ``Source`` holds the link to the decision (relative ``/documents/<n>/<file>.pdf`` on
  the Charlotin site, or an absolute external URL). ``Pointer`` is NOT a document link:
  it names the person who reported the case.
* ``Hallucination Items``: items separated by ``||``; each item is
  ``<Type>: <Subtype> | <description>`` (some items have no ``| description``).
* ``Party(ies)`` and ``State(s)`` can hold several values separated by ``;``.
"""
from __future__ import annotations

import collections
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

import pandas as pd

from . import courts

# Spec field -> config key in charlotin.columns
REQUIRED_COLUMN_KEYS = [
    "id", "case_name", "court", "country", "date", "party", "ai_tool", "items", "outcome",
    "monetary_penalty", "professional_sanction", "alleged", "vendor_disputed",
    "vendor_disputed_explanation", "reporter_credit", "source", "details",
    "legal_field_primary", "legal_field_secondary",
]


class SchemaError(RuntimeError):
    """The snapshot does not have the columns the config expects."""


class UnmappedItemType(RuntimeError):
    """A hallucination item type string has no entry in the category mapping."""


# ------------------------------------------------------------------ reading
def read_snapshot(path: Path | str) -> pd.DataFrame:
    """Read the CSV with every column as string (no type guessing; empty cells -> NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")


def check_columns(df: pd.DataFrame, colmap: Mapping[str, str]) -> None:
    """Raise SchemaError if any configured column is absent from the snapshot."""
    missing = [f"{k} -> {colmap.get(k)!r}" for k in REQUIRED_COLUMN_KEYS
               if k not in colmap or colmap[k] not in df.columns]
    if missing:
        raise SchemaError(
            "Snapshot columns do not match config charlotin.columns. Missing: "
            + "; ".join(missing) + f". Actual columns: {list(df.columns)}"
        )


# ------------------------------------------------------------------ items
@dataclass(frozen=True)
class Item:
    type: str
    subtype: str
    description: str

    @property
    def type_string(self) -> str:
        return f"{self.type}: {self.subtype}" if self.subtype else self.type


def parse_items(raw: Any) -> list[Item]:
    """Split on ``||``, then head/description on the first ``|``, then type/subtype on ``:``."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    out: list[Item] = []
    for chunk in raw.split("||"):
        chunk = chunk.strip()
        if not chunk:
            continue
        head, _, desc = chunk.partition("|")
        typ, _, sub = head.partition(":")
        out.append(Item(typ.strip(), sub.strip(), desc.strip()))
    return out


def categorise(items: Iterable[Item], mapping: Mapping[str, str]) -> dict[str, bool]:
    """Per-row booleans from the type-string -> category mapping. Unknown strings raise."""
    flags = {"fabricated": False, "misrepresented": False, "false_quote": False, "other": False}
    for it in items:
        ts = it.type_string
        if ts not in mapping:
            raise UnmappedItemType(f"Item type {ts!r} is not in config charlotin.item_category_mapping")
        cat = mapping[ts]
        if cat not in flags:
            raise ValueError(f"Mapping for {ts!r} gives unknown category {cat!r}")
        flags[cat] = True
    return flags


def item_record(it: Item, mapping: Mapping[str, str]) -> dict[str, str]:
    """One entry of ``items_json`` (FRAME_COLUMNS): type, subtype, description, raw, category."""
    raw = it.type_string + (f" | {it.description}" if it.description else "")
    return {"type": it.type, "subtype": it.subtype, "description": it.description,
            "raw": raw, "category": mapping.get(it.type_string, "")}


# ------------------------------------------------------------------ multi-valued fields
def split_multi(raw: Any, sep: str = ";") -> list[str]:
    if not isinstance(raw, str):
        return []
    return [t.strip() for t in raw.split(sep) if t.strip()]


def party_flags(raw: Any, lawyer_roles: Iterable[str]) -> dict[str, Any]:
    """Apply the party rule: lawyer if ANY listed party is a lawyer role (exact token match).

    ``party_mixed`` is True when a lawyer token appears together with a non-lawyer token.
    """
    roles = set(lawyer_roles)
    toks = split_multi(raw)
    has_lawyer = any(t in roles for t in toks)
    has_other = any(t not in roles for t in toks)
    return {
        "party_tokens": toks,
        "is_lawyer": has_lawyer,
        "party_mixed": has_lawyer and has_other,
    }


def country_flags(raw: Any, us_value: str) -> dict[str, Any]:
    toks = split_multi(raw)
    is_us = us_value in toks
    return {"is_us": is_us, "country_mixed": is_us and len(toks) > 1}


def resolve_source(raw: Any, site_root: str) -> tuple[str | None, str]:
    """Resolve the Source cell to an absolute URL and a kind label."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "missing"
    s = raw.strip()
    if s.startswith("/"):
        url = site_root.rstrip("/") + s
        return url, "charlotin_pdf" if s.lower().endswith(".pdf") else "charlotin_other"
    if re.match(r"^https?://", s, re.I):
        is_pdf = s.lower().split("?")[0].endswith(".pdf")
        if urlsplit(s).netloc.lower() == urlsplit(site_root).netloc.lower():
            return s, "charlotin_pdf" if is_pdf else "charlotin_other"
        return s, "external_pdf" if is_pdf else "external_other"
    return None, "unparseable"


# ------------------------------------------------------------------ summary (script 01)
def item_type_counts(series: pd.Series) -> dict[str, Any]:
    types: collections.Counter[str] = collections.Counter()
    full: collections.Counter[str] = collections.Counter()
    no_desc = 0
    for raw in series.dropna():
        for it in parse_items(raw):
            types[it.type] += 1
            full[it.type_string] += 1
            no_desc += 0 if it.description else 1
    return {"types": dict(types.most_common()), "type_subtype": dict(full.most_common()),
            "items_without_description": no_desc}


def schema_summary(df: pd.DataFrame, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Columns + non-null counts, distinct country/party values, item type strings with counts."""
    cm = cfg["charlotin"]["columns"]
    return {
        "rows": int(len(df)),
        "columns": [{"name": c, "non_null": int(df[c].notna().sum())} for c in df.columns],
        "country_values": df[cm["country"]].value_counts(dropna=False).to_dict(),
        "party_values": df[cm["party"]].value_counts(dropna=False).to_dict(),
        "party_tokens": dict(collections.Counter(
            t for v in df[cm["party"]] for t in split_multi(v)).most_common()),
        "item_types": item_type_counts(df[cm["items"]]),
    }


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = [f"rows: {summary['rows']}", "", "columns (non-null):"]
    lines += [f"  {c['name']!r}: {c['non_null']}" for c in summary["columns"]]
    for key, title in (("country_values", "country values"), ("party_values", "party values"),
                       ("party_tokens", "party tokens (split on ';')")):
        if key in summary:
            lines += ["", f"{title}:"] + [f"  {k!r}: {v}" for k, v in summary[key].items()]
    if "item_types" in summary:
        it = summary["item_types"]
        lines += ["", "hallucination item types:"] + [f"  {k!r}: {v}" for k, v in it["types"].items()]
        lines += ["", "hallucination item type: subtype:"] + [f"  {k!r}: {v}" for k, v in it["type_subtype"].items()]
        lines += [f"", f"items without '| description': {it['items_without_description']}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ frame (script 02)
def build_rows(df: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Parse every snapshot row into the frame schema (no filtering yet)."""
    ch = cfg["charlotin"]
    cm = ch["columns"]
    check_columns(df, cm)
    mapping = ch["item_category_mapping"]
    lawyer_roles = cfg["filters"]["lawyer_roles"]
    us_value = cfg["filters"]["country_value"]
    overrides = {str(k): v for k, v in (cfg.get("court_overrides") or {}).items()}
    for k, v in overrides.items():
        courts.validate_override(k, v)

    recs = []
    for _, r in df.iterrows():
        items = parse_items(r[cm["items"]])
        flags = categorise(items, mapping)
        pf = party_flags(r[cm["party"]], lawyer_roles)
        cf = country_flags(r[cm["country"]], us_value)
        url, kind = resolve_source(r[cm["source"]], ch["site_root"])
        date = pd.to_datetime(r[cm["date"]], format="%Y-%m-%d", errors="coerce")
        did = str(r[cm["id"]]).strip()
        cc = courts.apply_override(courts.classify(r[cm["court"]]), overrides.get(did))
        recs.append({
            "decision_id": did,
            "case_name": r[cm["case_name"]],
            "court_raw": r[cm["court"]],
            "country_raw": r[cm["country"]],
            "is_us": cf["is_us"],
            "country_mixed": cf["country_mixed"],
            "date_raw": r[cm["date"]],
            "date": date,
            "year": None if pd.isna(date) else int(date.year),
            "date_valid": not pd.isna(date),
            "party_raw": r[cm["party"]],
            "party_tokens": "; ".join(pf["party_tokens"]),
            "is_lawyer": pf["is_lawyer"],
            "party_mixed": pf["party_mixed"],
            "ai_tool": r[cm["ai_tool"]],
            "items_raw": r[cm["items"]],
            "items_json": json.dumps([item_record(it, mapping) for it in items], ensure_ascii=False),
            "item_type_strings": "; ".join(sorted({it.type_string for it in items})),
            "n_items": len(items),
            "charlotin_fabricated": flags["fabricated"],
            "charlotin_misrepresented": flags["misrepresented"],
            "charlotin_false_quote": flags["false_quote"],
            "charlotin_other": flags["other"],
            "outcome": r[cm["outcome"]],
            "monetary_penalty": r[cm["monetary_penalty"]],
            "professional_sanction": r[cm["professional_sanction"]] == "Yes",
            "alleged": r[cm["alleged"]],                      # "Yes"/"No" as given (FRAME_COLUMNS)
            "vendor_disputed": r[cm["vendor_disputed"]] == "Yes",
            "reporter_credit": r[cm["reporter_credit"]],
            "source_raw": r[cm["source"]],
            "source_url": url or "",
            "source_kind": kind,
            "details": r[cm["details"]],
            "legal_field_primary": r[cm["legal_field_primary"]],
            "legal_field_secondary": r[cm["legal_field_secondary"]],
            **{k: v for k, v in cc.as_dict().items() if k != "court_raw"},
        })
    out = pd.DataFrame.from_records(recs)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")          # datetime64, NaT if invalid
    out["year"] = pd.array(out["year"].tolist(), dtype="Int64")
    dup = out["decision_id"].duplicated()
    if dup.any():
        raise SchemaError(f"Duplicate decision_id values: {out.loc[dup, 'decision_id'].tolist()[:10]}")
    return out


FILTER_STEPS: list[tuple[str, str, str]] = [
    # (step, rule, reason). Column tested is computed in apply_filters.
    ("1_us", "country column contains the configured US value (';'-separated tokens)",
     "decision not from a US court"),
    ("2_lawyer", "any listed party is a configured lawyer role (exact token match; D-014)",
     "no lawyer among listed parties"),
    ("3_court_scope", "court_system not in filters.exclude_court_systems (D-012)",
     "non-judicial body (agency, arbitration or bar discipline), out of scope"),
]


def apply_filters(frame: pd.DataFrame, cfg: Mapping[str, Any] | None = None
                  ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the spec's filters in order (US, lawyer, court scope) and return attrition rows.

    Step 3 removes rows whose ``court_system`` is listed in
    ``cfg['filters']['exclude_court_systems']`` (default ``["non_judicial"]``, D-012).
    """
    excl = set(((cfg or {}).get("filters") or {}).get("exclude_court_systems", ["non_judicial"]))
    attrition: list[dict[str, Any]] = []
    cur = frame
    for step, rule, reason in FILTER_STEPS:
        n_in = len(cur)
        if step == "1_us":
            keep = cur["is_us"].astype(bool)
        elif step == "2_lawyer":
            keep = cur["is_lawyer"].astype(bool)
        else:
            keep = ~cur["court_system"].isin(excl)
            removed = cur.loc[~keep, "court_system"].value_counts().to_dict()
            if removed:
                reason = reason + " [" + ", ".join(f"{k}: {v}" for k, v in sorted(removed.items())) + "]"
        nxt = cur[keep]
        attrition.append({"step": step, "rule": rule, "n_in": n_in, "n_removed": n_in - len(nxt),
                          "n_out": len(nxt), "reason": reason})
        cur = nxt
    return cur.reset_index(drop=True), attrition


ATTRITION_COLUMNS = ["step", "rule", "n_in", "n_removed", "n_out", "reason"]


#: text_reason used by text_extract for low-quality texts whose rules include likely_non_english
#: (own attrition row, D-029c).
NON_ENGLISH_REASON = "low-quality text whose rules include likely_non_english (stopword check; D-029c)"
_STEP4_RULE = "decision text fetched and extracted with quality_flag in sampling.readable_flags"
_STEP4B_RULE = ("removes low-quality texts whose rules include likely_non_english "
                "(English vs Spanish stopword check; D-029c)")


def text_attrition_rows(n_in: int, availability: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Attrition rows for step 4 (text retrievable), 4b (English text) and the step-5 note.

    ``availability`` has one row per frame decision with ``text_status`` in
    {readable, not_readable, pending} and ``text_reason``. ``pending`` (not yet
    fetched/extracted) rows are counted as removed and called out in the reason so the
    table is never mistaken for final while the fetch is incomplete. Low-quality texts
    whose rules include likely_non_english (possibly together with other rules, e.g. a high
    non-dictionary share) pass step 4 and are removed at step 4b.
    """
    rows: list[dict[str, Any]] = []
    if availability is None or availability.empty:
        rows.append({"step": "4_text_retrievable", "rule": _STEP4_RULE,
                     "n_in": n_in, "n_removed": None, "n_out": None,
                     "reason": "PENDING: scripts 03 and 04 have not been run"})
        rows.append({"step": "4b_english_text", "rule": _STEP4B_RULE,
                     "n_in": None, "n_removed": None, "n_out": None,
                     "reason": "PENDING: scripts 03 and 04 have not been run"})
    else:
        readable = int((availability["text_status"] == "readable").sum())
        non_en = int(((availability["text_status"] == "not_readable")
                      & (availability["text_reason"] == NON_ENGLISH_REASON)).sum())
        removed4 = availability[(availability["text_status"] != "readable")
                                & (availability["text_reason"] != NON_ENGLISH_REASON)]
        parts = removed4.groupby("text_reason").size().sort_values(ascending=False)
        reason = "; ".join(f"{k}: {v}" for k, v in parts.items())
        n_pending = int((availability["text_status"] == "pending").sum())
        if n_pending:
            reason = f"PROVISIONAL ({n_pending} not yet fetched/extracted). " + reason
        n_out4 = readable + non_en
        rows.append({"step": "4_text_retrievable", "rule": _STEP4_RULE,
                     "n_in": n_in, "n_removed": n_in - n_out4, "n_out": n_out4, "reason": reason})
        rows.append({"step": "4b_english_text", "rule": _STEP4B_RULE,
                     "n_in": n_out4, "n_removed": non_en, "n_out": readable,
                     "reason": (f"PROVISIONAL ({n_pending} not yet fetched/extracted). " if n_pending else "")
                               + f"{NON_ENGLISH_REASON}: {non_en}"})
    rows.append({"step": "5_states_duty", "rule": "Variable B max level != none_stated",
                 "n_in": None, "n_removed": None, "n_out": None,
                 "reason": "not applied here: requires coding; applied and reported at analysis time (scripts/14)"})
    return rows


def build_attrition(allrows: pd.DataFrame, cfg: Mapping[str, Any],
                    availability: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frame after steps 1-3, full attrition table incl. step 4 and the step-5 note)."""
    frame, rows = apply_filters(allrows, cfg)
    if availability is not None:
        availability = availability[availability["decision_id"].isin(frame["decision_id"])]
    rows += text_attrition_rows(len(frame), availability)
    att = pd.DataFrame(rows, columns=ATTRITION_COLUMNS)
    for c in ("n_in", "n_removed", "n_out"):
        att[c] = pd.array([None if v is None or pd.isna(v) else int(v) for v in att[c]], dtype="Int64")
    return frame, att


def write_attrition(cfg: Mapping[str, Any], availability: pd.DataFrame | None) -> pd.DataFrame:
    """Rebuild results/attrition.csv from data/interim/all_rows_parsed.parquet + text availability."""
    from .config import resolve

    all_path = resolve(cfg["frame"]["path"]).parent / "all_rows_parsed.parquet"
    allrows = pd.read_parquet(all_path)
    _, att = build_attrition(allrows, cfg, availability)
    p = resolve(cfg["frame"]["attrition_path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    att.to_csv(p, index=False)
    return att
