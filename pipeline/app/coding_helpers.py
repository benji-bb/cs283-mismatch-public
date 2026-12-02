"""Pure helpers for the coding app: data access, text highlighting, form mapping.

Nothing here imports Streamlit, so it can be unit-tested directly. All file reads
go through :class:`mismatch.coding_store.BlindingGuard`.

Blinding by construction
------------------------
* The sample CSV is read with ``usecols=["decision_id", "order"]`` only. The
  Charlotin-derived strata (``stratum``, ``error_profile``) live in
  ``data/samples/<set>_strata.csv`` (D-029a); the guard refuses to read those
  files, and older sample files that still carry those columns are safe because
  the columns are never loaded.
* The frame is read with :data:`META_COLUMNS` only for Step 1. Charlotin's columns
  (:data:`CHARLOTIN_COLUMNS`) are read only by :meth:`DataSource.charlotin`, which
  raises :class:`BlindingViolation` unless the store shows Step 1 is locked.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from mismatch.coding_store import AppPaths, BlindingGuard, BlindingViolation, CodingStore
from mismatch.schemas import (
    CORE_CATEGORIES,
    FORM_SIMPLE,
    SIMPLE_A_QUESTIONS,
    SIMPLE_ANSWERS,
    SIMPLE_B_QUESTIONS,
    SIMPLE_AUTO_TAG_RE,
    SIMPLE_AUTO_TAGS,
    max_b_level,
    simple_step1,
)

META_COLUMNS: tuple[str, ...] = ("decision_id", "case_name", "court_raw", "date",
                                 "court_level", "court_category")
CHARLOTIN_COLUMNS: tuple[str, ...] = ("decision_id", "items_json", "charlotin_fabricated",
                                      "charlotin_misrepresented", "charlotin_false_quote",
                                      "charlotin_other")


class MissingInput(FileNotFoundError):
    """An input file the app needs does not exist; the message says how to make it."""


def _as_bool(v: Any) -> bool | None:
    """Strict boolean: True/False (incl. numpy bools and 0/1); None for NaN/NA/missing/other."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        return None
    if isinstance(v, bool):
        return v
    if hasattr(v, "dtype") and getattr(v, "dtype").kind == "b":
        return bool(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    return None


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


@dataclass
class Passages:
    spans: list[tuple[int, int]]
    warning: str = ""


class DataSource:
    """Read-only access to sample, frame metadata, texts, passages and PDFs."""

    def __init__(self, paths: AppPaths, guard: BlindingGuard) -> None:
        self.paths = paths
        self.guard = guard

    def sample_order(self, set_name: str) -> list[str]:
        """Decision IDs of ``set_name`` in presentation order."""
        p = self.guard.check(self.paths.samples_dir / f"{set_name}.csv")
        if not p.exists():
            raise MissingInput(
                f"Sample file not found: {p}\nThe '{set_name}' sample has not been drawn yet. "
                "Run `make samples` (scripts/06_draw_samples.py) first, or pick another set."
            )
        df = pd.read_csv(p, usecols=lambda c: c in ("decision_id", "order"), dtype={"decision_id": str})
        if "decision_id" not in df.columns:
            raise MissingInput(f"{p} has no decision_id column.")
        if "order" in df.columns:
            df = df.sort_values("order", kind="stable")
        ids = [str(x) for x in df["decision_id"].tolist()]
        if len(set(ids)) != len(ids):
            raise MissingInput(f"{p} lists a decision more than once.")
        return ids

    def _frame(self, columns: Sequence[str]) -> pd.DataFrame:
        p = self.guard.check(self.paths.frame_path)
        if not p.exists():
            raise MissingInput(
                f"Frame not found: {p}\nRun `make frame` (scripts/02_build_frame.py) first."
            )
        import pyarrow.parquet as pq

        available = set(pq.read_schema(p).names)
        cols = [c for c in columns if c in available]
        df = pd.read_parquet(p, columns=cols)
        df["decision_id"] = df["decision_id"].astype(str)
        return df.set_index("decision_id", drop=False)

    def metadata(self, decision_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Case name, court, date and court level only (never Charlotin labels)."""
        df = self._frame(META_COLUMNS)
        out: dict[str, dict[str, Any]] = {}
        for did in decision_ids:
            if did in df.index:
                row = df.loc[did]
                out[did] = {c: ("" if pd.isna(row.get(c)) else str(row.get(c))) for c in META_COLUMNS
                            if c in df.columns}
            else:
                out[did] = {"decision_id": did, "case_name": "(not in frame)"}
            d = out[did].get("date", "")
            out[did]["date"] = d[:10] if d and d not in ("NaT", "None") else ""
        return out

    def charlotin(self, decision_id: str, store: CodingStore) -> dict[str, Any]:
        """Charlotin's items and per-category values. Only after Step 1 is locked."""
        if not store.is_locked(decision_id):
            raise BlindingViolation(
                f"Charlotin's labels for decision {decision_id} are hidden until Step 1 is saved "
                "and you press 'Reveal'."
            )
        df = self._frame(CHARLOTIN_COLUMNS)
        if decision_id not in df.index:
            raise MissingInput(f"Decision {decision_id} is not in the frame.")
        row = df.loc[decision_id]
        items = json.loads(row["items_json"]) if isinstance(row.get("items_json"), str) else []
        values: dict[str, bool | None] = {}
        for c in CORE_CATEGORIES:
            v = _as_bool(row.get(f"charlotin_{c}"))
            if v is None:
                # Never show a missing value as PRESENT/ABSENT: the coder would judge a guess.
                raise MissingInput(
                    f"Charlotin's value for '{c}' is missing for decision {decision_id} "
                    f"(column charlotin_{c} is empty or absent in the frame). Step 2 cannot be "
                    "shown for this decision. Rebuild the frame (`make frame`) and tell the "
                    "project lead if it persists."
                )
            values[c] = v
        values["other"] = _as_bool(row.get("charlotin_other"))  # context only; may be None
        return {"items": items, "values": values}

    def known_sets(self) -> list[str]:
        """Fixed sample sets plus any ``validation_topup<k>.csv`` found in the samples folder.

        Only file *names* are listed; no sample file is opened here.
        """
        return list_known_sets(self.guard.check(self.paths.samples_dir))

    def text(self, decision_id: str) -> str:
        p = self.guard.check(self.paths.text_dir / f"{decision_id}.txt")
        if not p.exists():
            raise MissingInput(
                f"Decision text not found: {p}\nRun `make fetch-samples` and `make extract` "
                "(scripts/03 and 04) to download and extract the sample texts."
            )
        return p.read_text(encoding="utf-8", errors="replace")

    def passages(self, decision_id: str, text: str) -> Passages:
        """Passage spans; ignored (with a warning) if they refer to a different text version."""
        p = self.guard.check(self.paths.passages_dir / f"{decision_id}.json")
        if not p.exists():
            return Passages([], "No passage file; only keyword hits are highlighted.")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return Passages([], f"Passage file {p.name} is unreadable; ignored.")
        import hashlib

        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        want = data.get("text_sha256")
        if want and want != sha:
            return Passages([], "Passage offsets refer to a different version of the text; "
                                "passage shading turned off (keyword hits still shown).")
        spans = []
        for ps in data.get("passages", []):
            s, e = int(ps.get("start", 0)), int(ps.get("end", 0))
            if 0 <= s < e <= len(text):
                spans.append((s, e))
        return Passages(spans)

    def pdf_path(self, decision_id: str) -> Path | None:
        for ext in (".pdf", ".html", ".htm"):
            p = self.guard.check(self.paths.pdf_dir / f"{decision_id}{ext}")
            if p.exists():
                return p
        return None


def jump_target(value: Any, n: int) -> int | None:
    """Index chosen in the "Go to decision" box, or None if it cannot be read.

    The widget's options are the indices 0..n-1, but after a rerun in which the
    option's display label changed (for example a decision became ``[skipped]``),
    Streamlit can hand back the formatted label ("1. [skipped] Case name") instead
    of the index. Accept an int, a digit string, or a label starting "<number>.".
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        idx = value
    else:
        m = re.match(r"\s*(\d+)(\.)?", str(value))
        if not m:
            return None
        idx = int(m.group(1)) - 1 if m.group(2) else int(m.group(1))
    return idx if 0 <= idx < n else None


def list_known_sets(samples_dir: Path) -> list[str]:
    """``SAMPLE_SETS`` plus every ``validation_topup<k>.csv`` (k >= 1) in ``samples_dir``.

    Lists file names only (nothing is opened), so it is safe before a coder is chosen.
    """
    from mismatch.schemas import SAMPLE_SETS, is_known_set

    topups: list[str] = []
    d = Path(samples_dir)
    if d.is_dir():
        topups = [f.stem for f in d.glob("validation_topup*.csv") if is_known_set(f.stem)]
    topups.sort(key=lambda n: int(n[len("validation_topup"):]))
    return list(SAMPLE_SETS) + topups


# ---------------------------------------------------------------------------
# Highlighting
# ---------------------------------------------------------------------------


def compile_keywords(patterns: Iterable[str], extra_terms: Iterable[str] = ()) -> list[re.Pattern[str]]:
    """Compile config keyword regexes plus literal search terms (case-insensitive)."""
    out: list[re.Pattern[str]] = []
    for p in patterns:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except re.error:
            out.append(re.compile(re.escape(p), re.IGNORECASE))
    for t in extra_terms:
        t = t.strip()
        if t:
            out.append(re.compile(re.escape(t), re.IGNORECASE))
    return out


def find_hits(text: str, patterns: Sequence[re.Pattern[str]]) -> list[tuple[int, int]]:
    """Merged, sorted (start, end) spans of all keyword matches."""
    return find_hits_kinds(text, patterns)[0]


def find_hits_kinds(text: str, verify_patterns: Sequence[re.Pattern[str]],
                    error_patterns: Sequence[re.Pattern[str]] = ()) -> tuple[list[tuple[int, int]], list[str]]:
    """Merged hit spans plus a kind per hit: ``"err"`` or ``"kw"``.

    ``verify_patterns`` are the verification keywords and the coder's own terms;
    ``error_patterns`` are ``passages.error_keywords`` (words describing the error,
    e.g. "does not exist", "fictitious"). A merged hit that contains any
    error-keyword match is of kind ``"err"``.
    """
    spans = sorted(
        [(m.start(), m.end(), "kw") for p in verify_patterns for m in p.finditer(text) if m.end() > m.start()]
        + [(m.start(), m.end(), "err") for p in error_patterns for m in p.finditer(text) if m.end() > m.start()]
    )
    merged: list[tuple[int, int]] = []
    kinds: list[str] = []
    for s, e, k in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            if k == "err":
                kinds[-1] = "err"
        else:
            merged.append((s, e))
            kinds.append(k)
    return merged, kinds


def highlight_html(text: str, hits: Sequence[tuple[int, int]], passages: Sequence[tuple[int, int]],
                   dom_id: str, height_px: int = 720, kinds: Sequence[str] | None = None) -> str:
    """Self-contained HTML for the text pane: shaded passages, marked hits, hit navigation.

    ``kinds`` (one per hit, from :func:`find_hits_kinds`) colours error keywords
    (``data-kind="err"``, pink) differently from verification keywords and the
    coder's own terms (``data-kind="kw"``, yellow). Every hit keeps ``class="kw"``
    so next/previous-hit navigation covers both.

    Hit navigation: toolbar buttons, or keys ``j``/``k`` (next/previous hit) and
    ``n``/``p`` (next/previous passage) when the cursor is not in a text box.
    """
    bounds = {0, len(text)}
    for s, e in list(hits) + list(passages):
        bounds.update((s, e))
    pts = sorted(b for b in bounds if 0 <= b <= len(text))
    hit_starts = {s: i for i, (s, _) in enumerate(hits)}
    psg_starts = {s: i for i, (s, _) in enumerate(passages)}

    def in_spans(pos: int, spans: Sequence[tuple[int, int]]) -> int | None:
        for i, (s, e) in enumerate(spans):
            if s <= pos < e:
                return i
        return None

    parts: list[str] = []
    for a, b in zip(pts, pts[1:]):
        seg = html.escape(text[a:b])
        h = in_spans(a, hits)
        p = in_spans(a, passages)
        if h is not None:
            anchor = f' id="{dom_id}-hit-{h}"' if a in hit_starts else ""
            kind = (kinds[h] if kinds is not None and h < len(kinds) else "kw")
            seg = f'<mark class="kw" data-hit="{h}" data-kind="{kind}"{anchor}>{seg}</mark>'
        if p is not None:
            anchor = f' id="{dom_id}-psg-{p}"' if a in psg_starts else ""
            seg = f'<span class="psg" data-psg="{p}"{anchor}>{seg}</span>'
        parts.append(seg)
    body = "".join(parts)
    n_hits, n_psg = len(hits), len(passages)
    return f"""
<style>
#{dom_id} .bar {{ display:flex; gap:6px; align-items:center; padding:4px 0; font-family:sans-serif; font-size:13px; }}
#{dom_id} .bar button {{ padding:2px 8px; border:1px solid #888; border-radius:4px; background:#f4f4f4; color:#111; cursor:pointer; }}
#{dom_id} .pane {{ height:{height_px}px; overflow-y:auto; white-space:pre-wrap; font-family:Georgia,serif;
  font-size:15px; line-height:1.5; padding:10px 14px; border:1px solid #aaa; border-radius:6px; background:#fffef8; color:#111; }}
#{dom_id} mark.kw {{ background:#ffe066; color:#111; padding:0 1px; }}
#{dom_id} mark.kw[data-kind="err"] {{ background:#ffc9de; color:#111; border-bottom:2px solid #c2255c; }}
#{dom_id} mark.kw.cur {{ background:#ff9f1c; outline:2px solid #d9480f; }}
#{dom_id} span.psg {{ background:#e3f2fd; }}
</style>
<div id="{dom_id}">
  <div class="bar">
    <button type="button" data-act="hit" data-d="-1" title="Previous keyword hit (k)">&#9664; prev hit</button>
    <button type="button" data-act="hit" data-d="1" title="Next keyword hit (j)">next hit &#9654;</button>
    <span class="count">hit <b class="hc">0</b> / {n_hits}</span>
    <span style="width:14px"></span>
    <button type="button" data-act="psg" data-d="-1" title="Previous passage (p)">&#9664; prev passage</button>
    <button type="button" data-act="psg" data-d="1" title="Next passage (n)">next passage &#9654;</button>
    <span class="count">passage <b class="pc">0</b> / {n_psg}</span>
    <span style="margin-left:auto;color:#666"><mark style="background:#ffe066">yellow</mark> = verification keyword or your term,
      <mark style="background:#ffc9de">pink</mark> = error keyword, <span style="background:#e3f2fd">blue</span> = passage; keys j/k, n/p</span>
  </div>
  <div class="pane">{body}</div>
</div>
<script>
(function() {{
  const root = document.getElementById("{dom_id}");
  if (!root) return;
  const pane = root.querySelector(".pane");
  const state = {{hit: -1, psg: -1}};
  const N = {{hit: {n_hits}, psg: {n_psg}}};
  function go(kind, d) {{
    if (!N[kind]) return;
    state[kind] = (state[kind] + d + N[kind]) % N[kind];
    const el = root.querySelector("#{dom_id}-" + kind + "-" + state[kind]);
    if (!el) return;
    if (kind === "hit") {{
      root.querySelectorAll("mark.cur").forEach(m => m.classList.remove("cur"));
      root.querySelectorAll('mark[data-hit="' + state.hit + '"]').forEach(m => m.classList.add("cur"));
      root.querySelector(".hc").textContent = state.hit + 1;
    }} else {{
      root.querySelector(".pc").textContent = state.psg + 1;
    }}
    pane.scrollTop = el.offsetTop - pane.offsetTop - pane.clientHeight / 3;
  }}
  root.querySelectorAll(".bar button").forEach(b =>
    b.addEventListener("click", () => go(b.dataset.act, parseInt(b.dataset.d))));
  window.__mmGo = go;
  if (!window.__mmKeys) {{
    window.__mmKeys = true;
    document.addEventListener("keydown", (e) => {{
      const t = (e.target && e.target.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(t) || (e.target && e.target.isContentEditable)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const m = {{j: ["hit", 1], k: ["hit", -1], n: ["psg", 1], p: ["psg", -1]}}[e.key];
      if (m && window.__mmGo) {{ window.__mmGo(m[0], m[1]); e.preventDefault(); }}
    }});
  }}
}})();
</script>
"""


# ---------------------------------------------------------------------------
# Evidence check (warning only)
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "})


def normalize_for_match(s: str) -> str:
    """NFKC, straight quotes, de-hyphenate line breaks, collapse whitespace, lowercase."""
    s = unicodedata.normalize("NFKC", s).translate(_QUOTES)
    s = re.sub(r"-\s*\n\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def evidence_in_text(evidence: str, normalized_text: str) -> bool:
    """True if the pasted sentence appears verbatim (after normalisation) in the text.

    An ellipsis ("..." or "…") splits the evidence into fragments that must
    each appear, in order.
    """
    ev = normalize_for_match(evidence)
    if not ev:
        return True
    frags = [f.strip() for f in re.split(r"\.\.\.|…", ev) if f.strip()]
    pos = 0
    for f in frags:
        i = normalized_text.find(f, pos)
        if i < 0:
            return False
        pos = i + len(f)
    return True


# ---------------------------------------------------------------------------
# Form <-> Step-1 payload
# ---------------------------------------------------------------------------

#: Session-state keys of the Step-1 form widgets.
A_CATS, A_OTHER_DESC = "a_cats", "a_other_desc"
B_CHECKS, B_EXPLICIT, B_IMPOSED, B_SOURCE, B_EVIDENCE = "b_checks", "b_explicit", "b_imposed", "b_source", "b_ev"
O_DISCLOSURE, O_SANCTION, O_TOOL, O_CONF = "o_disclosure", "o_sanction", "o_tool", "o_conf"
O_NOTES, O_FLAG, O_MULTI = "o_notes", "o_flag", "o_multi"
A_EV_PREFIX = "a_ev_"
YES, NO = "yes", "no"


def a_ev_key(cat: str) -> str:
    return f"{A_EV_PREFIX}{cat}"


def c_judgment_key(cat: str) -> str:
    return f"c_j_{cat}"


def c_rationale_key(cat: str) -> str:
    return f"c_r_{cat}"


def empty_form() -> dict[str, Any]:
    """Blank Step-1 widget values (nothing pre-selected: coders choose every label)."""
    d: dict[str, Any] = {
        A_CATS: [], A_OTHER_DESC: "",
        B_CHECKS: [], B_EXPLICIT: None, B_IMPOSED: None, B_SOURCE: [], B_EVIDENCE: "",
        O_DISCLOSURE: None, O_SANCTION: [], O_TOOL: "", O_CONF: None,
        O_NOTES: "", O_FLAG: False, O_MULTI: False,
    }
    for c in CORE_CATEGORIES + ("other",):
        d[a_ev_key(c)] = ""
    return d


def step1_to_form(step1: Mapping[str, Any] | None) -> dict[str, Any]:
    """Widget values that redisplay a saved Step 1 (the coder's own earlier answers)."""
    d = empty_form()
    if not step1:
        return d
    a = step1.get("variable_a") or {}
    b = step1.get("variable_b") or {}
    o = step1.get("other") or {}
    d[A_CATS] = list(a.get("categories") or [])
    d[A_OTHER_DESC] = a.get("other_description") or ""
    for c, v in (a.get("evidence") or {}).items():
        d[a_ev_key(c)] = v
    d[B_CHECKS] = list(b.get("checks") or [])
    d[B_EXPLICIT] = b.get("explicitness")
    d[B_IMPOSED] = b.get("imposed_or_mentioned")
    d[B_SOURCE] = list(b.get("duty_source") or [])
    d[B_EVIDENCE] = b.get("evidence") or ""
    flag = o.get("ai_disclosure_flag")
    d[O_DISCLOSURE] = YES if flag is True else NO if flag is False else None
    d[O_SANCTION] = list(o.get("sanction_type") or [])
    d[O_TOOL] = o.get("ai_tool_confirmed") or ""
    d[O_CONF] = o.get("coder_confidence")
    d[O_NOTES] = o.get("notes") or ""
    d[O_FLAG] = bool(o.get("flag_for_discussion", False))
    d[O_MULTI] = bool(o.get("multiple_filers_flag", False))
    return d


def form_to_step1(state: Mapping[str, Any]) -> dict[str, Any]:
    """Build the Step-1 payload from widget values (unselected categories dropped)."""
    cats = list(state.get(A_CATS) or [])
    checks = list(state.get(B_CHECKS) or [])
    try:
        mx = max_b_level(checks)
    except ValueError:
        mx = None
    disc = state.get(O_DISCLOSURE)
    return {
        "variable_a": {
            "categories": cats,
            "evidence": {c: str(state.get(a_ev_key(c)) or "") for c in cats
                         if c in CORE_CATEGORIES + ("other",)},
            "other_description": str(state.get(A_OTHER_DESC) or "") if "other" in cats else "",
        },
        "variable_b": {
            "checks": checks,
            "max_level": mx if checks else None,
            "explicitness": state.get(B_EXPLICIT),
            "imposed_or_mentioned": state.get(B_IMPOSED),
            "duty_source": list(state.get(B_SOURCE) or []),
            "evidence": str(state.get(B_EVIDENCE) or ""),
        },
        "other": {
            "ai_disclosure_flag": True if disc == YES else False if disc == NO else None,
            "sanction_type": list(state.get(O_SANCTION) or []),
            "ai_tool_confirmed": str(state.get(O_TOOL) or ""),
            "coder_confidence": state.get(O_CONF),
            "notes": str(state.get(O_NOTES) or ""),
            "flag_for_discussion": bool(state.get(O_FLAG, False)),
            "multiple_filers_flag": bool(state.get(O_MULTI, False)),
        },
    }


# ---------------------------------------------------------------------------
# Simple form (D-042; docs/rulebook.md): 7 questions instead of the full v0 form
# ---------------------------------------------------------------------------

#: Session-state keys of the simple-form widgets. Variable A evidence reuses a_ev_key(cat).
S_EXCLUDED, S_DERIVATIVE = "s_excluded", "s_derivative"
S_NOTES, S_FLAG = "s_notes", "s_flag"


def s_q_key(q: str) -> str:
    """Widget key of a simple-form yes/no question (``a_fabricated`` ... ``b_quote``)."""
    return f"s_{q}"


def s_bev_key(q: str) -> str:
    """Widget key of the pasted duty sentence for B question ``q``."""
    return f"s_ev_{q}"


#: Tags the simple form writes at the start of Notes (defined in schemas, shared with the LLM; D-044).
AUTO_TAGS: tuple[str, ...] = SIMPLE_AUTO_TAGS
_AUTO_TAG_RE = SIMPLE_AUTO_TAG_RE


def empty_simple_form() -> dict[str, Any]:
    """Blank simple-form widget values (nothing pre-selected)."""
    d: dict[str, Any] = {S_EXCLUDED: False, S_DERIVATIVE: False, S_NOTES: "", S_FLAG: False}
    for q in tuple(SIMPLE_A_QUESTIONS) + SIMPLE_B_QUESTIONS:
        d[s_q_key(q)] = None
    for c in CORE_CATEGORIES:
        d[a_ev_key(c)] = ""
    for q in SIMPLE_B_QUESTIONS:
        d[s_bev_key(q)] = ""
    return d


def is_simple(step1: Mapping[str, Any] | None) -> bool:
    """True if a saved Step 1 was made with the simple form."""
    return bool(step1) and (step1.get("other") or {}).get("form") == FORM_SIMPLE


def step1_to_simple_form(step1: Mapping[str, Any] | None) -> dict[str, Any]:
    """Widget values that redisplay a saved simple-form Step 1."""
    d = empty_simple_form()
    if not step1:
        return d
    o = step1.get("other") or {}
    a = step1.get("variable_a") or {}
    b = step1.get("variable_b") or {}
    d[S_EXCLUDED] = bool(o.get("excluded", False))
    d[S_DERIVATIVE] = bool(o.get("derivative", False))
    for q, v in (o.get("answers") or {}).items():
        if v in SIMPLE_ANSWERS:
            d[s_q_key(q)] = v
    for c, v in (a.get("evidence") or {}).items():
        if c in CORE_CATEGORIES:
            d[a_ev_key(c)] = v
    for q, v in (b.get("evidence_parts") or {}).items():
        if q in SIMPLE_B_QUESTIONS:
            d[s_bev_key(q)] = v
    d[S_NOTES] = _AUTO_TAG_RE.sub("", str(o.get("notes") or ""), count=1)
    d[S_FLAG] = bool(o.get("flag_for_discussion", False))
    return d


def simple_form_to_step1(state: Mapping[str, Any]) -> dict[str, Any]:
    """Build a Step-1 payload from the simple form, filling the usual record fields.

    A thin wrapper around :func:`schemas.simple_step1`, the one conversion shared with the
    LLM labeller (D-044): it only reads the widget values. See that function for the rules
    (labels from the answers, empty fields the form does not ask, auto Notes tags).
    """
    answers = {q: state.get(s_q_key(q)) for q in tuple(SIMPLE_A_QUESTIONS) + SIMPLE_B_QUESTIONS}
    evidence = {q: state.get(a_ev_key(c)) for q, c in SIMPLE_A_QUESTIONS.items()}
    evidence.update({q: state.get(s_bev_key(q)) for q in SIMPLE_B_QUESTIONS})
    return simple_step1(excluded=bool(state.get(S_EXCLUDED, False)), derivative=bool(state.get(S_DERIVATIVE, False)),
                        answers=answers, evidence=evidence, notes=state.get(S_NOTES),
                        flag_for_discussion=bool(state.get(S_FLAG, False)))


def simple_level_label(checks: Sequence[str]) -> str:
    """On-screen name of the derived Variable B level for the simple form."""
    mx = max_b_level(checks) if checks else "none_stated"
    return {"none_stated": "none", "existence": "check", "citation": "check",
            "support": "read", "quotation": "quote"}[mx]


def item_category(item: Mapping[str, Any], mapping: Mapping[str, str]) -> str:
    """Our category for one Charlotin item, using config ``charlotin.item_category_mapping``."""
    if item.get("category"):
        return str(item["category"])
    key = f"{item.get('type', '')}: {item.get('subtype', '')}"
    return mapping.get(key, "unmapped")


# ---------------------------------------------------------------------------
# Friendly validation messages
# ---------------------------------------------------------------------------

#: Short on-screen names for categories (used in evidence-box labels and messages).
SHORT_CATEGORY: dict[str, str] = {
    "fabricated": "Fabricated",
    "misrepresented": "Misrepresented",
    "false_quote": "False quotation",
    "other": "Other error",
    "cannot_determine": "Cannot determine",
    # simple-form questions (D-042)
    "a_fabricated": "A1 Fabricated authority",
    "a_misrepresented": "A2 Misrepresented holding",
    "a_false_quote": "A3 False quotation",
    "b_duty": "B1 Duty sentence",
    "b_read": "B2 Read / support",
    "b_quote": "B3 Quotations",
}

_FRIENDLY_RULES: tuple[tuple[str, str], ...] = (
    (r"^variable_a\.categories is empty$", "Error categories (Variable A): choose at least one"),
    (r"^variable_a\.categories has unknown values", "Error categories (Variable A): unknown value"),
    (r"^cannot_determine must be the only", "'Cannot determine' must be the only error category"),
    (r"^variable_a\.evidence missing for (\w+)$", "Supporting sentence for '{0}'"),
    (r"^variable_a\.other_description required", "Describe the 'other' error"),
    (r"^variable_b\.checks is empty", "Checks the court prescribed (Variable B): choose at least one, "
                                      "or 'None stated'"),
    (r"^none_stated cannot be combined", "'None stated' cannot be combined with other checks"),
    (r"^variable_b\.checks has unknown values", "Checks the court prescribed: unknown value"),
    (r"^variable_b\.max_level", "Derived maximum does not match the ticked checks"),
    (r"^variable_b\.explicitness required$", "Explicit or inferred?"),
    (r"^variable_b\.imposed_or_mentioned required$", "Imposed or only mentioned?"),
    (r"^variable_b\.duty_source required", "Source of the duty"),
    (r"^variable_b\.evidence required$", "Supporting sentence(s) for the duty"),
    (r"^other\.sanction_type required", "Sanction type"),
    (r"^other\.coder_confidence required$", "Your confidence"),
    (r"^other\.ai_disclosure_flag", "Court required or discussed disclosure/certification of AI use? (Yes/No)"),
    (r"^answer required: (\w+)$", "Answer Yes or No: '{0}'"),
    (r"^evidence required: (\w+)$", "Paste the court's sentence for '{0}'"),
    (r"^charlotin judgment missing for (\w+)$", "Accept or Reject for '{0}'"),
    (r"^charlotin\.(\w+)\.judgment must be", "Accept or Reject for '{0}'"),
    (r"^charlotin\.(\w+)\.rationale required for reject$", "Rationale for rejecting '{0}'"),
)


def friendly_problem(problem: str) -> str:
    """On-screen wording for one validator message, keeping the validator field name in brackets.

    Example: ``"variable_a.evidence missing for misrepresented"`` becomes
    ``"Supporting sentence for 'Misrepresented' [variable_a.evidence missing for misrepresented]"``.
    The bracketed part is the validator's own field name (``schemas.validate_step1``).
    """
    for pat, text in _FRIENDLY_RULES:
        m = re.search(pat, problem)
        if m:
            args = [SHORT_CATEGORY.get(g, g) for g in m.groups()]
            return f"{text.format(*args)} [{problem}]"
    return problem


def friendly_problems(problems: Iterable[str]) -> list[str]:
    """:func:`friendly_problem` applied to each message."""
    return [friendly_problem(p) for p in problems]
