"""Verify that every LLM supporting sentence appears in the decision text (spec 7.3).

Method, per evidence string:

1. ``exact``: after normalising both the quote and the decision text with
   ``text_extract.normalise`` (NFKC, curly-to-straight quotes, de-hyphenation across line
   breaks, whitespace collapse), the quote is a substring of the text. A quote containing
   an ellipsis ("..." or the ellipsis character) is split into segments and every segment
   must be found, in order.
2. ``fuzzy``: otherwise, the best-matching window of the text is located and compared at
   the token level (normalised Levenshtein similarity over lower-cased word tokens). The
   quote passes if similarity >= the configured threshold (default 0.95).
3. ``not_found``: neither passes.

LLM-specific screens (D-030d), applied by :func:`check_labels` before matching:

* ``ellipsis``: the quote contains ``...`` or the ellipsis character and the whole quote,
  dots included, is not one contiguous substring of the normalised text. An ellipsis the
  court itself wrote passes; segments joined across a gap never do (D-030d, D-033a).
* ``too_short``: the quote has fewer than ``min_tokens`` word tokens (default 4).

``not_found``, ``ellipsis`` and ``too_short`` are all failures: the decision is re-queued
once, and failures that remain are marked ``unresolved``.

Nothing is repaired: the quote stored in the output is never replaced by the matched text.
The matched span and score are reported so a human can audit fuzzy matches.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .schemas import CORE_CATEGORIES, FORM_SIMPLE, SIMPLE_A_QUESTIONS, SIMPLE_B_QUESTIONS

# --- normalisation ---------------------------------------------------------
# Evidence matching uses exactly the data engineer's normaliser, the one that produced the
# stored .norm.txt files. There is no fallback: a missing text_extract is an install error.
from .text_extract import normalise as _normalise  # noqa: E402

NORMALISE_SOURCE = "mismatch.text_extract.normalise"


def normaliser_identity() -> str:
    """SHA-256 of the normaliser's source code (part of the run's request fingerprint)."""
    import hashlib
    import inspect

    from . import text_extract

    try:
        src = inspect.getsource(text_extract.normalise)
    except (OSError, TypeError):  # pragma: no cover - source unavailable (frozen install)
        src = NORMALISE_SOURCE
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def normalise(text: str) -> str:
    """Normalise text for matching (delegates to ``text_extract.normalise`` when present)."""
    return _normalise(text or "")


_ELLIPSIS_RE = re.compile(r"\s*(?:\.\s*\.\s*\.|…)\s*")
_TOKEN_RE = re.compile(r"\w+(?:['\-]\w+)*", re.UNICODE)


@dataclass
class MatchResult:
    method: str             # exact | fuzzy | not_found | empty | ellipsis | too_short
    score: float            # 1.0 for exact; token similarity for fuzzy / best not_found
    span: tuple[int, int] | None  # character span in the normalised text
    matched_text: str       # text found at span (for audit only; never written back as the quote)

    def as_dict(self) -> dict[str, Any]:
        return {"method": self.method, "score": round(self.score, 4),
                "span": list(self.span) if self.span else None, "matched_text": self.matched_text}


class NormalisedText:
    """A decision text normalised once, with a token index for fuzzy matching."""

    def __init__(self, text: str, already_normalised: bool = False) -> None:
        self.text = text if already_normalised else normalise(text)
        self.lower = self.text.lower()
        self.tokens: list[str] = []
        self.starts: list[int] = []
        self.ends: list[int] = []
        for m in _TOKEN_RE.finditer(self.lower):
            self.tokens.append(m.group(0))
            self.starts.append(m.start())
            self.ends.append(m.end())

    def _token_index_at(self, char_pos: int) -> int:
        import bisect
        return max(0, min(len(self.starts) - 1, bisect.bisect_right(self.starts, char_pos) - 1))

    def find(self, quote: str, threshold: float = 0.95) -> MatchResult:
        q = normalise(quote)
        if not q:
            return MatchResult("empty", 0.0, None, "")
        segments = [s for s in _ELLIPSIS_RE.split(q) if s.strip()]
        # exact, segment by segment, in order
        pos = 0
        first = None
        last_end = None
        for seg in segments:
            i = self.text.find(seg, pos)
            if i < 0:
                break
            first = i if first is None else first
            last_end = i + len(seg)
            pos = last_end
        else:
            assert first is not None and last_end is not None
            return MatchResult("exact", 1.0, (first, last_end), self.text[first:last_end])
        # fuzzy: every segment must reach the threshold
        worst = 1.0
        spans: list[tuple[int, int]] = []
        for seg in segments:
            score, span = self._fuzzy_segment(seg)
            worst = min(worst, score)
            if span:
                spans.append(span)
        span = (min(s[0] for s in spans), max(s[1] for s in spans)) if spans else None
        matched = self.text[span[0]:span[1]] if span else ""
        if worst >= threshold and span:
            return MatchResult("fuzzy", worst, span, matched)
        return MatchResult("not_found", worst if spans else 0.0, span, matched)

    def _fuzzy_segment(self, seg: str) -> tuple[float, tuple[int, int] | None]:
        qtok = [m.group(0) for m in _TOKEN_RE.finditer(seg.lower())]
        if not qtok or not self.tokens:
            return 0.0, None
        # locate the most similar region at character level, then score at token level
        al = fuzz.partial_ratio_alignment(seg.lower(), self.lower)
        if al is None:
            return 0.0, None
        n = len(qtok)
        centre = self._token_index_at(al.dest_start)
        lo = max(0, centre - n)
        hi = min(len(self.tokens), centre + 2 * n + 2)
        best = (0.0, None)
        for length in range(max(1, n - 2), n + 3):
            for i in range(lo, max(lo, hi - length) + 1):
                window = self.tokens[i:i + length]
                if not window:
                    continue
                s = Levenshtein.normalized_similarity(qtok, window)
                if s > best[0]:
                    best = (s, (self.starts[i], self.ends[i + len(window) - 1]))
        return best


# --- which evidence strings a label set carries -----------------------------


def evidence_items(labels: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ``(path, quote)`` for every evidence string that must be verified.

    Simple-form records (``other.form == "simple_v1"``; every LLM label since label_v3,
    D-044): one path per "yes" answer, taken from ``other.answers`` so a "yes" whose
    sentence is missing still appears (as an empty quote, which fails):

    * ``variable_a.evidence.<cat>`` for A1-A3 (a_fabricated -> fabricated, ...);
    * ``variable_b.evidence_parts.<question>`` for B1-B3 (b_duty, b_read, b_quote).

    Full-form records (``full_v0``):

    * ``variable_a.evidence.<cat>`` for every selected category that requires evidence
      (core categories and ``other``).
    * ``variable_b.evidence`` when a duty is stated.
    * ``other.evidence.<field>`` when non-empty.
    """
    out: list[tuple[str, str]] = []
    a = labels.get("variable_a") or {}
    ev = a.get("evidence") or {}
    o = labels.get("other") or {}
    if o.get("form") == FORM_SIMPLE:
        ans = {} if o.get("excluded") else (o.get("answers") or {})
        for q, c in SIMPLE_A_QUESTIONS.items():
            if ans.get(q) == "yes":
                out.append((f"variable_a.evidence.{c}", str(ev.get(c, "") or "")))
        parts = (labels.get("variable_b") or {}).get("evidence_parts") or {}
        if ans.get("b_duty") == "yes":
            for q in SIMPLE_B_QUESTIONS:
                if ans.get(q) == "yes":
                    out.append((f"variable_b.evidence_parts.{q}", str(parts.get(q, "") or "")))
        return out
    for c in a.get("categories") or []:
        if c in CORE_CATEGORIES + ("other",):
            out.append((f"variable_a.evidence.{c}", str(ev.get(c, ""))))
    b = labels.get("variable_b") or {}
    checks = b.get("checks") or []
    if checks and checks != ["none_stated"]:
        out.append(("variable_b.evidence", str(b.get("evidence", ""))))
    oev = (labels.get("other") or {}).get("evidence") or {}
    for k in sorted(oev):
        if str(oev[k]).strip():
            out.append((f"other.evidence.{k}", str(oev[k])))
    return out


#: Methods that count as a failed quote (re-queue once, then ``unresolved``).
FAILED_METHODS: frozenset[str] = frozenset({"not_found", "ellipsis", "too_short"})
DEFAULT_MIN_TOKENS = 4


def has_ellipsis(quote: str) -> bool:
    """True if the (normalised) quote contains ``...`` (with or without spaces) or ``…``."""
    return _ELLIPSIS_RE.search(normalise(quote)) is not None or "\u2026" in (quote or "")


def n_tokens(quote: str) -> int:
    return len(_TOKEN_RE.findall(normalise(quote).lower()))


def check_quote(quote: str, text: NormalisedText, threshold: float, *, min_tokens: int = DEFAULT_MIN_TOKENS,
                reject_ellipsis: bool = True) -> MatchResult:
    """Check one LLM quote.

    Order: empty -> ``not_found``; fewer than ``min_tokens`` words -> ``too_short``; a quote
    containing an ellipsis is accepted (``exact``) only if the whole quote, dots included,
    is one contiguous substring of the normalised text (the court wrote the ellipsis);
    otherwise ``ellipsis`` (gap-joined segments are never accepted; D-030d / D-033a).
    Quotes without an ellipsis: exact, then fuzzy matching.
    """
    if not str(quote or "").strip():
        return MatchResult("not_found", 0.0, None, "")
    if n_tokens(quote) < int(min_tokens):
        return MatchResult("too_short", 0.0, None, "")
    if reject_ellipsis and has_ellipsis(quote):
        q = normalise(quote)
        i = text.text.find(q)
        if i >= 0:
            return MatchResult("exact", 1.0, (i, i + len(q)), text.text[i:i + len(q)])
        return MatchResult("ellipsis", 0.0, None, "")
    r = text.find(quote, threshold)
    if r.method == "empty":
        return MatchResult("not_found", 0.0, None, "")
    return r


def check_labels(labels: Mapping[str, Any], text: NormalisedText, threshold: float, *,
                 min_tokens: int = DEFAULT_MIN_TOKENS, reject_ellipsis: bool = True) -> dict[str, MatchResult]:
    """Check every evidence string of one label set. Empty required quotes are ``not_found``."""
    return {path: check_quote(quote, text, threshold, min_tokens=min_tokens, reject_ellipsis=reject_ellipsis)
            for path, quote in evidence_items(labels)}


def failed_paths(results: Mapping[str, MatchResult]) -> list[str]:
    return [p for p, r in results.items() if r.method in FAILED_METHODS]


def summarise(methods: Iterable[str]) -> dict[str, int]:
    counts = {"exact": 0, "fuzzy": 0, "not_found": 0, "ellipsis": 0, "too_short": 0, "unresolved": 0}
    for m in methods:
        counts[m] = counts.get(m, 0) + 1
    return counts
