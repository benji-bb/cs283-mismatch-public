"""Keyword passages around verification and error-description language (spec 3.5; ``schemas.PassageFile``).

Two keyword groups from config ``passages``: ``verification`` (``keywords`` +
``extra_keywords``) and ``error`` (``error_keywords``, the court's description of the
errors, i.e. Variable A evidence). Both feed one set of merged windows; each passage's
``keywords`` list holds ``"<group>:<pattern>"`` for every pattern that matched in it.

Windows of +/- ``passages.window_chars`` characters around every keyword hit are merged
when they overlap, then widened to the nearest whitespace (at most 40 characters) so a
window does not start or end mid-word. Offsets are into the RAW text file
``data/interim/text/<id>.txt`` and always satisfy ``passage["text"] == raw[start:end]``.

Passages are a navigation aid for coders (who always see the full text) and the LLM input.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping

from .schemas import SCHEMA_VERSION, Passage, PassageFile

SNAP_CHARS = 40


GROUP_VERIFICATION = "verification"
GROUP_ERROR = "error"


def keyword_groups(pcfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(group, pattern) pairs: ``keywords`` + ``extra_keywords`` are group "verification",
    ``error_keywords`` are group "error". Order preserved; duplicates within a group dropped;
    every regex compiled once so a bad pattern in config fails early."""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for group, pats in ((GROUP_VERIFICATION, list(pcfg.get("keywords") or []) + list(pcfg.get("extra_keywords") or [])),
                        (GROUP_ERROR, list(pcfg.get("error_keywords") or []))):
        for p in pats:
            if (group, p) not in seen:
                re.compile(p)
                seen.add((group, p))
                out.append((group, p))
    return out


def keyword_patterns(pcfg: Mapping[str, Any]) -> list[str]:
    """Tagged keyword list ``"<group>:<pattern>"`` used to build windows (see :func:`split_tag`)."""
    return [f"{g}:{p}" for g, p in keyword_groups(pcfg)]


def split_tag(tagged: str) -> tuple[str, str]:
    """``"error:fictitious"`` -> ``("error", "fictitious")``; untagged strings get group ""."""
    g, sep, p = tagged.partition(":")
    if sep and g in (GROUP_VERIFICATION, GROUP_ERROR):
        return g, p
    return "", tagged


def keywords_config_hash(pcfg: Mapping[str, Any]) -> str:
    """SHA-256 of the settings that determine passages (both keyword groups + window size)."""
    payload = {"keywords": keyword_patterns(pcfg), "window_chars": int(pcfg.get("window_chars", 400)),
               "snap_chars": SNAP_CHARS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _snap(text: str, pos: int, direction: int) -> int:
    """Move ``pos`` outward (direction -1 = left, +1 = right) to whitespace, up to SNAP_CHARS."""
    n = len(text)
    if direction < 0:
        for k in range(SNAP_CHARS + 1):
            p = pos - k
            if p <= 0:
                return 0
            if text[p - 1].isspace():
                return p
        return pos
    for k in range(SNAP_CHARS + 1):
        p = pos + k
        if p >= n:
            return n
        if text[p].isspace():
            return p
    return pos


def find_passages(text: str, patterns: Iterable[str], window: int) -> list[Passage]:
    """Merged keyword windows with the patterns that matched inside each."""
    hits: list[tuple[int, int, str]] = []
    for pat in patterns:
        regex = split_tag(pat)[1]   # tagged "<group>:<regex>" or a plain regex
        for m in re.finditer(regex, text, flags=re.IGNORECASE):
            hits.append((m.start(), m.end(), pat))
    if not hits:
        return []
    hits.sort()
    spans: list[list[Any]] = []  # [start, end, set(patterns)]
    for s, e, pat in hits:
        ws = _snap(text, max(0, s - window), -1)
        we = _snap(text, min(len(text), e + window), +1)
        if spans and ws <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], we)
            spans[-1][2].add(pat)
        else:
            spans.append([ws, we, {pat}])
    order = {p: i for i, p in enumerate(patterns)}
    return [Passage(start=s, end=e, text=text[s:e], keywords=sorted(k, key=lambda p: order.get(p, 0)))
            for s, e, k in spans]


def build_passage_file(decision_id: str, raw_text: str, text_sha256: str, pcfg: Mapping[str, Any]) -> PassageFile:
    """Assemble the PassageFile dict for one decision."""
    window = int(pcfg.get("window_chars", 400))
    return PassageFile(
        schema_version=SCHEMA_VERSION,
        decision_id=str(decision_id),
        text_sha256=text_sha256,
        window_chars=window,
        keywords_config_hash=keywords_config_hash(pcfg),
        passages=find_passages(raw_text, keyword_patterns(pcfg), window),
    )


def validate_passage_file(pf: Mapping[str, Any], raw_text: str) -> list[str]:
    """Problems with a passage file against its raw text (empty list = valid)."""
    probs = []
    last_end = -1
    for i, p in enumerate(pf.get("passages", [])):
        if not (0 <= p["start"] < p["end"] <= len(raw_text)):
            probs.append(f"passage {i}: offsets out of range")
        elif raw_text[p["start"]:p["end"]] != p["text"]:
            probs.append(f"passage {i}: text does not match raw[start:end]")
        if p["start"] <= last_end:
            probs.append(f"passage {i}: overlaps previous passage")
        last_end = p["end"]
        if not p.get("keywords"):
            probs.append(f"passage {i}: no keywords")
    return probs
