"""Fetch decision texts (spec section 3.3). All network access goes through ``mismatch.http``.

Sources, in order (D-015):

1. **Charlotin-hosted PDF** (``source_kind == "charlotin_pdf"``; relative ``/documents/...``
   paths were already resolved against ``charlotin.site_root`` by script 02, and absolute
   Charlotin URLs are accepted as well).
2. **External PDF** linked from Charlotin (``source_kind == "external_pdf"``).
3. **CourtListener fallback** for blog/web-page sources (``external_other``) and rows with
   no link (``missing``). It runs ONLY when the ``COURTLISTENER_TOKEN`` environment
   variable is set; otherwise those rows get ``status = not_retrievable`` with a reason.

Raw files go to ``data/raw/decisions/<decision_id>.<ext>`` and are never overwritten.
The manifest ``data/raw/decisions/manifest.csv`` is an append-only log; the *current*
status of a decision is its last row (:func:`current_manifest`).
"""
from __future__ import annotations

import datetime as dt
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import quote, urlencode, urlsplit

import pandas as pd

from .config import resolve, sha256_bytes, sha256_file
from .http import (COURTLISTENER_BASE, BudgetExceeded, HttpClient, HttpError, QuotaExceeded,
                   RobotsDisallowed, ThrottleStateError, courtlistener_usage)

#: Errors that must stop a batch rather than become a manifest row.
STOP_ERRORS = (QuotaExceeded, BudgetExceeded, ThrottleStateError)


class UsageFormatError(ValueError):
    """CourtListener /api-usage/ JSON does not have the fields this code expects."""

MANIFEST_COLUMNS: list[str] = [
    "decision_id", "source", "url", "status", "bytes", "sha256", "retrieved_at", "error",
    "file",          # extra: local file name inside data/raw/decisions ("" if none)
    "match_score",   # extra: CourtListener match confidence (blank for other sources)
]

#: Statuses that mean "we have a usable raw file".
OK_STATUSES = {"ok"}
#: Statuses that ``scripts/03 --refresh-failed`` fetches again (bypassing the HTTP cache).
REFRESHABLE_STATUSES = {"http_error", "not_pdf"}
RAW_EXTENSIONS = (".pdf", ".html", ".txt")
TOKEN_ENV = "COURTLISTENER_TOKEN"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ---------------------------------------------------------------------- manifest
def read_manifest(path: Path | str) -> pd.DataFrame:
    """Read the append-only manifest (empty frame with the right columns if absent)."""
    p = resolve(path)
    if not p.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in MANIFEST_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df[MANIFEST_COLUMNS]


def current_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Last manifest row per decision_id (the current status)."""
    if df.empty:
        return df
    return df.drop_duplicates("decision_id", keep="last").reset_index(drop=True)


def append_manifest(path: Path | str, rows: Iterable[Mapping[str, Any]]) -> int:
    """Append rows to the manifest (creates it with a header). Returns rows written."""
    rows = list(rows)
    if not rows:
        return 0
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{c: ("" if r.get(c) is None else r.get(c)) for c in MANIFEST_COLUMNS} for r in rows])
    df.to_csv(p, mode="a", header=not p.exists(), index=False)
    return len(rows)


def existing_raw_file(dec_dir: Path, decision_id: str) -> Path | None:
    """The raw file already on disk for a decision, if any."""
    for ext in RAW_EXTENSIONS:
        p = dec_dir / f"{decision_id}{ext}"
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------- planning
@dataclass
class FetchTask:
    """What script 03 will do for one decision."""

    decision_id: str
    source_kind: str
    url: str
    action: str      # have_file | fetch | courtlistener | not_retrievable
    reason: str = ""
    case_name: str = ""
    court_raw: str = ""
    date: str = ""   # ISO date or ""


def plan_tasks(frame: pd.DataFrame, dec_dir: Path, courtlistener_available: bool) -> list[FetchTask]:
    """Decide an action for every frame row (pure; no network)."""
    tasks: list[FetchTask] = []
    for _, r in frame.iterrows():
        did = str(r["decision_id"])
        kind = str(r.get("source_kind") or "missing")
        url = str(r.get("source_url") or "")
        date = r.get("date")
        date_s = "" if date is None or pd.isna(date) else pd.Timestamp(date).date().isoformat()
        base = dict(decision_id=did, source_kind=kind, url=url, case_name=str(r.get("case_name") or ""),
                    court_raw=str(r.get("court_raw") or ""), date=date_s)
        if existing_raw_file(dec_dir, did) is not None:
            tasks.append(FetchTask(action="have_file", **base))
        elif kind in ("charlotin_pdf", "external_pdf") and url:
            tasks.append(FetchTask(action="fetch", **base))
        elif courtlistener_available:
            tasks.append(FetchTask(action="courtlistener", reason=f"source_kind={kind}", **base))
        else:
            why = {"external_other": "source is a web page/blog, not a decision PDF",
                   "missing": "no source link in Charlotin",
                   "charlotin_other": "Charlotin link is not a PDF",
                   "unparseable": "source cell is not a URL"}.get(kind, f"source_kind={kind}")
            tasks.append(FetchTask(action="not_retrievable",
                                   reason=f"{why}; CourtListener fallback not run ({TOKEN_ENV} not set; D-015)",
                                   **base))
    return tasks


def source_label(kind: str) -> str:
    return {"charlotin_pdf": "charlotin", "external_pdf": "external"}.get(kind, kind)


# ---------------------------------------------------------------------- PDF fetch
def record_existing(task: FetchTask, path: Path, client: HttpClient | None,
                    last_ok: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Manifest row for a raw file that is already on disk (no network).

    ``last_ok`` is the decision's last manifest row with status ok, if any. For a
    CourtListener text (.txt/.html) its source and URL are kept (the frame's URL is the
    Charlotin link, not where the text came from).
    """
    retrieved = ""
    if client is not None and task.url:
        hit = client.cached(task.url)
        if hit is not None and hit.fetched_at:
            retrieved = dt.datetime.fromtimestamp(hit.fetched_at, dt.timezone.utc).isoformat()
    if not retrieved:
        retrieved = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat()
    src = source_label(task.source_kind) if path.suffix == ".pdf" else "courtlistener"
    url = task.url
    extra: dict[str, Any] = {}
    if path.suffix != ".pdf" and last_ok is not None and str(last_ok.get("file", "")) == path.name:
        src = str(last_ok.get("source") or src)
        url = str(last_ok.get("url") or url)
        extra["match_score"] = last_ok.get("match_score", "")
        if last_ok.get("retrieved_at"):
            retrieved = str(last_ok["retrieved_at"])
    return {"decision_id": task.decision_id, "source": src, "url": url, "status": "ok",
            "bytes": path.stat().st_size, "sha256": sha256_file(path), "retrieved_at": retrieved,
            "error": "", "file": path.name, **extra}


def last_ok_rows(manifest: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """decision_id -> its last manifest row with status ok."""
    if manifest.empty:
        return {}
    ok = manifest[manifest["status"].isin(OK_STATUSES)].drop_duplicates("decision_id", keep="last")
    return {str(r["decision_id"]): dict(r) for _, r in ok.iterrows()}


def write_raw(dec_dir: Path, name: str, data: bytes) -> Path:
    """Write a raw file once, read-only. Never overwrites."""
    p = dec_dir / name
    if p.exists():
        return p
    dec_dir.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    p.chmod(0o444)
    return p


#: PDF readers accept the ``%PDF-`` header anywhere in the first 1024 bytes. Some court
#: e-filing systems put a one-line docketing prefix before it (seen in Phase 5: four
#: Charlotin PDFs start with "Cas:25-2021:Typ:bkbk:Dat:...:Cap:<caption>\n%PDF-1.6").
PDF_HEADER_WINDOW = 1024


def pdf_header_offset(content: bytes) -> int | None:
    """Byte offset of ``%PDF-`` within the first PDF_HEADER_WINDOW bytes, or None."""
    i = content.find(b"%PDF-", 0, PDF_HEADER_WINDOW + 5)
    return i if 0 <= i <= PDF_HEADER_WINDOW else None


def describe_non_pdf(content: bytes, ctype: str) -> str:
    """Human-readable description of a body that is not a PDF (what was actually received)."""
    head = content[:512].lstrip().lower()
    if not content:
        kind = "empty body"
    elif head.startswith((b"<!doctype html", b"<html")) or b"<html" in head[:200]:
        kind = "an HTML page"
    elif head.startswith((b"{", b"[")):
        kind = "JSON"
    elif head.startswith(b"<?xml") or head.startswith(b"<"):
        kind = "XML/markup"
    else:
        try:
            content[:512].decode("utf-8")
            kind = "plain text"
        except UnicodeDecodeError:
            kind = "binary data"
    return (f"body is not a PDF: {kind}, {len(content)} bytes, no %PDF- header in the first "
            f"{PDF_HEADER_WINDOW} bytes (Content-Type header {ctype!r}); starts {content[:60]!r}")


def fetch_pdf(client: HttpClient, task: FetchTask, dec_dir: Path, refresh: bool = False) -> dict[str, Any]:
    """Fetch one PDF through http.py and return its manifest row.

    Raises QuotaExceeded / BudgetExceeded / ThrottleStateError (callers stop); other HTTP problems
    become a manifest row with a non-ok status. ``refresh=True`` bypasses the HTTP cache
    (used by ``scripts/03 --refresh-failed``).
    """
    row = {"decision_id": task.decision_id, "source": source_label(task.source_kind), "url": task.url,
           "status": "", "bytes": "", "sha256": "", "retrieved_at": now_iso(), "error": "", "file": ""}
    try:
        resp = client.get(task.url, refresh=refresh)
    except STOP_ERRORS:
        raise
    except RobotsDisallowed as exc:
        return {**row, "status": "robots_disallowed", "error": str(exc)}
    except HttpError as exc:
        return {**row, "status": "http_error", "error": str(exc)}
    if resp.fetched_at:
        row["retrieved_at"] = dt.datetime.fromtimestamp(resp.fetched_at, dt.timezone.utc).isoformat()
    row.update(bytes=len(resp.content), sha256=sha256_bytes(resp.content))
    if not resp.ok:
        return {**row, "status": "http_error", "error": f"HTTP {resp.status_code}"}
    if pdf_header_offset(resp.content) is None:
        ctype = resp.headers.get("Content-Type", resp.headers.get("content-type", ""))
        return {**row, "status": "not_pdf", "error": describe_non_pdf(resp.content, ctype)}
    p = write_raw(dec_dir, f"{task.decision_id}.pdf", resp.content)
    return {**row, "status": "ok", "file": p.name}


# ---------------------------------------------------------------------- CourtListener
def courtlistener_token() -> str | None:
    """The CourtListener token from the environment, or None. Never printed."""
    tok = os.environ.get(TOKEN_ENV, "").strip()
    return tok or None


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\bv(s)?\.?\b", " v ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(inc|llc|ltd|co|corp|et al|the|of|and)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def courtlistener_search_url(case_name: str, date_iso: str, window_days: int) -> str:
    """v4 search URL (type=o) filtering by case name and a filing-date window via ``q`` operators.

    The ``caseName:`` and ``dateFiled:[a TO b]`` operator syntax follows CourtListener's
    search help pages [UNVERIFIED against a live response until a token exists].
    """
    words = _norm_name(case_name).replace(" v ", " ").split()
    q = "caseName:(" + " ".join(words[:8]) + ")" if words else ""
    if date_iso:
        d = dt.date.fromisoformat(date_iso)
        a, b = d - dt.timedelta(days=window_days), d + dt.timedelta(days=window_days)
        q += f" dateFiled:[{a.isoformat()} TO {b.isoformat()}]"
    return COURTLISTENER_BASE + "search/?" + urlencode({"type": "o", "q": q.strip()}, quote_via=quote)


def score_match(case_name: str, court_raw: str, date_iso: str, result: Mapping[str, Any],
                window_days: int, weights: Mapping[str, float] | None = None) -> float:
    """Match confidence in [0, 1] for one CourtListener search result.

    name: rapidfuzz token_set_ratio of normalised case names; date: 1 at the same day,
    falling linearly to 0 at ``window_days``; court: 1 if the Charlotin court string's
    state (or "federal" marker) appears in the result's court name, else 0.
    """
    from rapidfuzz import fuzz

    from . import courts

    w = {"name": 0.6, "date": 0.25, "court": 0.15, **(weights or {})}
    name = fuzz.token_set_ratio(_norm_name(case_name), _norm_name(str(result.get("caseName", "")))) / 100.0
    date_s = 0.0
    rd = str(result.get("dateFiled") or "")[:10]
    if date_iso and rd:
        try:
            gap = abs((dt.date.fromisoformat(rd) - dt.date.fromisoformat(date_iso)).days)
            date_s = max(0.0, 1.0 - gap / max(1, window_days))
        except ValueError:
            date_s = 0.0
    state = courts.classify(court_raw).state
    court_name = str(result.get("court") or "")
    court_s = 1.0 if state and state.lower() in court_name.lower() else 0.0
    return round(w["name"] * name + w["date"] * date_s + w["court"] * court_s, 4)


def check_courtlistener_quota(client: HttpClient, token: str, min_remaining: int,
                              min_window_seconds: int = 3600) -> tuple[bool, int, dict]:
    """Return (ok_to_continue, smallest remaining, raw usage JSON) from ``/api-usage/``.

    Only windows of at least ``min_window_seconds`` (default: the hourly and daily ones)
    count toward ``remaining``: the per-minute window never has more than 5 left, so
    comparing it with ``min_remaining_quota`` would block every batch, and http.py's
    throttle already spaces requests to respect it. Any ``blocked`` window stops the batch.
    """
    usage = courtlistener_usage(client, token)
    raw_rows = usage.get("current_usage") if isinstance(usage, dict) else None
    if not isinstance(raw_rows, list) or not all(isinstance(r, dict) for r in raw_rows):
        keys = sorted(usage) if isinstance(usage, dict) else type(usage).__name__
        raise UsageFormatError(f"/api-usage/ has no 'current_usage' list of objects (top-level keys: {keys}).")
    rows = [r for r in raw_rows if r.get("scope", "user") == "user"]
    if rows and not any("window_seconds" in r for r in rows):
        keys = sorted({k for r in rows for k in r})
        raise UsageFormatError(
            f"/api-usage/ rows have no 'window_seconds' field, so the hourly/daily windows cannot be told "
            f"apart from the per-minute one (the field name is [UNVERIFIED]). Keys received: {keys}. "
            f"Update fetch.check_courtlistener_quota to the real field name before running a batch.")
    long_rows = [r for r in rows if int(r.get("window_seconds") or min_window_seconds) >= min_window_seconds]
    remaining = min((int(r.get("remaining", 0)) for r in long_rows), default=0)
    blocked = any(r.get("blocked") for r in rows)
    return (not blocked and remaining > min_remaining), remaining, usage


def _cl_get_json(client: HttpClient, url: str, auth: Mapping[str, str], what: str,
                 refresh: bool) -> tuple[Any, str, str]:
    """GET a CourtListener JSON URL. Returns (json or None, status, error).

    QuotaExceeded / BudgetExceeded propagate (callers stop cleanly). robots.txt refusals,
    other HTTP failures and malformed JSON become a status (robots_disallowed / http_error).
    """
    try:
        resp = client.get(url, headers=auth, refresh=refresh)
    except STOP_ERRORS:
        raise
    except RobotsDisallowed as exc:
        return None, "robots_disallowed", f"{what}: {exc}"
    except HttpError as exc:
        return None, "http_error", f"{what}: {exc}"
    if not resp.ok:
        return None, "http_error", f"{what} HTTP {resp.status_code}"
    try:
        data = resp.json()
    except ValueError as exc:     # includes json.JSONDecodeError and UnicodeDecodeError
        return None, "http_error", f"{what}: response is not valid JSON ({type(exc).__name__})"
    if not isinstance(data, dict):
        return None, "http_error", f"{what}: unexpected JSON ({type(data).__name__}, expected an object)"
    return data, "", ""


def fetch_courtlistener(client: HttpClient, token: str, task: FetchTask, dec_dir: Path,
                        cl_cfg: Mapping[str, Any], refresh: bool = False
                        ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Search CourtListener; fetch the best match's opinion text if confident enough.

    Returns (manifest row, review row or None). Low-confidence matches are NOT used:
    they go to the manual review list with status ``needs_review``. Network failures
    become ``robots_disallowed`` / ``http_error`` rows; QuotaExceeded and BudgetExceeded
    propagate so script 03 can stop cleanly.
    """
    window = int(cl_cfg.get("date_window_days", 30))
    accept = float(cl_cfg.get("accept_score", 0.85))
    auth = {"Authorization": f"Token {token}"}
    url = courtlistener_search_url(task.case_name, task.date, window)
    row = {"decision_id": task.decision_id, "source": "courtlistener", "url": url, "status": "",
           "bytes": "", "sha256": "", "retrieved_at": now_iso(), "error": "", "file": "", "match_score": ""}
    data, status, err = _cl_get_json(client, url, auth, "search", refresh)
    if data is None:
        return {**row, "status": status, "error": err}, None
    results = [r for r in (data.get("results") or []) if isinstance(r, dict)]
    if not results:
        return {**row, "status": "not_retrievable", "error": "no CourtListener search results"}, None
    scored = sorted(((score_match(task.case_name, task.court_raw, task.date, r, window), i, r)
                     for i, r in enumerate(results)), key=lambda t: (-t[0], t[1]))
    best_score, _, best = scored[0]
    review = {"decision_id": task.decision_id, "case_name": task.case_name, "court_raw": task.court_raw,
              "date": task.date, "cl_case_name": best.get("caseName", ""), "cl_court": best.get("court", ""),
              "cl_date_filed": best.get("dateFiled", ""), "cl_cluster_id": best.get("cluster_id", ""),
              "cl_absolute_url": best.get("absolute_url", ""), "match_score": best_score,
              "n_results": len(results)}
    row["match_score"] = best_score
    if best_score < accept:
        return {**row, "status": "needs_review",
                "error": f"best match score {best_score:.2f} < accept_score {accept:.2f}"}, review
    ops = best.get("opinions") or []
    if not ops or not isinstance(ops[0], dict) or not ops[0].get("id"):
        return {**row, "status": "not_retrievable", "error": "matched cluster has no opinion id"}, review
    op_url = f"{COURTLISTENER_BASE}opinions/{ops[0]['id']}/"
    op, status, err = _cl_get_json(client, op_url, auth, "opinion", refresh)
    if op is None:
        return {**row, "url": op_url, "status": status, "error": err}, review
    text, ext = (op.get("plain_text") or "").strip(), ".txt"
    if not text:
        for key in ("html_with_citations", "html", "html_lawbox", "html_columbia", "xml_harvard"):
            if (op.get(key) or "").strip():
                text, ext = op[key], ".html"
                break
    if not text:
        return {**row, "url": op_url, "status": "not_retrievable", "error": "opinion has no text fields"}, review
    data = text.encode("utf-8")
    p = write_raw(dec_dir, f"{task.decision_id}{ext}", data)
    return {**row, "url": op_url, "status": "ok", "bytes": len(data), "sha256": sha256_bytes(data),
            "file": p.name}, review


def host_of(url: str) -> str:
    return urlsplit(url).netloc
