"""Fetch decision texts (spec section 3.3). All network access goes through ``mismatch.http``.

Sources, in order (D-015):

1. **Charlotin-hosted PDF** (``source_kind == "charlotin_pdf"``; relative ``/documents/...``
   paths were already resolved against ``charlotin.site_root`` by script 02, and absolute
   Charlotin URLs are accepted as well).
2. **External PDF** linked from Charlotin (``source_kind == "external_pdf"``), fetched as a
   plain file from whatever host the link points to.

Blog/web-page sources (``external_other``) and rows with no link (``missing``) get
``status = not_retrievable`` with a reason; no other source is searched.

Raw files go to ``data/raw/decisions/<decision_id>.<ext>`` and are never overwritten.
The manifest ``data/raw/decisions/manifest.csv`` is an append-only log; the *current*
status of a decision is its last row (:func:`current_manifest`).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

import pandas as pd

from .config import resolve, sha256_bytes, sha256_file
from .http import (BudgetExceeded, HttpClient, HttpError, QuotaExceeded, RobotsDisallowed,
                   ThrottleStateError)

#: Errors that must stop a batch rather than become a manifest row.
STOP_ERRORS = (QuotaExceeded, BudgetExceeded, ThrottleStateError)


MANIFEST_COLUMNS: list[str] = [
    "decision_id", "source", "url", "status", "bytes", "sha256", "retrieved_at", "error",
    "file",          # extra: local file name inside data/raw/decisions ("" if none)
    "match_score",   # legacy column, always blank; kept so the append-only manifest header stays valid
]

#: Statuses that ``scripts/03 --refresh-failed`` fetches again (bypassing the HTTP cache).
REFRESHABLE_STATUSES = {"http_error", "not_pdf"}
RAW_EXTENSIONS = (".pdf", ".html", ".txt")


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
    action: str      # have_file | fetch | not_retrievable
    reason: str = ""
    case_name: str = ""
    court_raw: str = ""
    date: str = ""   # ISO date or ""


def plan_tasks(frame: pd.DataFrame, dec_dir: Path) -> list[FetchTask]:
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
        else:
            why = {"external_other": "source is a web page/blog, not a decision PDF",
                   "missing": "no source link in Charlotin",
                   "charlotin_other": "Charlotin link is not a PDF",
                   "unparseable": "source cell is not a URL"}.get(kind, f"source_kind={kind}")
            tasks.append(FetchTask(action="not_retrievable", reason=f"{why} (D-015)", **base))
    return tasks


def source_label(kind: str) -> str:
    return {"charlotin_pdf": "charlotin", "external_pdf": "external"}.get(kind, kind)


# ---------------------------------------------------------------------- PDF fetch
def record_existing(task: FetchTask, path: Path, client: HttpClient | None) -> dict[str, Any]:
    """Manifest row for a raw file that is already on disk (no network)."""
    retrieved = ""
    if client is not None and task.url:
        hit = client.cached(task.url)
        if hit is not None and hit.fetched_at:
            retrieved = dt.datetime.fromtimestamp(hit.fetched_at, dt.timezone.utc).isoformat()
    if not retrieved:
        retrieved = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat()
    return {"decision_id": task.decision_id, "source": source_label(task.source_kind), "url": task.url,
            "status": "ok", "bytes": path.stat().st_size, "sha256": sha256_file(path), "retrieved_at": retrieved,
            "error": "", "file": path.name}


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


def host_of(url: str) -> str:
    return urlsplit(url).netloc
