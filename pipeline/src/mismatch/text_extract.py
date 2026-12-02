"""Decision text extraction, quality metrics and matching normalisation (spec section 3.4).

* PDFs: PyMuPDF text layer per page. A page with fewer than ``extract.min_page_chars``
  text-layer characters that contains an image is an OCR candidate; it is rendered with
  PyMuPDF and read with Tesseract (``pytesseract``). If the Tesseract binary is missing,
  nothing crashes: the decision is flagged (``failed`` when there is no usable text layer,
  ``low`` when only some pages could not be read) with the reason recorded.
* CourtListener ``.txt`` / ``.html`` files are read directly (HTML tags stripped).
* :func:`normalise` is the single normalisation used for matching; the evidence checker
  imports it, so coder/LLM quotes and decision text are normalised identically.

Outputs per decision: ``text/<id>.txt`` (raw; passage offsets index into this),
``text/<id>.norm.txt`` (normalised), ``text/<id>.pages.json`` (page start offsets), and
one row of ``text_quality.csv`` (``schemas.TEXT_QUALITY_COLUMNS`` + extra columns).
"""
from __future__ import annotations

import html
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from .charlotin import NON_ENGLISH_REASON
from .schemas import TEXT_QUALITY_COLUMNS

#: Extra columns appended after the contract columns (allowed: consumers select by name).
EXTRA_QUALITY_COLUMNS: tuple[str, ...] = ("quality_reason", "ocr_pages", "source_sha256", "text_sha256",
                                          "nondict_method", "extract_settings_sha256",
                                          "quality_rules",      # ';'-joined rule codes that fired (see RULE_*)
                                          "en_stopword_share", "es_stopword_share")
#: Bump when extraction logic changes so script 04 re-extracts everything.
EXTRACTOR_VERSION = "2"
QUALITY_COLUMNS: list[str] = list(TEXT_QUALITY_COLUMNS) + list(EXTRA_QUALITY_COLUMNS)
PAGE_SEPARATOR = "\n\n"

# Rule codes recorded in ``quality_rules`` (machine-readable twin of quality_reason).
RULE_ERROR = "error"
RULE_NO_TEXT = "no_text"
RULE_UNREAD_PAGES = "unread_pages"
RULE_CHARS_PER_PAGE = "chars_per_page"
RULE_NONDICT = "nondict_share"
RULE_NON_ENGLISH = "likely_non_english"

#: text_reason labels (attrition groups) for the two rules reported on their own lines.
REASON_NON_ENGLISH = NON_ENGLISH_REASON          # attrition step 4b groups on this exact label
REASON_CPP_ONLY = "extraction quality_flag=low (chars/page rule only; D-029d)"


def settings_hash(cfg_extract: Mapping[str, Any], ocr_available: bool, wordlist_sha256: str | None = None,
                  tesseract_version: str | None = None) -> str:
    """Hash of everything that changes extraction output or quality flags (skip key for script 04).

    Includes the word-list file's SHA-256 (not just its path) and the Tesseract version,
    so the flags are reproducible and a changed dictionary or OCR engine forces re-extraction.
    """
    import hashlib

    keys = ("min_page_chars", "scan_page_chars", "ocr_dpi", "ocr_lang", "low_chars_per_page",
            "max_nondict_share", "wordlist_path", "non_english")
    payload = {"v": EXTRACTOR_VERSION, "ocr": ocr_available, "wordlist_sha256": wordlist_sha256,
               "tesseract_version": tesseract_version if ocr_available else None,
               **{k: cfg_extract.get(k) for k in keys}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------- language check (D-029c)
#: Common function words, disjoint between the two lists (shared forms such as "a", "no",
#: "me" are left out so they count for neither language).
EN_STOPWORDS = frozenset("""
the of and to in is that for it as was with be by on not this are or at from which have an has
been were would will shall their there they his her its our we you he she but if any all such
other than these those who whom what when where upon into under because also may must should
could did does do had being after before about between court""".split())
ES_STOPWORDS = frozenset("""
de la que el en y los del se las por un para con una su al lo como más pero sus le ha este sí
porque esta entre cuando muy sin sobre también hasta hay donde quien desde todo nos durante
todos uno les ni contra otros ese eso ante ellos esto antes algunos qué unos otro otras otra él
tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros fue
son ser han sido tribunal parte caso según dicha dicho cuyo así""".split())
assert not (EN_STOPWORDS & ES_STOPWORDS)


def stopword_shares(text: str) -> tuple[float, float, int]:
    """(English stopword share, Spanish stopword share, number of word tokens)."""
    toks = re.findall(r"[^\W\d_]+", (text or "").lower())
    if not toks:
        return 0.0, 0.0, 0
    en = sum(1 for t in toks if t in EN_STOPWORDS)
    es = sum(1 for t in toks if t in ES_STOPWORDS)
    return round(en / len(toks), 4), round(es / len(toks), 4), len(toks)


def likely_non_english(text: str, cfg_extract: Mapping[str, Any]) -> tuple[bool, float, float]:
    """Explicit non-English check (D-029c): Spanish stopwords outweigh English ones.

    Flags when the text has at least ``non_english.min_tokens`` word tokens and its
    Spanish stopword share exceeds ``non_english.ratio`` times its English stopword share.
    Spanish is the only non-English language seen in the US frame so far (decision 572,
    Puerto Rico); other languages would show up as low English share plus a high
    non-dictionary share instead.
    """
    ne = dict(cfg_extract.get("non_english") or {})
    en, es, n = stopword_shares(text)
    if not ne.get("enabled", True) or n < int(ne.get("min_tokens", 200)):
        return False, en, es
    return es > float(ne.get("ratio", 1.0)) * en, en, es


# ---------------------------------------------------------------------- normalisation
_SINGLE_QUOTES = dict.fromkeys(map(ord, "‘’‚‛′‵´`"), "'")
_DOUBLE_QUOTES = dict.fromkeys(map(ord, "“”„‟″‶«»"), '"')
_TRANSLATE = {**_SINGLE_QUOTES, **_DOUBLE_QUOTES, 0x00AD: None}  # soft hyphen removed
_HYPHENS = "-‐‑"
_DEHYPHEN = re.compile(rf"(?<=[A-Za-z])[{_HYPHENS}][ \t]*\r?\n\s*(?=[a-z])")


def normalise(text: str) -> str:
    """Normalise text for matching (spec 3.4). Idempotent.

    1. Unicode NFKC (ligatures such as "fi" become plain letters, full-width forms fold);
    2. curly / typographic quotes to straight ``'`` and ``"``; soft hyphens removed;
    3. de-hyphenation across line breaks: ``"verifi-\\ncation"`` -> ``"verification"``
       (only when a letter precedes the hyphen and a lower-case letter starts the next line);
    4. every run of whitespace (including newlines and form feeds) collapsed to one space,
       leading/trailing whitespace stripped.
    """
    s = unicodedata.normalize("NFKC", text or "")
    s = s.translate(_TRANSLATE)
    s = _DEHYPHEN.sub("", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


# ---------------------------------------------------------------------- dictionary metric
_SUFFIXES = ("'s", "s", "es", "ed", "d", "ing", "ly", "er", "ers", "ion", "ions", "al", "ment", "ments")


def load_wordlist(path: str | Path | None) -> set[str] | None:
    """Lower-cased word set from a word-list file, or None if unavailable."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return {w.strip().lower() for w in p.read_text(encoding="utf-8", errors="ignore").splitlines() if w.strip()}


def _in_dict(tok: str, words: set[str]) -> bool:
    if tok in words:
        return True
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            stem = tok[: -len(suf)]
            if stem in words or stem + "e" in words or (len(stem) > 3 and stem[-1] == stem[-2] and stem[:-1] in words):
                return True
            if suf in ("es", "ies") and stem.endswith("i") and stem[:-1] + "y" in words:
                return True
    return False


def _word_like(tok: str) -> bool:
    """Heuristic used when no word list exists: has a vowel, no 3+ repeated letters, sane length."""
    return bool(re.search(r"[aeiouy]", tok)) and not re.search(r"(.)\1\1", tok) and 3 <= len(tok) <= 18


def nondict_token_share(text: str, words: set[str] | None) -> tuple[float, str]:
    """Share of alphabetic tokens (length >= 3) not in the word list; returns (share, method)."""
    toks = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", text or "")]
    if not toks:
        return 1.0, "wordlist" if words is not None else "heuristic"
    if words is None:
        bad = sum(1 for t in toks if not _word_like(t))
        return round(bad / len(toks), 4), "heuristic"
    bad = sum(1 for t in toks if not _in_dict(t, words))
    return round(bad / len(toks), 4), "wordlist"


# ---------------------------------------------------------------------- OCR
class OcrUnavailable(RuntimeError):
    """Tesseract (or pytesseract) is not installed / not runnable."""


def tesseract_version(cmd: str | None = None) -> str | None:
    """Tesseract version string (e.g. "5.3.4"), or None if it is not available. Never raises."""
    ok, _ = tesseract_status(cmd)
    if not ok:
        return None
    try:
        import pytesseract

        return str(pytesseract.get_tesseract_version())
    except Exception:
        return None


def tesseract_status(cmd: str | None = None) -> tuple[bool, str]:
    """Return (available, detail). Never raises."""
    try:
        import pytesseract
    except Exception as exc:  # pragma: no cover - package is pinned
        return False, f"pytesseract not importable: {exc}"
    exe = cmd or "tesseract"
    path = shutil.which(exe)
    if not path:
        return False, "tesseract not installed"
    pytesseract.pytesseract.tesseract_cmd = path
    try:
        ver = pytesseract.get_tesseract_version()
    except Exception as exc:
        return False, f"tesseract not runnable: {exc}"
    return True, f"tesseract {ver} at {path}"


def make_ocr(cfg_extract: Mapping[str, Any]) -> tuple[Callable[[Any], str] | None, str]:
    """Return (ocr_page_function or None, detail). The function takes a PyMuPDF page."""
    ok, detail = tesseract_status(cfg_extract.get("tesseract_cmd"))
    if not ok:
        return None, detail
    dpi = int(cfg_extract.get("ocr_dpi", 300))
    lang = str(cfg_extract.get("ocr_lang", "eng"))

    def ocr_page(page: Any) -> str:
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=dpi)
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        return pytesseract.image_to_string(img, lang=lang)

    return ocr_page, detail


# ---------------------------------------------------------------------- extraction
@dataclass
class Extraction:
    """Result of extracting one raw file."""

    pages: list[str]
    ocr_pages: list[int] = field(default_factory=list)     # 1-based pages read by OCR
    unread_pages: list[int] = field(default_factory=list)  # OCR candidates that could not be OCRed
    error: str = ""
    ocr_detail: str = ""

    @property
    def text(self) -> str:
        return PAGE_SEPARATOR.join(self.pages)

    def page_offsets(self) -> list[int]:
        offs, pos = [], 0
        for p in self.pages:
            offs.append(pos)
            pos += len(p) + len(PAGE_SEPARATOR)
        return offs


def _image_coverage(page: Any) -> float:
    """Largest share of the page area covered by one placed image (0 if none)."""
    area = abs(page.rect.width * page.rect.height) or 1.0
    best = 0.0
    try:
        infos = page.get_image_info()
    except Exception:
        return 0.0
    for info in infos:
        x0, y0, x1, y1 = info.get("bbox", (0, 0, 0, 0))
        best = max(best, abs((x1 - x0) * (y1 - y0)) / area)
    return min(best, 1.0)


def needs_ocr(text: str, page: Any, min_page_chars: int, scan_page_chars: int) -> bool:
    """OCR candidate: (a) almost no text layer and some image, or (b) a full-page scan
    (one image covering >= 50% of the page) whose text layer is short, e.g. only an
    e-filing stamp overlaid on a scanned order."""
    n = len(text.strip())
    if n < min_page_chars and page.get_images(full=False):
        return True
    return n < scan_page_chars and _image_coverage(page) >= 0.5


def extract_pdf(path: Path, min_page_chars: int, ocr: Callable[[Any], str] | None,
                ocr_detail: str = "", scan_page_chars: int = 300) -> Extraction:
    """Text layer per page; OCR candidate pages are OCRed when ``ocr`` is given."""
    import pymupdf

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        return Extraction(pages=[], error=f"cannot open PDF: {type(exc).__name__}: {exc}")
    pages: list[str] = []
    ocr_pages: list[int] = []
    unread: list[int] = []
    with doc:
        for i, page in enumerate(doc, start=1):
            txt = page.get_text("text") or ""
            if needs_ocr(txt, page, min_page_chars, scan_page_chars):
                if ocr is None:
                    unread.append(i)
                else:
                    try:
                        o = ocr(page) or ""
                    except Exception as exc:  # OCR failure on one page: keep going, record it
                        unread.append(i)
                        ocr_detail = f"{ocr_detail}; OCR error p.{i}: {type(exc).__name__}"
                        o = ""
                    if o.strip():
                        txt = o
                        ocr_pages.append(i)
            pages.append(txt.rstrip())
    return Extraction(pages=pages, ocr_pages=ocr_pages, unread_pages=unread, ocr_detail=ocr_detail)


class _TextOnly(HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw_html: str) -> str:
    p = _TextOnly()
    p.feed(raw_html)
    text = html.unescape("".join(p.parts))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_file(path: Path, cfg_extract: Mapping[str, Any], ocr: Callable[[Any], str] | None,
                 ocr_detail: str = "") -> Extraction:
    """Dispatch on file type (.pdf / .html / .txt). Line endings are unified to ``\n``."""
    suf = path.suffix.lower()
    if suf == ".pdf":
        ex = extract_pdf(path, int(cfg_extract.get("min_page_chars", 50)), ocr, ocr_detail,
                         int(cfg_extract.get("scan_page_chars", 300)))
    else:
        data = path.read_bytes().decode("utf-8", errors="replace")
        if suf == ".html":
            data = html_to_text(data)
        ex = Extraction(pages=[data])
    ex.pages = [p.replace("\r\n", "\n").replace("\r", "\n") for p in ex.pages]
    return ex


def assess_quality(ex: Extraction, cfg_extract: Mapping[str, Any], words: set[str] | None
                   ) -> dict[str, Any]:
    """Quality metrics and flag (ok | low | failed) with a human-readable reason."""
    n_pages = len(ex.pages)
    chars = sum(len(p.strip()) for p in ex.pages)
    cpp = round(chars / n_pages, 1) if n_pages else 0.0
    min_page = int(cfg_extract.get("min_page_chars", 50))
    empty = sum(1 for p in ex.pages if len(p.strip()) < min_page)
    share, method = nondict_token_share(ex.text, words)
    low_cpp = float(cfg_extract.get("low_chars_per_page", 400))
    max_nd = float(cfg_extract.get("max_nondict_share", 0.45))
    reasons: list[str] = []
    rules: list[str] = []
    flag = "ok"
    non_en, en_share, es_share = likely_non_english(ex.text, cfg_extract)
    if ex.error:
        flag, reasons, rules = "failed", [ex.error], [RULE_ERROR]
    elif chars == 0:
        flag = "failed"
        reasons.append("no text extracted")
        rules.append(RULE_NO_TEXT)
        if ex.unread_pages:
            reasons.append(f"{ex.ocr_detail or 'OCR unavailable'}: {len(ex.unread_pages)} image-only page(s) not OCRed")
            rules.append(RULE_UNREAD_PAGES)
    else:
        if ex.unread_pages:
            msg = f"{ex.ocr_detail or 'OCR unavailable'}: {len(ex.unread_pages)} of {n_pages} image-only page(s) not OCRed"
            rules.append(RULE_UNREAD_PAGES)
            if cpp < low_cpp:
                flag = "failed"
                reasons.append(msg + "; no usable text layer")
            else:
                flag = "low"
                reasons.append(msg)
        if cpp < low_cpp and flag != "failed":
            flag = "low"
            reasons.append(f"chars_per_page {cpp} < {low_cpp}")
            rules.append(RULE_CHARS_PER_PAGE)
        if share > max_nd and flag != "failed":
            flag = "low"
            reasons.append(f"nondict_token_share {share} > {max_nd}")
            rules.append(RULE_NONDICT)
        if non_en and flag != "failed":
            flag = "low"
            reasons.append(f"{RULE_NON_ENGLISH}: Spanish stopword share {es_share} > English {en_share}")
            rules.append(RULE_NON_ENGLISH)
    return {"pages": n_pages, "chars": chars, "chars_per_page": cpp, "empty_pages": empty,
            "nondict_token_share": share, "nondict_method": method,
            "ocr_used": bool(ex.ocr_pages), "ocr_pages": ";".join(map(str, ex.ocr_pages)),
            "quality_flag": flag, "quality_reason": "; ".join(reasons), "quality_rules": ";".join(rules),
            "en_stopword_share": en_share, "es_stopword_share": es_share}


def chars_per_page_only_count(quality: pd.DataFrame) -> int:
    """Texts flagged ``low`` by the chars/page rule alone (D-029d), from ``quality_rules``."""
    if quality.empty or "quality_rules" not in quality.columns:
        return 0
    q = quality[quality["quality_flag"] == "low"]
    return int((q["quality_rules"].fillna("").astype(str) == RULE_CHARS_PER_PAGE).sum())


def _not_readable_reason(qrow: Mapping[str, Any]) -> str:
    """Attrition label for an extracted text whose flag is not readable."""
    fl = str(qrow.get("quality_flag", ""))
    rules = [r for r in str(qrow.get("quality_rules", "") or "").split(";") if r]
    if fl == "low" and RULE_NON_ENGLISH in rules:   # low-quality text whose rules include likely_non_english
        return REASON_NON_ENGLISH
    if fl == "low" and rules == [RULE_CHARS_PER_PAGE]:
        return REASON_CPP_ONLY
    return f"extraction quality_flag={fl}"


# ---------------------------------------------------------------------- availability (attrition step 4)
def text_availability(frame: pd.DataFrame, manifest_current: pd.DataFrame, quality: pd.DataFrame,
                      readable_flags: Iterable[str]) -> pd.DataFrame:
    """One row per frame decision: text_status (readable | not_readable | pending) + reason.

    Reasons are short, groupable labels used in results/attrition.csv.
    """
    flags = set(readable_flags)
    man = manifest_current.set_index("decision_id") if not manifest_current.empty else pd.DataFrame()
    q = quality.set_index("decision_id") if not quality.empty else pd.DataFrame()
    recs = []
    for _, r in frame.iterrows():
        did, kind = str(r["decision_id"]), str(r.get("source_kind") or "missing")
        status, reason = "pending", "pending: not yet fetched"
        m = man.loc[did] if did in man.index else None
        if m is not None:
            ms = str(m["status"])
            if ms == "ok":
                if did in q.index:
                    qrow = q.loc[did]
                    fl = str(qrow["quality_flag"])
                    if fl in flags:
                        status, reason = "readable", "readable"
                    else:
                        status, reason = "not_readable", _not_readable_reason(qrow)
                else:
                    status, reason = "pending", "pending: fetched, not yet extracted"
            elif ms == "not_retrievable":
                status = "not_readable"
                if m.get("source") == "courtlistener":
                    reason = f"not retrievable via CourtListener: {str(m.get('error', ''))[:60]}"
                else:
                    reason = {"external_other": "no decision text: source is a web page/blog (no CourtListener token)",
                              "missing": "no decision text: no source link (no CourtListener token)"}.get(
                        kind, f"not retrievable ({kind})")
            elif ms == "needs_review":
                status, reason = "pending", "pending: CourtListener match needs manual review"
            else:
                status, reason = "not_readable", f"fetch failed: {ms}"
        recs.append({"decision_id": did, "source_kind": kind, "text_status": status, "text_reason": reason})
    return pd.DataFrame(recs, columns=["decision_id", "source_kind", "text_status", "text_reason"])


#: Explicit column types for text_quality.csv (pandas 3 would otherwise infer a strict
#: ``str`` dtype for all-empty or old-format columns and refuse floats later).
_INT_COLS = ("pages", "chars", "empty_pages")
_FLOAT_COLS = ("chars_per_page", "nondict_token_share", "en_stopword_share", "es_stopword_share")
_BOOL_COLS = ("ocr_used",)


def _to_bool(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return pd.NA


def quality_table(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build text_quality rows once, with explicit dtypes, in QUALITY_COLUMNS order, sorted by id.

    Missing columns (e.g. from an extractor-v1 file) are filled with empty values. Numeric
    columns are numeric (blank -> missing), ``ocr_used`` is boolean, the rest are text.
    """
    rows = [{c: r.get(c, "") for c in QUALITY_COLUMNS} for r in records]
    df = pd.DataFrame(rows, columns=QUALITY_COLUMNS, dtype=object)
    for c in _INT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA), errors="coerce").astype("Int64")
    for c in _FLOAT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA), errors="coerce").astype("float64")
    for c in _BOOL_COLS:
        df[c] = df[c].map(_to_bool).astype("boolean")
    for c in QUALITY_COLUMNS:
        if c not in _INT_COLS + _FLOAT_COLS + _BOOL_COLS:
            df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
                              ).astype(object)
    key = df["decision_id"].map(lambda v: (0, int(v), "") if str(v).isdigit() else (1, 0, str(v)))
    return df.assign(_k=key).sort_values("_k").drop(columns="_k").reset_index(drop=True)


def read_quality(path: Path) -> pd.DataFrame:
    """Read text_quality.csv (any extractor version) with explicit dtypes; see :func:`quality_table`."""
    if not path.exists():
        return quality_table([])
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return quality_table(df.to_dict("records"))


def write_quality(path: Path, records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Write text_quality.csv atomically (temp file + replace); returns the table written."""
    import os
    import tempfile

    out = quality_table(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        out.to_csv(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out


def write_text_outputs(text_dir: Path, decision_id: str, ex: Extraction) -> tuple[Path, Path, Path]:
    """Write raw text, normalised text and page offsets (derived files; regenerable)."""
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_p = text_dir / f"{decision_id}.txt"
    norm_p = text_dir / f"{decision_id}.norm.txt"
    pages_p = text_dir / f"{decision_id}.pages.json"
    raw_p.write_text(ex.text, encoding="utf-8")
    norm_p.write_text(normalise(ex.text), encoding="utf-8")
    pages_p.write_text(json.dumps({"decision_id": decision_id, "page_separator": PAGE_SEPARATOR,
                                   "page_start_offsets": ex.page_offsets(),
                                   "ocr_pages": ex.ocr_pages, "unread_pages": ex.unread_pages}))
    return raw_p, norm_p, pages_p


def refresh_text_status(cfg: Mapping[str, Any], frame: pd.DataFrame) -> pd.DataFrame | None:
    """Recompute ``text_status.csv`` from the fetch manifest and text_quality.csv.

    Returns None (and writes nothing) if neither the manifest nor the quality file exists yet.
    """
    from . import fetch
    from .config import resolve

    fcfg, ecfg = cfg.get("fetch") or {}, cfg.get("extract") or {}
    man_p = resolve(fcfg.get("manifest", "data/raw/decisions/manifest.csv"))
    q_p = resolve(ecfg.get("quality_path", "data/interim/text_quality.csv"))
    if not man_p.exists() and not q_p.exists():
        return None
    man = fetch.current_manifest(fetch.read_manifest(man_p))
    flags = (cfg.get("sampling") or {}).get("readable_flags", ["ok"])
    avail = text_availability(frame, man, read_quality(q_p), flags)
    out = resolve(ecfg.get("text_status_path", "data/interim/text_status.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    avail.to_csv(out, index=False)
    return avail
