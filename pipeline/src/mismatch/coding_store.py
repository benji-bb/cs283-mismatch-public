"""Append-only store for human coding records, with blinding path guards.

This module is the only place the coding app touches the file system for coding
data. It enforces, in code, the rules in spec sections 4-5:

* **Append-only.** Every save is a new JSON line in
  ``coding/local/<coder_id>/<set>.jsonl``. Nothing is ever rewritten or deleted.
  The latest record per ``(decision_id, step)`` is current.
* **Step order.** A ``reveal`` record (Step 2) can only be written after a
  complete ``blind`` record (Step 1). Once any ``reveal`` record exists for a
  decision, Step 1 is *locked*: further ``blind`` records are refused and a change
  must be saved as an ``amend`` record with a reason and a ``supersedes`` link.
  The blind record is never lost.
* **Blinding.** :class:`BlindingGuard` refuses any read of another coder's
  directory, another coder's submissions, ``llm_runs/``, ``results/`` or
  ``data/processed/`` (which hold both coders' labels and LLM output), the
  Charlotin-derived ``data/samples/<set>_strata.csv`` files (D-029a), and any
  path outside an explicit allow-list. The app reads every file through it.
* **Export.** :meth:`CodingStore.export` writes
  ``coding/submissions/<coder_id>_<set>.jsonl`` plus a ``.sha256`` file (in
  ``sha256sum`` format) and a ``.export.json`` manifest. It refuses an incomplete
  set unless ``force=True``; a forced export is recorded in the manifest.

Records follow :class:`mismatch.schemas.CodingRecord` exactly; Step 1 and Step 2
completeness use :func:`mismatch.schemas.validate_step1` and
:func:`mismatch.schemas.validate_step2`.

Scripts that consume submissions (agreement, reconciliation) should use
:func:`load_submission` and :func:`latest_by_step`; the app never calls
:func:`load_submission`.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from mismatch.schemas import (
    CODING_STEPS,
    CORE_CATEGORIES,
    FORM_SIMPLE,
    SAMPLE_SETS,
    SCHEMA_VERSION,
    CodingRecord,
    is_known_set,
    max_b_level,
    validate_step1,
    validate_step2,
)

#: Keys allowed in a coding record (taken from the shared contract).
RECORD_KEYS: frozenset[str] = frozenset(CodingRecord.__annotations__.keys())

#: Coder IDs must be short lowercase alphanumerics so ``<coder>_`` prefixes are unambiguous.
CODER_ID_RE = re.compile(r"^[a-z0-9]+$")

#: Directories (relative to a root) that hold LLM output or both coders' labels.
FORBIDDEN_REL_DIRS: tuple[str, ...] = ("llm_runs", "results", "data/processed")


class BlindingViolation(PermissionError):
    """Raised when code tries to read a file that would break blinding."""


class StoreError(ValueError):
    """Raised when a save would break the coding rules (lock, step order, missing fields)."""


# ---------------------------------------------------------------------------
# Paths and guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppPaths:
    """All locations the coding app may use, resolved against ``data_root``."""

    data_root: Path
    samples_dir: Path
    frame_path: Path
    text_dir: Path
    passages_dir: Path
    pdf_dir: Path
    local_dir: Path
    submissions_dir: Path

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], data_root: Path | str | None = None) -> "AppPaths":
        """Build paths from the ``app:`` config section.

        ``data_root`` overrides ``app.data_root``; relative roots are resolved against
        the project root (the folder containing ``config/``).
        """
        from mismatch.config import PROJECT_ROOT

        app = dict(cfg.get("app") or {})
        root = Path(data_root if data_root is not None else app.get("data_root", "."))
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        root = root.resolve()

        def p(key: str, default: str) -> Path:
            v = Path(app.get(key, default))
            return (v if v.is_absolute() else root / v).resolve()

        return cls(
            data_root=root,
            samples_dir=p("samples_dir", "data/samples"),
            frame_path=p("frame_path", "data/interim/frame.parquet"),
            text_dir=p("text_dir", "data/interim/text"),
            passages_dir=p("passages_dir", "data/interim/passages"),
            pdf_dir=p("pdf_dir", "data/raw/decisions"),
            local_dir=p("local_dir", "coding/local"),
            submissions_dir=p("submissions_dir", "coding/submissions"),
        )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_coder_id(coder_id: str, coders: Sequence[str]) -> str:
    """Return ``coder_id`` if it is a configured coder, else raise ``StoreError``."""
    if not isinstance(coder_id, str) or not CODER_ID_RE.match(coder_id):
        raise StoreError(f"invalid coder id {coder_id!r}: use lowercase letters/digits only")
    if coder_id not in coders:
        raise StoreError(f"unknown coder id {coder_id!r}; configured coders are {list(coders)}")
    return coder_id


#: Human-readable list of valid set names, used in error messages and docs.
KNOWN_SETS_TEXT: str = ", ".join(SAMPLE_SETS) + ", or validation_topup<k> (k = 1, 2, ...)"


def validate_set(set_name: str) -> str:
    """Return ``set_name`` if it is a known sample set, else raise ``StoreError``.

    Known sets are the fixed :data:`mismatch.schemas.SAMPLE_SETS` plus validation
    top-up batches ``validation_topup<k>`` with k >= 1 (D-011c), as decided by
    :func:`mismatch.schemas.is_known_set`.
    """
    if not isinstance(set_name, str) or not is_known_set(set_name):
        raise StoreError(f"unknown set {set_name!r}; choose one of {KNOWN_SETS_TEXT}")
    return set_name


class BlindingGuard:
    """Allow-list path guard for everything the coding app reads.

    Allowed: sample CSVs, the frame, decision texts, passages, PDFs, this coder's
    own ``coding/local/<coder_id>/`` and this coder's own files in the submissions
    folder (names starting ``<coder_id>_``), plus the project config and docs.
    Everything else raises :class:`BlindingViolation`, with explicit messages for
    the paths that matter most (other coder, ``llm_runs/``).
    """

    def __init__(self, paths: AppPaths, coder_id: str, coders: Sequence[str],
                 project_root: Path | None = None) -> None:
        from mismatch.config import PROJECT_ROOT

        self.paths = paths
        self.coder_id = validate_coder_id(coder_id, coders)
        self.coders = tuple(coders)
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        # The coder's own folder is the *expected* path, never whatever a symlink at
        # that location points to: a link coding/local/aj -> coding/local/benji (or
        # anywhere else) would otherwise let one coder read the other's labels.
        local_root = paths.local_dir.resolve()
        self.own_local = local_root / coder_id
        link = paths.local_dir / coder_id
        if link.is_symlink() or (link.exists() and link.resolve() != self.own_local):
            target = link.resolve()
            other = [c for c in coders if c != coder_id and _is_within(target, local_root / c)]
            why = (f"it points to coder {other[0]!r}'s folder" if other
                   else f"it points to {target}")
            raise BlindingViolation(
                f"blinding guard: coding/local/{coder_id} must be a real folder, but {why}. "
                "Remove the link (or move the folder back) and start the app again."
            )
        roots = {paths.data_root, self.project_root}
        self.forbidden: list[Path] = [(r / d).resolve() for r in roots for d in FORBIDDEN_REL_DIRS]
        self.allowed_dirs: list[Path] = [
            paths.samples_dir, paths.text_dir, paths.passages_dir, paths.pdf_dir,
            self.own_local, self.project_root / "config", self.project_root / "docs",
        ]
        self.allowed_files: list[Path] = [paths.frame_path]

    def check(self, path: Path | str) -> Path:
        """Return the resolved path if reading it is allowed; raise otherwise."""
        rp = Path(path).resolve()  # follows symlinks, so a link cannot smuggle a path
        for f in self.forbidden:
            if _is_within(rp, f):
                raise BlindingViolation(
                    f"blinding guard: the coding app may not read {rp} (inside {f}). "
                    "LLM output and combined results stay hidden while coding."
                )
        if _is_within(rp, self.paths.samples_dir.resolve()) and rp.name.endswith("_strata.csv"):
            raise BlindingViolation(
                f"blinding guard: {rp.name} holds Charlotin-derived strata (D-029a) and is never "
                "read by the coding app."
            )
        if _is_within(rp, self.paths.local_dir.resolve()) and not _is_within(rp, self.own_local):
            raise BlindingViolation(
                f"blinding guard: {rp} belongs to another coder; coder {self.coder_id!r} "
                f"may only read coding/local/{self.coder_id}/."
            )
        if _is_within(rp, self.paths.submissions_dir.resolve()):
            if rp == self.paths.submissions_dir.resolve() or not rp.name.startswith(f"{self.coder_id}_"):
                raise BlindingViolation(
                    f"blinding guard: {rp} is not one of coder {self.coder_id!r}'s submissions."
                )
            return rp
        if any(rp == f.resolve() for f in self.allowed_files):
            return rp
        if any(_is_within(rp, d.resolve()) for d in self.allowed_dirs):
            return rp
        raise BlindingViolation(f"blinding guard: {rp} is not on the coding app's allow-list.")

    # Convenience readers -------------------------------------------------
    def read_text(self, path: Path | str) -> str:
        return self.check(path).read_text(encoding="utf-8", errors="replace")

    def read_bytes(self, path: Path | str) -> bytes:
        return self.check(path).read_bytes()

    def exists(self, path: Path | str) -> bool:
        return self.check(path).exists()


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Current time, ISO-8601 UTC with microseconds."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def sha256_file(path: Path | str) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_step1(step1: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean copy of a Step-1 payload (variable_a, variable_b, other).

    Drops evidence for unselected categories, derives ``max_level`` with
    :func:`max_b_level`, and blanks the duty fields when no check is stated. Never
    invents a label: fields the coder left empty stay empty.
    """
    a = dict(step1.get("variable_a") or {})
    b = dict(step1.get("variable_b") or {})
    o = dict(step1.get("other") or {})
    cats = [c for c in (a.get("categories") or [])]
    ev = {c: str(v) for c, v in (a.get("evidence") or {}).items() if c in cats and str(v).strip()}
    var_a = {
        "categories": cats,
        "evidence": ev,
        "other_description": str(a.get("other_description") or "") if "other" in cats else "",
    }
    checks = list(b.get("checks") or [])
    try:
        mx = max_b_level(checks)
    except ValueError:
        mx = None  # validate_step1 reports the unknown value
    if mx == "none_stated" or not checks:
        var_b = {"checks": checks, "max_level": mx if checks else None, "explicitness": None,
                 "imposed_or_mentioned": None, "duty_source": [], "evidence": ""}
    else:
        var_b = {
            "checks": checks,
            "max_level": mx,
            "explicitness": b.get("explicitness"),
            "imposed_or_mentioned": b.get("imposed_or_mentioned"),
            "duty_source": list(b.get("duty_source") or []),
            "evidence": str(b.get("evidence") or ""),
        }
    other = {
        "ai_disclosure_flag": o.get("ai_disclosure_flag"),
        "sanction_type": list(o.get("sanction_type") or []),
        "ai_tool_confirmed": str(o.get("ai_tool_confirmed") or ""),
        "coder_confidence": o.get("coder_confidence"),
        "notes": str(o.get("notes") or ""),
        "flag_for_discussion": bool(o.get("flag_for_discussion", False)),
        "multiple_filers_flag": bool(o.get("multiple_filers_flag", False)),
    }
    if o.get("form") == FORM_SIMPLE:
        # Simple form (D-041): keep the raw answers, scope flags and per-question duty sentences.
        other["form"] = FORM_SIMPLE
        other["answers"] = {k: v for k, v in dict(o.get("answers") or {}).items() if v in ("yes", "no")}
        other["excluded"] = bool(o.get("excluded", False))
        other["derivative"] = bool(o.get("derivative", False))
        parts = {k: str(v) for k, v in dict(b.get("evidence_parts") or {}).items() if str(v).strip()}
        var_b["evidence_parts"] = parts if var_b["checks"] and mx not in (None, "none_stated") else {}
    return {"variable_a": var_a, "variable_b": var_b, "other": other}


def step1_of(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract the Step-1 payload from a blind/amend record (None if absent)."""
    if not rec:
        return None
    return {k: rec.get(k) for k in ("variable_a", "variable_b", "other")}


def latest_by_step(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Map ``(decision_id, step)`` to the latest record (file order wins ties)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        out[(str(r["decision_id"]), str(r["step"]))] = dict(r)
    return out


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[int]]:
    """Read JSONL, skipping (and reporting) unparseable lines such as a crash-truncated tail."""
    records: list[dict[str, Any]] = []
    bad: list[int] = []
    if not path.exists():
        return records, bad
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                bad.append(i)
                continue
            if isinstance(obj, dict) and "decision_id" in obj and "step" in obj:
                records.append(obj)
            else:
                bad.append(i)
    return records, bad


def load_submission(path: Path | str, verify_sha256: bool = True) -> list[dict[str, Any]]:
    """Load an exported submission (for agreement/reconciliation scripts, not the app).

    Verifies the ``.sha256`` side file when ``verify_sha256`` is true and raises
    ``StoreError`` on a mismatch or any unparseable line.
    """
    p = Path(path)
    if verify_sha256:
        side = p.with_name(p.name + ".sha256")
        if not side.exists():
            raise StoreError(f"missing checksum file {side}")
        expected = side.read_text(encoding="utf-8").split()[0]
        actual = sha256_file(p)
        if expected != actual:
            raise StoreError(f"checksum mismatch for {p}: file {actual} != recorded {expected}")
    recs, bad = _read_jsonl(p)
    if bad:
        raise StoreError(f"{p}: unparseable lines {bad}")
    return recs


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@dataclass
class DecisionState:
    """Summary of one decision for one coder (derived from the latest records)."""

    decision_id: str
    blind: dict[str, Any] | None = None     # latest blind record
    reveal: dict[str, Any] | None = None    # latest reveal record (marker or judgments)
    amend: dict[str, Any] | None = None     # latest amend record
    n_records: int = 0
    seconds_total: float = 0.0

    @property
    def blind_complete(self) -> bool:
        return bool(self.blind and self.blind.get("complete"))

    @property
    def locked(self) -> bool:
        """Step 1 is locked once Charlotin's labels have been revealed."""
        return self.reveal is not None

    @property
    def reveal_complete(self) -> bool:
        return bool(self.reveal and self.reveal.get("complete"))

    @property
    def done(self) -> bool:
        return self.blind_complete and self.reveal_complete

    @property
    def skipped(self) -> bool:
        return bool(self.blind and self.blind.get("skipped")) and not self.done

    @property
    def flagged(self) -> bool:
        rec = self.current_step1_record
        return bool(rec and (rec.get("other") or {}).get("flag_for_discussion"))

    @property
    def current_step1_record(self) -> dict[str, Any] | None:
        """Latest amend if one exists, else the latest blind record."""
        return self.amend or self.blind

    @property
    def status(self) -> str:
        if self.done:
            return "done"
        if self.locked:
            return "step2_pending"
        if self.blind_complete:
            return "step1_saved"
        if self.skipped:
            return "skipped"
        if self.blind:
            return "draft"
        return "not_started"


@dataclass
class ExportResult:
    """Outcome of :meth:`CodingStore.export`."""

    ok: bool
    forced: bool
    incomplete: list[str]
    path: Path | None = None
    sha256: str | None = None
    manifest_path: Path | None = None
    n_records: int = 0
    message: str = ""
    archived: list[Path] = field(default_factory=list)


class CodingStore:
    """Append-only coding records for one coder and one sample set."""

    def __init__(self, paths: AppPaths, coder_id: str, set_name: str, coders: Sequence[str],
                 app_version: str = "0", codebook_version: str = "v0",
                 project_root: Path | None = None) -> None:
        self.paths = paths
        self.coder_id = validate_coder_id(coder_id, coders)
        self.set_name = validate_set(set_name)
        self.guard = BlindingGuard(paths, coder_id, coders, project_root=project_root)
        self.app_version = app_version
        self.codebook_version = codebook_version
        self.path = self.guard.check(paths.local_dir / coder_id / f"{set_name}.jsonl")
        self.corrupt_lines: list[int] = []

    # Reading -------------------------------------------------------------
    def records(self) -> list[dict[str, Any]]:
        """All parseable records in file order (other coders' and other sets' never read)."""
        recs, bad = _read_jsonl(self.guard.check(self.path))
        self.corrupt_lines = bad
        return [r for r in recs if r.get("coder_id") == self.coder_id and r.get("set") == self.set_name]

    def states(self, decision_ids: Iterable[str] | None = None) -> dict[str, DecisionState]:
        """Per-decision state for every decision with records (and any listed IDs)."""
        out: dict[str, DecisionState] = {}
        for did in decision_ids or []:
            out[str(did)] = DecisionState(str(did))
        for r in self.records():
            did = str(r["decision_id"])
            st = out.setdefault(did, DecisionState(did))
            st.n_records += 1
            st.seconds_total += float(r.get("seconds_spent") or 0.0)
            if r["step"] in CODING_STEPS:
                setattr(st, r["step"], r)
        return out

    def state(self, decision_id: str) -> DecisionState:
        return self.states([decision_id])[str(decision_id)]

    def is_locked(self, decision_id: str) -> bool:
        return self.state(decision_id).locked

    def current_step1(self, decision_id: str) -> dict[str, Any] | None:
        """Current Step-1 payload (latest amend, else latest blind)."""
        return step1_of(self.state(decision_id).current_step1_record)

    def last_touched(self) -> str | None:
        """Decision ID of the most recent record, if any."""
        recs = self.records()
        return str(recs[-1]["decision_id"]) if recs else None

    def resume_index(self, order: Sequence[str]) -> int:
        """Index in ``order`` to resume at.

        The last decision worked on, if it is not finished; otherwise the first
        decision that is neither done nor skipped; otherwise the first skipped one;
        otherwise 0.
        """
        if not order:
            return 0
        sts = self.states(order)
        last = self.last_touched()
        if last in order and not sts[last].done:
            return list(order).index(last)
        for i, did in enumerate(order):
            if not sts[did].done and not sts[did].skipped:
                return i
        for i, did in enumerate(order):
            if not sts[did].done:
                return i
        return 0

    # Writing -------------------------------------------------------------
    def _base(self, decision_id: str, step: str, seconds_spent: float) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "record_id": uuid.uuid4().hex,
            "coder_id": self.coder_id,
            "set": self.set_name,
            "decision_id": str(decision_id),
            "step": step,
            "saved_at": utc_now_iso(),
            "seconds_spent": round(max(0.0, float(seconds_spent)), 3),
            "app_version": self.app_version,
            "codebook_version": self.codebook_version,
        }

    def _append(self, rec: dict[str, Any]) -> dict[str, Any]:
        unknown = set(rec) - RECORD_KEYS
        if unknown:
            raise StoreError(f"record has keys outside the CodingRecord contract: {sorted(unknown)}")
        if rec["step"] not in CODING_STEPS:
            raise StoreError(f"unknown step {rec['step']!r}")
        path = self.guard.check(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        # If a crash left a partial last line without newline, start on a fresh line.
        prefix = ""
        if path.exists() and path.stat().st_size > 0:
            with open(path, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    prefix = "\n"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(prefix + line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    def save_blind(self, decision_id: str, step1: Mapping[str, Any], seconds_spent: float = 0.0,
                   *, require_complete: bool = False, skipped: bool = False) -> dict[str, Any]:
        """Append a Step-1 (blind) record. Refused once Step 1 is locked.

        Incomplete drafts are allowed (``complete`` = False) unless
        ``require_complete``; then ``StoreError`` lists the problems and nothing is saved.

        ``skipped`` marks an *incomplete* draft as skipped. A complete Step 1 is never
        marked skipped, even if the coder pressed Skip: downstream scripts
        (``agreement.latest_records``) ignore skipped records, so marking a complete
        record skipped would make them fall back to an older Step 1.
        """
        if self.is_locked(decision_id):
            raise StoreError(
                f"Step 1 for decision {decision_id} is locked because Charlotin's labels were "
                "revealed. Use 'Amend Step 1' and give a reason."
            )
        payload = normalize_step1(step1)
        problems = validate_step1(payload)
        if require_complete and problems:
            raise StoreError("Step 1 incomplete: " + "; ".join(problems))
        rec = self._base(decision_id, "blind", seconds_spent)
        rec.update(payload)
        rec["complete"] = not problems
        if skipped and problems:
            rec["skipped"] = True
        return self._append(rec)

    def mark_revealed(self, decision_id: str, seconds_spent: float = 0.0) -> dict[str, Any]:
        """Record that Charlotin's labels are about to be shown (locks Step 1).

        Requires a complete latest blind record. Writes an incomplete ``reveal``
        record with no judgments, so the lock survives a browser close even if
        Step 2 is never saved. Idempotent: returns the existing reveal record.
        """
        st = self.state(decision_id)
        if st.reveal is not None:
            return st.reveal
        if not st.blind_complete:
            raise StoreError(
                f"Save a complete Step 1 for decision {decision_id} before revealing Charlotin's labels."
            )
        rec = self._base(decision_id, "reveal", seconds_spent)
        rec["charlotin"] = {}
        rec["complete"] = False
        return self._append(rec)

    def save_reveal(self, decision_id: str, charlotin: Mapping[str, Mapping[str, Any]],
                    seconds_spent: float = 0.0, *, require_complete: bool = False) -> dict[str, Any]:
        """Append a Step-2 record with per-category accept/reject judgments."""
        st = self.state(decision_id)
        if not st.blind_complete:
            raise StoreError(f"Step 2 for decision {decision_id} needs a complete Step 1 first.")
        if st.reveal is None:
            raise StoreError(f"Charlotin's labels for decision {decision_id} have not been revealed yet.")
        ch: dict[str, dict[str, Any]] = {}
        for c in CORE_CATEGORIES:
            j = charlotin.get(c)
            if j is None:
                continue
            ch[c] = {
                "charlotin_value": bool(j.get("charlotin_value")),
                "judgment": j.get("judgment"),
                "rationale": str(j.get("rationale") or ""),
            }
        problems = validate_step2({"charlotin": ch})
        if require_complete and problems:
            raise StoreError("Step 2 incomplete: " + "; ".join(problems))
        rec = self._base(decision_id, "reveal", seconds_spent)
        rec["charlotin"] = ch
        rec["complete"] = not problems
        return self._append(rec)

    def save_amend(self, decision_id: str, step1: Mapping[str, Any], reason: str,
                   seconds_spent: float = 0.0) -> dict[str, Any]:
        """Append an ``amend`` record: a complete replacement Step 1 after reveal.

        Requires the lock (reveal) to exist, a non-empty reason, a complete Step 1
        and an actual change. ``supersedes`` points at the record being replaced.
        """
        st = self.state(decision_id)
        if not st.locked:
            raise StoreError(f"Step 1 for decision {decision_id} is not locked; edit it directly.")
        if not str(reason or "").strip():
            raise StoreError("An amendment needs a reason.")
        payload = normalize_step1(step1)
        problems = validate_step1(payload)
        if problems:
            raise StoreError("Amended Step 1 incomplete: " + "; ".join(problems))
        current = st.current_step1_record
        assert current is not None  # locked implies a complete blind record
        if normalize_step1(step1_of(current) or {}) == payload:
            raise StoreError("Nothing changed: the amendment equals the current Step 1.")
        rec = self._base(decision_id, "amend", seconds_spent)
        rec.update(payload)
        rec["complete"] = True
        rec["amend_reason"] = str(reason).strip()
        rec["supersedes"] = current["record_id"]
        return self._append(rec)

    # Export --------------------------------------------------------------
    def incomplete(self, decision_ids: Sequence[str]) -> list[str]:
        """Decision IDs whose latest blind or reveal record is missing or incomplete."""
        sts = self.states(decision_ids)
        return [str(d) for d in decision_ids if not sts[str(d)].done]

    def export(self, decision_ids: Sequence[str], *, force: bool = False) -> ExportResult:
        """Write the hashed submission for this coder and set.

        The submission contains the full record history (every line, in order) for
        the decisions in ``decision_ids``. Refuses when any decision is incomplete
        unless ``force``; the manifest records ``forced`` and the incomplete IDs.
        A previous submission is moved to ``submissions/archive/`` first.
        """
        ids = [str(d) for d in decision_ids]
        missing = self.incomplete(ids)
        if missing and not force:
            return ExportResult(
                ok=False, forced=False, incomplete=missing,
                message=(f"Export refused: {len(missing)} of {len(ids)} decisions are not finished "
                         f"(Step 1 and Step 2 both saved): {', '.join(missing)}"),
            )
        wanted = set(ids)
        recs = [r for r in self.records() if str(r["decision_id"]) in wanted]
        sub_dir = self.paths.submissions_dir
        sub_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.coder_id}_{self.set_name}"
        out = self.guard.check(sub_dir / f"{stem}.jsonl")
        side = self.guard.check(sub_dir / f"{stem}.jsonl.sha256")
        manifest = self.guard.check(sub_dir / f"{stem}.export.json")

        archived: list[Path] = []
        if out.exists():
            stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            arch_dir = sub_dir / "archive"
            arch_dir.mkdir(parents=True, exist_ok=True)
            for f in (out, side, manifest):
                if f.exists():
                    dest = self.guard.check(arch_dir / f"{stem}.{stamp}{f.name[len(stem):]}")
                    shutil.copy2(f, dest)
                    archived.append(dest)

        data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs)
        _atomic_write(out, data)
        digest = sha256_file(out)
        _atomic_write(side, f"{digest}  {out.name}\n")
        meta = {
            "schema_version": SCHEMA_VERSION,
            "coder_id": self.coder_id,
            "set": self.set_name,
            "exported_at": utc_now_iso(),
            "forced": bool(missing),
            "force_flag_used": bool(force),
            "incomplete_decision_ids": missing,
            "n_decisions": len(ids),
            "n_complete": len(ids) - len(missing),
            "n_records": len(recs),
            "sha256": digest,
            "app_version": self.app_version,
            "codebook_version": self.codebook_version,
            "corrupt_lines_skipped": self.corrupt_lines,
        }
        _atomic_write(manifest, json.dumps(meta, indent=2) + "\n")
        msg = f"Exported {len(recs)} records for {len(ids)} decisions to {out.name}"
        if missing:
            msg += f" (FORCED: {len(missing)} incomplete)"
        return ExportResult(ok=True, forced=bool(missing), incomplete=missing, path=out,
                            sha256=digest, manifest_path=manifest, n_records=len(recs),
                            message=msg, archived=archived)


def _atomic_write(path: Path, data: str) -> None:
    """Write text to ``path`` via a temp file and rename (no half-written files)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
