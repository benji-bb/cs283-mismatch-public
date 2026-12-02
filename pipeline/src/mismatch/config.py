"""Load project settings from ``config/config.yaml`` and write run records.

Secrets never live in the config; use :func:`require_env` to read them from the
environment, which exits with a clear message naming the missing variable.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Return the parsed YAML config as a dict (default: ``config/config.yaml``)."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg["_path"] = str(p)
    return cfg


def resolve(rel: str | Path) -> Path:
    """Resolve a project-relative path against the project root."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def config_hash(path: Path | str | None = None) -> str:
    """SHA-256 of the config file bytes."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    return sha256_file(p)


def sha256_file(path: Path | str) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def require_env(name: str) -> str:
    """Return env var ``name`` or exit with a clear message. Never prints the value."""
    val = os.environ.get(name)
    if not val:
        sys.exit(
            f"ERROR: environment variable {name} is not set. Add it to your .env file "
            f"(see .env.example) and re-run. The value is never printed or stored in files."
        )
    return val


def git_commit() -> str | None:
    """Current git commit hash, or None if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def rel(path: Path | str) -> str:
    """Repo-relative POSIX path for paths inside the project, else the path unchanged.

    Used in manifests and run records so they do not depend on where the repo is cloned.
    """
    rp = resolve(path)
    try:
        return rp.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_read_only(paths: Iterable[Path | str], label: str = "raw data") -> list[Path]:
    """Re-apply read-only mode (0o444) to raw files that lost it (git does not keep it).

    Returns the files that were fixed and prints one warning line if there were any.
    Missing files are ignored. Never changes file contents.
    """
    import stat

    fixed: list[Path] = []
    for p in paths:
        rp = resolve(p)
        if rp.is_file() and rp.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            rp.chmod(0o444)
            fixed.append(rp)
    if fixed:
        print(f"WARNING: {len(fixed)} {label} file(s) were writable (e.g. after a git clone) and were made "
              f"read-only again: {[rel(f) for f in fixed[:5]]}{' ...' if len(fixed) > 5 else ''}")
    return fixed


def _hash_list(paths: Iterable[Path | str]) -> dict[str, str | None]:
    res: dict[str, str | None] = {}
    for p in paths:
        rp = resolve(p)
        res[rel(p)] = sha256_file(rp) if rp.is_file() else None
    return res


def write_run_record(
    script: str,
    inputs: Iterable[Path | str] = (),
    outputs: Iterable[Path | str] = (),
    counts: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    log_path: Path | str = "results/run_log.jsonl",
) -> dict[str, Any]:
    """Append a run record (timestamp, git commit, config hash, I/O hashes, counts) to the run log."""
    rec = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "script": script,
        "git_commit": git_commit(),
        "config_sha256": config_hash() if DEFAULT_CONFIG_PATH.exists() else None,
        "inputs": _hash_list(inputs),
        "outputs": _hash_list(outputs),
        "counts": counts or {},
    }
    if extra:
        rec.update(extra)
    lp = resolve(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return rec


def load_ids(path: Path | str, option: str = "--ids-from") -> list[str]:
    """Decision ids from a CSV with a ``decision_id`` column (scripts 03-05 ``--ids-from``).

    Exits with a clear message if the file is missing, unreadable, has no
    ``decision_id`` column, or lists no ids. Order is kept; blanks and duplicates dropped.
    """
    import pandas as pd

    p = resolve(path)
    if not p.exists():
        sys.exit(f"ERROR: {option} file not found: {p}")
    try:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception as exc:  # empty file, bad encoding, not a CSV
        sys.exit(f"ERROR: cannot read {option} file {p} as CSV ({type(exc).__name__}: {exc}).")
    if "decision_id" not in df.columns:
        sys.exit(f"ERROR: {p} has no 'decision_id' column (columns: {list(df.columns)}).")
    ids = [v.strip() for v in df["decision_id"] if v.strip()]
    if not ids:
        sys.exit(f"ERROR: {p} lists no decision ids.")
    return list(dict.fromkeys(ids))
