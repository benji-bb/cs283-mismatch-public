"""Shared pytest setup. Blocks all real network access: any test that tries to open a
socket fails immediately with NetworkBlocked."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = ROOT / "tests" / "fixtures"


class NetworkBlocked(RuntimeError):
    """Raised when a test attempts a real network connection."""


def _blocked(*args, **kwargs):
    raise NetworkBlocked("A test attempted a real network request; mock it instead.")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    yield


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def base_cfg(tmp_path) -> dict:
    """Minimal config for http tests, with an isolated cache directory."""
    return {
        "http": {
            "user_agent": "test-agent/0.1 (contact: test@example.org)",
            "cache_dir": str(tmp_path / "cache"),
            "hosts": {
                "slow.example": {"min_interval_seconds": 5},
                "cl.example": {"min_interval_seconds": 12, "max_per_minute": 5,
                               "max_per_hour": 50, "max_per_day": 125},
            },
            "default_host": {"min_interval_seconds": 5},
            "max_retries": 3,
            "backoff_base_seconds": 2,
            "max_wait_seconds": 900,
            "respect_robots": True,
        }
    }


# ---------------------------------------------------------------- synthetic PDFs (data layer)
TEXT_PDF_PAGES = [
    "UNITED STATES DISTRICT COURT\nSOUTHERN DISTRICT OF NEW YORK\n\nAlpha v. Beta\n\n"
    "Counsel must verify every citation and confirm that each authority supports the propo-\n"
    "sition for which it is cited. Rule 11 requires a reasonable inquiry. The “quoted” "
    "language does not appear in the opinion. " * 3,
    "The court has reviewed the filings. Counsel did not read the cases cited. "
    "Sanctions are imposed under Rule 11 for the fabricated citations. " * 3,
]


def _make_text_pdf(path: Path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for txt in TEXT_PDF_PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), txt, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def _make_image_pdf(path: Path) -> Path:
    """A PDF whose single page is an image of text (no text layer)."""
    import pymupdf

    src = pymupdf.open()
    p = src.new_page(width=400, height=200)
    p.insert_text((20, 100), "SCANNED ORDER: counsel must verify citations.", fontsize=14)
    pix = p.get_pixmap(dpi=100)
    src.close()
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.insert_image(page.rect, stream=pix.tobytes("png"))
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def text_pdf(tmp_path) -> Path:
    return _make_text_pdf(tmp_path / "text_layer.pdf")


@pytest.fixture
def image_pdf(tmp_path) -> Path:
    return _make_image_pdf(tmp_path / "image_only.pdf")


@pytest.fixture(autouse=True)
def _full_form_by_default(monkeypatch):
    """Existing app tests drive the original full form; simple-form tests set
    MISMATCH_FORM=simple_v1 themselves (D-041)."""
    monkeypatch.setenv("MISMATCH_FORM", "full_v0")
    yield
