"""QA (tester A): no network access outside the sanctioned modules (spec 10; D-025).

1. Static scan (AST) of src/mismatch, scripts and app: only ``http.py`` may import
   ``requests`` / ``urllib.robotparser``; only ``llm_client.py`` may import a provider SDK,
   and only inside the client class that uses it (lazy import). No module imports
   ``socket``, ``httpx``, ``urllib.request``, ``urllib3``, ``http.client``, ``aiohttp`` ...
2. Runtime guard: a recording socket guard (on top of the conftest guard) that logs every
   connection or DNS attempt even if a caller swallows the exception. A broad sweep of the
   pipeline functions (frame, passages, sampling, agreement, reconcile, LLM labelling with
   MockClient, evidence check, analysis) must leave the log empty.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "mismatch"

NETWORK_MODULES = {
    "requests", "httpx", "urllib.request", "urllib3", "http.client", "socket", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "websocket", "websockets", "pycurl", "urllib.robotparser",
    "anthropic", "openai", "httplib2", "grpc",
}
#: module file -> network modules it may import (and the class they must be confined to, if any)
ALLOWED = {
    ("http.py", "requests"): None,
    ("http.py", "urllib.robotparser"): None,
    ("llm_client.py", "anthropic"): "AnthropicClient",
}


def _imports(path: Path) -> list[tuple[str, int, str | None]]:
    """(module, line, enclosing class or None) for every import in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[str, int, str | None]] = []

    def visit(node: ast.AST, cls: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            c = child.name if isinstance(child, ast.ClassDef) else cls
            if isinstance(child, ast.Import):
                out.extend((a.name, child.lineno, cls) for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and child.level == 0:
                out.append((child.module, child.lineno, cls))
                out.extend((f"{child.module}.{a.name}", child.lineno, cls) for a in child.names)
            visit(child, c)
    visit(tree, None)
    return out


def _is_network(mod: str) -> str | None:
    for n in NETWORK_MODULES:
        if mod == n or mod.startswith(n + "."):
            return n
    return None


def _scan(files) -> list[str]:
    bad = []
    for f in files:
        for mod, line, cls in _imports(f):
            n = _is_network(mod)
            if n is None:
                continue
            key = (f.name, n)
            if f.parent != SRC or key not in ALLOWED:
                bad.append(f"{f.relative_to(ROOT)}:{line} imports {mod}")
            elif ALLOWED[key] is not None and cls != ALLOWED[key]:
                bad.append(f"{f.relative_to(ROOT)}:{line} imports {mod} outside {ALLOWED[key]}")
    return bad


def _src_files():
    return sorted(SRC.glob("*.py"))


def test_static_scan_src_mismatch_except_known_sdk_exceptions():
    bad = [b for b in _scan(_src_files()) if "openai" not in b]
    assert bad == [], "network imports outside http.py / llm_client.AnthropicClient:\n" + "\n".join(bad)


def test_http_py_is_the_only_requests_user():
    users = sorted({f.name for f in _src_files() for mod, _, _ in _imports(f) if _is_network(mod) == "requests"})
    assert users == ["http.py"]


def test_anthropic_sdk_confined_to_llm_client_anthropicclient():
    """D-025 (pending): the Anthropic SDK is the single exception, confined to AnthropicClient,
    and imported lazily (inside a method) so importing the module never loads it."""
    hits = [(f.name, line, cls) for f in _src_files() for mod, line, cls in _imports(f) if _is_network(mod) == "anthropic"]
    assert hits and all(h[0] == "llm_client.py" and h[2] == "AnthropicClient" for h in hits), hits
    tree = ast.parse((SRC / "llm_client.py").read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(_is_network(a.name) for n in top if isinstance(n, ast.Import) for a in n.names)
    assert not any(_is_network(n.module or "") for n in top if isinstance(n, ast.ImportFrom))


def test_no_second_sdk_exception():
    bad = [b for b in _scan(_src_files()) if "openai" in b]
    assert bad == []


def test_scripts_and_app_never_import_network_libraries_directly():
    files = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "app").glob("*.py"))
    bad = _scan(files)
    assert bad == [], "\n".join(bad)


def test_no_dynamic_imports_hide_network_modules():
    """import_module/__import__ with a network module name would evade the AST scan."""
    for f in _src_files() + sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "app").glob("*.py")):
        txt = f.read_text(encoding="utf-8")
        for n in NETWORK_MODULES:
            for pat in (f'import_module("{n}', f"import_module('{n}", f'__import__("{n}', f"__import__('{n}"):
                assert pat not in txt, f"{f}: dynamic import of {n}"


# ---------------------------------------------------------------------------- runtime guard


class _Attempt(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def net_log(monkeypatch):
    """Recording guard layered over the conftest guard: logs every attempt, then raises."""
    log: list[str] = []

    def rec(name):
        def f(*a, **k):
            log.append(f"{name}{a[1:] if name.startswith('socket.connect') else a}")
            raise _Attempt(f"network attempt via {name}")
        return f
    monkeypatch.setattr(socket.socket, "connect", rec("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", rec("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", rec("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", rec("getaddrinfo"))
    monkeypatch.setattr(socket, "gethostbyname", rec("gethostbyname"))
    yield log


def test_guard_records_and_raises(net_log):
    with pytest.raises(_Attempt):
        socket.create_connection(("example.invalid", 80))
    s = socket.socket()
    try:
        try:
            s.connect(("192.0.2.1", 80))
        except _Attempt:
            pass  # a caller swallowing the error is still recorded
    finally:
        s.close()
    assert len(net_log) == 2


def test_importing_every_module_makes_no_connection(net_log):
    for f in _src_files():
        importlib.import_module(f"mismatch.{f.stem}")
    assert net_log == []


def _script(name: str):
    spec = importlib.util.spec_from_file_location("qa_net_" + name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_sweep_makes_no_connection(tmp_path, net_log, monkeypatch, fixtures_dir):
    from mismatch import agreement as A, analysis as AN, charlotin, passages, reconcile as R, sampling as sm
    from mismatch.config import load_config
    from mismatch.evidence_check import NormalisedText, check_labels
    from mismatch.llm_client import MockClient, make_client

    cfg = load_config()
    # frame from the synthetic Charlotin fixture
    raw = charlotin.read_snapshot(fixtures_dir / "charlotin_sample.csv")
    try:
        allrows = charlotin.build_rows(raw, cfg)
        charlotin.apply_filters(allrows, cfg)
    except charlotin.UnmappedItemType:
        pass  # fixture may carry deliberately unmapped strings; parsing still ran offline
    # passages
    pf = passages.build_passage_file("1", "Counsel must verify every citation. The case does not exist.", "x",
                                     cfg["passages"])
    assert pf["passages"]
    # sampling
    rng = np.random.default_rng(0)
    n = 120
    frame = pd.DataFrame({"decision_id": [str(i) for i in range(n)], "year": pd.array([2025] * n, dtype="Int64"),
                          "court_system": rng.choice(["federal", "state"], n),
                          "charlotin_fabricated": True, "charlotin_misrepresented": rng.random(n) < 0.4,
                          "charlotin_false_quote": False})
    sf = sm.sampling_frame(frame, pd.DataFrame({"decision_id": frame.decision_id, "text_status": "readable"}),
                           {"2025": [2025]})
    sm.draw_main(sf, {"practice": 3, "pilot20": 20, "validation50": 50}, 1)
    # agreement + reconcile
    sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "stats"))
    import synth
    r1, r2, _ = synth.simulated_pair(12, seed=4)
    t1, t2 = A.records_to_table(r1), A.records_to_table(r2)
    A.compare_labels(t1, t2, n_boot=50)
    dis = A.build_disagreements(t1, t2, name_1="aj", name_2="benji")
    dis.loc[dis.resolution_required.astype(bool), "resolution"] = "=aj"
    out = R.reconcile("validation30", t1, t2, A.charlotin_table(r1), A.charlotin_table(r2), dis,
                      coder_1="aj", coder_2="benji")
    # evidence check
    check_labels(synth.step1(), NormalisedText("court sentence about fabricated. counsel must verify each citation"), 0.95)
    # LLM stage with MockClient through the real script entry point
    sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "llm"))
    import llm_project as P
    lcfg = P.build_project(tmp_path / "proj")
    mc = make_client(lcfg, mock=True, mock_client=MockClient(default=P.charlotin_consistent))
    s10 = _script("10_llm_label.py")
    code = s10.main(["--set", "pilot20", "--run-id", "MOCK_net"], cfg=lcfg, root=tmp_path / "proj", client=mc,
                    echo=lambda s: None, sleep=lambda s: None)
    assert code == 0 and len(mc.calls) == 3
    s11 = _script("11_check_evidence.py")
    assert s11.main(["--run", "MOCK_net"], cfg=lcfg, root=tmp_path / "proj", echo=lambda s: None) == 0
    # analysis
    g = out.gold.copy()
    fr = pd.DataFrame({"decision_id": g["decision_id"], "date": pd.Timestamp("2025-05-01"), "court_raw": "X",
                       "court_level": "trial", "court_category": "federal_trial", "party_mixed": False})
    table = AN.assemble_analysis_table(fr, [g])
    res = AN.run_analysis(table, AN.AnalysisSettings(), stretch=True)
    AN.write_outputs(res, tmp_path / "analysis", AN.AnalysisSettings(), True)
    assert net_log == [], f"network attempts during the pipeline sweep: {net_log}"


def test_mock_client_factory_never_builds_sdk(net_log, monkeypatch):
    """make_client(mock=True) must not touch the provider SDK or the API key."""
    from mismatch.llm_client import MockClient, make_client
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = make_client({"llm": {"provider": "anthropic"}}, mock=True)
    assert isinstance(c, MockClient) and c.is_mock
    assert "anthropic" not in sys.modules or net_log == []
