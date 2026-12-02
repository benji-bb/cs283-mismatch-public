"""Tests for mismatch.fetch with a fake HTTP session."""
from __future__ import annotations

import stat
from pathlib import Path

import pandas as pd
import pytest

from mismatch import fetch
from mismatch import http as mh
from test_http import ROBOTS_ALLOW, FakeResp, make_client

SITE = "https://slow.example"


def _frame(tmp_path):
    return pd.DataFrame({
        "decision_id": ["1", "2", "3", "4", "5"],
        "case_name": ["Alpha Corp. v. Beta, Inc."] * 5,
        "court_raw": ["S.D. New York"] * 5,
        "date": pd.to_datetime(["2025-03-01"] * 5),
        "source_kind": ["charlotin_pdf", "external_pdf", "external_other", "missing", "charlotin_pdf"],
        "source_url": [f"{SITE}/documents/1/a.pdf", "https://ext.example/b.pdf", "https://blog.example/x", "",
                       f"{SITE}/documents/5/e.pdf"],
    })


def test_plan_tasks(tmp_path):
    (tmp_path / "5.pdf").write_bytes(b"%PDF-1.4")
    f = _frame(tmp_path)
    acts = {t.decision_id: t for t in fetch.plan_tasks(f, tmp_path)}
    assert {k: v.action for k, v in acts.items()} == {
        "1": "fetch", "2": "fetch", "3": "not_retrievable", "4": "not_retrievable", "5": "have_file"}
    assert "web page" in acts["3"].reason and "no source link" in acts["4"].reason
    assert acts["1"].date == "2025-03-01"


def test_fetch_pdf_ok_writes_read_only_file(base_cfg, tmp_path):
    url = f"{SITE}/documents/1/a.pdf"
    c, sess, _ = make_client(base_cfg, {f"{SITE}/robots.txt": ROBOTS_ALLOW,
                                        url: FakeResp(200, b"%PDF-1.4 hello", {"Content-Type": "application/pdf"})})
    task = fetch.FetchTask("1", "charlotin_pdf", url, "fetch")
    row = fetch.fetch_pdf(c, task, tmp_path)
    p = tmp_path / "1.pdf"
    assert row["status"] == "ok" and row["file"] == "1.pdf" and p.read_bytes() == b"%PDF-1.4 hello"
    assert row["sha256"] == fetch.sha256_bytes(b"%PDF-1.4 hello") and row["source"] == "charlotin"
    assert not (p.stat().st_mode & stat.S_IWUSR)
    # second fetch: served from cache, file untouched, no new network call
    n = len(sess.calls)
    assert fetch.fetch_pdf(c, task, tmp_path)["status"] == "ok" and len(sess.calls) == n


@pytest.mark.parametrize("resp,status", [
    (FakeResp(200, b"<html>login</html>", {"Content-Type": "text/html"}), "not_pdf"),
    (FakeResp(404, b"", {}), "http_error"),
])
def test_fetch_pdf_failures(base_cfg, tmp_path, resp, status):
    url = f"{SITE}/documents/2/b.pdf"
    c, _, _ = make_client(base_cfg, {f"{SITE}/robots.txt": ROBOTS_ALLOW, url: resp})
    row = fetch.fetch_pdf(c, fetch.FetchTask("2", "charlotin_pdf", url, "fetch"), tmp_path)
    assert row["status"] == status and not (tmp_path / "2.pdf").exists()


def test_fetch_pdf_robots_disallowed(base_cfg, tmp_path):
    url = f"{SITE}/documents/3/c.pdf"
    c, sess, _ = make_client(base_cfg, {f"{SITE}/robots.txt": FakeResp(200, b"User-agent: *\nDisallow: /documents/\n"),
                                        url: FakeResp(200, b"%PDF-1.4")})
    row = fetch.fetch_pdf(c, fetch.FetchTask("3", "charlotin_pdf", url, "fetch"), tmp_path)
    assert row["status"] == "robots_disallowed"
    assert url not in [u for u, _ in sess.calls]


def test_fetch_pdf_budget_propagates(base_cfg, tmp_path):
    url = f"{SITE}/documents/4/d.pdf"
    c, _, _ = make_client(base_cfg, {f"{SITE}/robots.txt": ROBOTS_ALLOW, url: FakeResp(200, b"%PDF-1.4")})
    c.set_budget("slow.example", 1)  # robots.txt uses the only request
    with pytest.raises(mh.BudgetExceeded):
        fetch.fetch_pdf(c, fetch.FetchTask("4", "charlotin_pdf", url, "fetch"), tmp_path)


def test_manifest_append_only_and_current(tmp_path):
    m = tmp_path / "manifest.csv"
    fetch.append_manifest(m, [{"decision_id": "1", "status": "http_error", "error": "HTTP 503"}])
    fetch.append_manifest(m, [{"decision_id": "1", "status": "ok", "sha256": "ab"},
                              {"decision_id": "2", "status": "not_retrievable"}])
    df = fetch.read_manifest(m)
    assert len(df) == 3 and list(df.columns) == fetch.MANIFEST_COLUMNS
    cur = fetch.current_manifest(df).set_index("decision_id")
    assert cur.loc["1", "status"] == "ok" and cur.loc["2", "status"] == "not_retrievable"


def test_record_existing(tmp_path):
    p = tmp_path / "7.pdf"
    p.write_bytes(b"%PDF-1.4 x")
    row = fetch.record_existing(fetch.FetchTask("7", "charlotin_pdf", "u", "have_file"), p, None)
    assert row["status"] == "ok" and row["bytes"] == 10 and row["sha256"] == fetch.sha256_bytes(b"%PDF-1.4 x")


def test_data_modules_do_not_import_requests():
    """Only http.py may touch the network."""
    import mismatch

    root = Path(mismatch.__file__).parent
    for name in ("fetch", "text_extract", "passages", "sampling", "charlotin", "courts"):
        src = (root / f"{name}.py").read_text()
        assert "import requests" not in src and "urllib.request" not in src, name


# ------------------------------------------------------------------ fix round 1: script 03 loop
import importlib.util  # noqa: E402
import sys  # noqa: E402

from test_http import FakeClock, FakeSession  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PDF = FakeResp(200, b"%PDF-1.4 x", {"Content-Type": "application/pdf"})


def _load(script: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def s03(monkeypatch, tmp_path):
    """Script 03 with a fake HTTP session: returns (run(argv, routes), state)."""
    mod = _load("03_fetch_texts.py", "t03_fetch_texts")
    records = []
    monkeypatch.setattr(mod, "write_run_record", lambda *a, **k: records.append(k))
    state = {"clock": FakeClock(), "sessions": [], "records": records}

    def run(argv, routes, cfg_path):
        sess = FakeSession(routes)
        state["sessions"].append(sess)
        monkeypatch.setattr(mod, "HttpClient", lambda cfg, max_requests=None: mh.HttpClient(
            cfg, session=sess, sleep=state["clock"].sleep, clock=state["clock"], max_requests=max_requests))
        mod.main(["--config", str(cfg_path), *argv])
        return sess
    return run, state, mod


def _project(tmp_path, kinds_urls, hosts=None):
    import yaml

    n = len(kinds_urls)
    frame = pd.DataFrame({
        "decision_id": [str(i + 1) for i in range(n)],
        "case_name": ["Alpha Corp. v. Beta, Inc."] * n, "court_raw": ["S.D. New York"] * n,
        "date": pd.to_datetime(["2025-03-01"] * n),
        "source_kind": [k for k, _ in kinds_urls], "source_url": [u for _, u in kinds_urls]})
    fp = tmp_path / "frame.parquet"
    frame.to_parquet(fp, index=False)
    cfg = {"http": {"user_agent": "t/0.1 (contact: t@example.org)", "cache_dir": str(tmp_path / "cache"),
                    "hosts": hosts or {}, "default_host": {"min_interval_seconds": 5}, "max_retries": 1,
                    "backoff_base_seconds": 1, "max_wait_seconds": 900, "respect_robots": True},
           "frame": {"path": str(fp)},
           "fetch": {"decisions_dir": str(tmp_path / "dec"), "manifest": str(tmp_path / "dec" / "manifest.csv"),
                     "confirm_above": 100}}
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, tmp_path / "dec" / "manifest.csv"


def _man(path):
    return fetch.current_manifest(fetch.read_manifest(path)).set_index("decision_id")


def test_s03_max_requests_stops_then_resumes(tmp_path, s03):
    run, state, _ = s03
    urls = [f"{SITE}/documents/{i}/x.pdf" for i in range(1, 5)]
    cfg, man = _project(tmp_path, [("charlotin_pdf", u) for u in urls])
    routes = {f"{SITE}/robots.txt": ROBOTS_ALLOW, **{u: PDF for u in urls}}
    sess = run(["--max-requests", "3"], routes, cfg)
    assert len(sess.calls) == 3                         # robots + 2 PDFs; the budget is enforced in HttpClient
    assert sorted(_man(man).index) == ["1", "2"]
    rec = state["records"][-1]
    assert rec["counts"]["network_requests"] == 3 and rec["counts"]["network_tasks_left"] == 2
    assert "global request budget" in rec["extra"]["stop_reason"]
    sess2 = run([], routes, cfg)                        # resume: robots.txt cached on disk, done files skipped
    assert [u for u, _ in sess2.calls] == urls[2:]
    assert (_man(man)["status"] == "ok").all() and len(_man(man)) == 4


def test_s03_max_requests_zero_makes_no_requests(tmp_path, s03):
    run, _, _ = s03
    cfg, man = _project(tmp_path, [("charlotin_pdf", f"{SITE}/documents/1/x.pdf")])
    sess = run(["--max-requests", "0"], {}, cfg)
    assert sess.calls == [] and not man.exists()


def test_s03_quota_on_one_host_stops_only_that_host(tmp_path, s03):
    run, state, _ = s03
    blackout_all_day = {"weekday": "Monday", "start": "00:00", "end": "23:59", "timezone": "UTC"}
    hosts = {"slow.example": {"min_interval_seconds": 5, "blackout": blackout_all_day}}
    state["clock"].t = 1_000_000.0                       # 1970-01-12 is a Monday (UTC)
    a = [f"{SITE}/documents/{i}/x.pdf" for i in (1, 2)]
    b = ["https://ext.example/3.pdf", "https://ext.example/4.pdf"]
    cfg, man = _project(tmp_path, [("charlotin_pdf", a[0]), ("external_pdf", b[0]),
                                   ("charlotin_pdf", a[1]), ("external_pdf", b[1])], hosts=hosts)
    sess = run([], {"https://ext.example/robots.txt": ROBOTS_ALLOW, **{u: PDF for u in a + b}}, cfg)
    assert not any("slow.example" in u for u, _ in sess.calls)
    cur = _man(man)
    assert sorted(cur.index) == ["2", "4"] and (cur["status"] == "ok").all()
    rec = state["records"][-1]
    assert "slow.example" in rec["extra"]["stop_reason"] and "maintenance" in rec["extra"]["stop_reason"]
    assert rec["counts"]["network_tasks_left"] == 2


def test_s03_budget_exceeded_stops_all_hosts(tmp_path, s03):
    run, state, _ = s03
    cfg, man = _project(tmp_path, [("charlotin_pdf", f"{SITE}/documents/1/x.pdf"),
                                   ("external_pdf", "https://ext.example/2.pdf")])
    sess = run(["--max-requests", "1"], {f"{SITE}/robots.txt": ROBOTS_ALLOW,
                                         f"{SITE}/documents/1/x.pdf": PDF, "https://ext.example/2.pdf": PDF}, cfg)
    assert len(sess.calls) == 1 and not man.exists()
    assert "all hosts" in state["records"][-1]["extra"]["stop_reason"]


def test_s03_refresh_failed(tmp_path, s03):
    run, state, _ = s03
    url = f"{SITE}/documents/1/x.pdf"
    cfg, man = _project(tmp_path, [("charlotin_pdf", url)])
    run([], {f"{SITE}/robots.txt": ROBOTS_ALLOW, url: FakeResp(404, b"")}, cfg)
    assert _man(man).loc["1", "status"] == "http_error"
    sess = run([], {url: PDF}, cfg)                      # plain re-run: cached 404, nothing fetched
    assert sess.calls == [] and _man(man).loc["1", "status"] == "http_error"
    sess = run(["--refresh-failed"], {url: PDF}, cfg)
    assert [u for u, _ in sess.calls] == [url]
    assert _man(man).loc["1", "status"] == "ok" and (tmp_path / "dec" / "1.pdf").exists()
    assert state["records"][-1]["extra"]["refreshed"] == 1


def test_load_ids_clear_errors(tmp_path):
    from mismatch.config import load_ids

    with pytest.raises(SystemExit, match="not found"):
        load_ids(tmp_path / "nope.csv")
    (tmp_path / "a.csv").write_text("id\n1\n")
    with pytest.raises(SystemExit, match="no 'decision_id' column"):
        load_ids(tmp_path / "a.csv")
    (tmp_path / "b.csv").write_text("decision_id\n\n")
    with pytest.raises(SystemExit, match="no decision ids"):
        load_ids(tmp_path / "b.csv")
    (tmp_path / "c.csv").write_text("")
    with pytest.raises(SystemExit, match="cannot read"):
        load_ids(tmp_path / "c.csv")
    (tmp_path / "d.csv").write_text("decision_id,set\n 7 ,x\n3,x\n7,x\n")
    assert load_ids(tmp_path / "d.csv") == ["7", "3"]


# ------------------------------------------------------------------ fix round 2
def _corrupt_throttle(cfg_http_cache: Path, host: str) -> None:
    d = cfg_http_cache / "_throttle"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{host}.json").write_text("{corrupt")


def test_throttle_error_propagates_from_fetchers(base_cfg, tmp_path):
    _corrupt_throttle(Path(base_cfg["http"]["cache_dir"]), "slow.example")
    c, _, _ = make_client(base_cfg, {})
    with pytest.raises(mh.ThrottleStateError):
        fetch.fetch_pdf(c, fetch.FetchTask("1", "charlotin_pdf", f"{SITE}/documents/1/a.pdf", "fetch"), tmp_path)


def test_s03_corrupt_throttle_file_stops_without_manifest_rows(tmp_path, s03):
    run, state, _ = s03
    url = f"{SITE}/documents/1/x.pdf"
    cfg, man = _project(tmp_path, [("charlotin_pdf", url), ("missing", "")])
    _corrupt_throttle(tmp_path / "cache", "slow.example")
    with pytest.raises(SystemExit, match="throttle state file") as ei:
        run([], {f"{SITE}/robots.txt": ROBOTS_ALLOW, url: PDF}, cfg)
    assert "no manifest rows" in str(ei.value)
    assert not man.exists() and state["sessions"][-1].calls == []


# ------------------------------------------------------------------ reproducibility audit (m6)
PREFIXED = b"Cas:25-2021:Typ:bkbk:Dat:07/16/2026:Jud:X:Doc:FinalOpinion:Cap:A v B\n%PDF-1.6\r%\xe2\xe3\xcf\xd3\r\n1 0 obj"


def test_pdf_with_docketing_prefix_is_accepted(base_cfg, tmp_path):
    url = f"{SITE}/documents/9/p.pdf"
    c, _, _ = make_client(base_cfg, {f"{SITE}/robots.txt": ROBOTS_ALLOW,
                                     url: FakeResp(200, PREFIXED, {"Content-Type": "application/pdf"})})
    row = fetch.fetch_pdf(c, fetch.FetchTask("9", "charlotin_pdf", url, "fetch"), tmp_path)
    assert row["status"] == "ok" and (tmp_path / "9.pdf").read_bytes() == PREFIXED   # stored unchanged
    assert fetch.pdf_header_offset(PREFIXED) == PREFIXED.index(b"%PDF-")
    assert fetch.pdf_header_offset(b"x" * 1100 + b"%PDF-") is None


@pytest.mark.parametrize("body,kind", [
    (b"", "empty body"), (b"<!DOCTYPE html><html><body>Just a moment...</body></html>", "an HTML page"),
    (b'{"detail": "no"}', "JSON"), (b"hello there", "plain text"), (b"\x89PNG\r\n\x1a\n\x00\xff\xfe", "binary data"),
])
def test_not_pdf_message_reports_what_was_received(body, kind):
    msg = fetch.describe_non_pdf(body, "application/pdf")
    assert kind in msg and f"{len(body)} bytes" in msg and "'application/pdf'" in msg
