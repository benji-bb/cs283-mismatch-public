"""Tests for mismatch.fetch with a fake HTTP session and fake CourtListener JSON."""
from __future__ import annotations

import json
import stat
from pathlib import Path

import pandas as pd
import pytest

from mismatch import fetch
from mismatch import http as mh
from test_http import ROBOTS_ALLOW, FakeResp, make_client

CL_ROBOTS = "https://www.courtlistener.com/robots.txt"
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


def test_plan_tasks_without_and_with_token(tmp_path):
    (tmp_path / "5.pdf").write_bytes(b"%PDF-1.4")
    f = _frame(tmp_path)
    acts = {t.decision_id: t for t in fetch.plan_tasks(f, tmp_path, courtlistener_available=False)}
    assert {k: v.action for k, v in acts.items()} == {
        "1": "fetch", "2": "fetch", "3": "not_retrievable", "4": "not_retrievable", "5": "have_file"}
    assert "web page" in acts["3"].reason and "COURTLISTENER_TOKEN" in acts["3"].reason
    assert "no source link" in acts["4"].reason
    acts2 = {t.decision_id: t.action for t in fetch.plan_tasks(f, tmp_path, courtlistener_available=True)}
    assert acts2["3"] == acts2["4"] == "courtlistener"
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


# ------------------------------------------------------------------ CourtListener
def _cl_json(fixtures_dir: Path, name: str) -> bytes:
    return (fixtures_dir / name).read_bytes()


def test_token_from_env_only(monkeypatch):
    monkeypatch.delenv("COURTLISTENER_TOKEN", raising=False)
    assert fetch.courtlistener_token() is None
    monkeypatch.setenv("COURTLISTENER_TOKEN", "  secret-token ")
    assert fetch.courtlistener_token() == "secret-token"


def test_score_match_prefers_right_case(fixtures_dir):
    res = json.loads(_cl_json(fixtures_dir, "courtlistener_search.json"))["results"]
    scores = [fetch.score_match("Alpha Corp. v. Beta, Inc.", "S.D. New York", "2025-03-01", r, 30) for r in res]
    assert scores.index(max(scores)) == 1
    assert scores[1] >= 0.85 > scores[0] and scores[2] < 0.85


def test_search_url_uses_operators():
    u = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    assert u.startswith(mh.COURTLISTENER_BASE + "search/?type=o&q=")
    assert "caseName%3A%28alpha%20beta%29" in u and "2025-01-30%20TO%202025-03-31" in u


def test_fetch_courtlistener_accepts_confident_match(base_cfg, tmp_path, fixtures_dir):
    task = fetch.FetchTask("3", "external_other", "", "courtlistener", case_name="Alpha Corp. v. Beta, Inc.",
                           court_raw="S.D. New York", date="2025-03-01")
    surl = fetch.courtlistener_search_url(task.case_name, task.date, 30)
    ourl = mh.COURTLISTENER_BASE + "opinions/9222/"
    c, sess, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW,
                                        surl: FakeResp(200, _cl_json(fixtures_dir, "courtlistener_search.json")),
                                        ourl: FakeResp(200, _cl_json(fixtures_dir, "courtlistener_opinion.json"))})
    row, review = fetch.fetch_courtlistener(c, "tok", task, tmp_path, {"accept_score": 0.85})
    assert row["status"] == "ok" and row["file"] == "3.txt" and row["source"] == "courtlistener"
    assert "failed to verify" in (tmp_path / "3.txt").read_text()
    assert review["cl_cluster_id"] == 222
    assert all(h.get("Authorization") == "Token tok" for u, h in sess.calls if "robots" not in u)
    # the token is never written into the cache metadata
    cache_meta = "".join(p.read_text() for p in Path(base_cfg["http"]["cache_dir"]).rglob("*.json"))
    assert "tok" not in cache_meta.replace("token", "")


def test_fetch_courtlistener_low_confidence_goes_to_review(base_cfg, tmp_path, fixtures_dir):
    task = fetch.FetchTask("4", "missing", "", "courtlistener", case_name="Completely Different v. Party",
                           court_raw="D. Oregon", date="2023-06-01")
    surl = fetch.courtlistener_search_url(task.case_name, task.date, 30)
    c, sess, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW,
                                        surl: FakeResp(200, _cl_json(fixtures_dir, "courtlistener_search.json"))})
    row, review = fetch.fetch_courtlistener(c, "tok", task, tmp_path, {"accept_score": 0.85})
    assert row["status"] == "needs_review" and review is not None and review["match_score"] < 0.85
    assert not list(tmp_path.glob("4.*"))
    assert not any("opinions/" in u for u, _ in sess.calls)


def test_quota_check(base_cfg, fixtures_dir):
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW,
                                     mh.COURTLISTENER_BASE + "api-usage/": FakeResp(200, _cl_json(fixtures_dir, "courtlistener_usage.json"))})
    # only the hourly (32 left) and daily (62 left) windows count; the 5/min window (3 left)
    # is handled by the client-side throttle and would otherwise block every batch
    ok, remaining, _ = fetch.check_courtlistener_quota(c, "tok", 5)
    assert ok and remaining == 32
    ok2, _, _ = fetch.check_courtlistener_quota(c, "tok", 32)
    assert not ok2
    ok3, remaining3, _ = fetch.check_courtlistener_quota(c, "tok", 2, min_window_seconds=60)
    assert ok3 and remaining3 == 3


def test_data_modules_do_not_import_requests():
    """Only http.py may touch the network."""
    import mismatch

    root = Path(mismatch.__file__).parent
    for name in ("fetch", "text_extract", "passages", "sampling", "charlotin", "courts"):
        src = (root / f"{name}.py").read_text()
        assert "import requests" not in src and "urllib.request" not in src, name


# ------------------------------------------------------------------ fix round 1: CourtListener errors
def _cl_task():
    return fetch.FetchTask("3", "external_other", "", "courtlistener", case_name="Alpha Corp. v. Beta, Inc.",
                           court_raw="S.D. New York", date="2025-03-01")


def test_fetch_courtlistener_robots_disallowed_row(base_cfg, tmp_path):
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: FakeResp(200, b"User-agent: *\nDisallow: /api/\n")})
    row, review = fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {})
    assert row["status"] == "robots_disallowed" and review is None and "robots" in row["error"]


def test_fetch_courtlistener_connection_error_row(base_cfg, tmp_path):
    import requests

    surl = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW, surl: requests.ConnectionError("down")})
    row, _ = fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {})
    assert row["status"] == "http_error" and "search" in row["error"]


@pytest.mark.parametrize("body", [b"<html>not json</html>", b"[1, 2]", b"\xff\xfe"])
def test_fetch_courtlistener_bad_json_row(base_cfg, tmp_path, body):
    surl = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW, surl: FakeResp(200, body)})
    row, _ = fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {})
    assert row["status"] == "http_error"


def test_fetch_courtlistener_opinion_bad_json_row(base_cfg, tmp_path, fixtures_dir):
    surl = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    ourl = mh.COURTLISTENER_BASE + "opinions/9222/"
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW,
                                     surl: FakeResp(200, _cl_json(fixtures_dir, "courtlistener_search.json")),
                                     ourl: FakeResp(200, b"oops")})
    row, review = fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {"accept_score": 0.85})
    assert row["status"] == "http_error" and row["url"] == ourl and review is not None
    assert not list(tmp_path.glob("3.*"))


def test_fetch_courtlistener_quota_propagates(base_cfg, tmp_path):
    surl = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    base_cfg["http"]["hosts"]["www.courtlistener.com"] = {"min_interval_seconds": 1, "max_per_day": 125}
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW, surl: FakeResp(429)})
    with pytest.raises(mh.QuotaExceeded):
        fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {})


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
    monkeypatch.delenv("COURTLISTENER_TOKEN", raising=False)
    state = {"clock": FakeClock(), "sessions": [], "records": records}

    def run(argv, routes, cfg_path):
        sess = FakeSession(routes)
        state["sessions"].append(sess)
        monkeypatch.setattr(mod, "HttpClient", lambda cfg, max_requests=None: mh.HttpClient(
            cfg, session=sess, sleep=state["clock"].sleep, clock=state["clock"], max_requests=max_requests))
        mod.main(["--config", str(cfg_path), *argv])
        return sess
    return run, state, mod


def _project(tmp_path, kinds_urls, hosts=None, cl_extra=None):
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
                     "confirm_above": 100,
                     "courtlistener": {"min_remaining_quota": 5, "usage_check_every": 1, "accept_score": 0.85,
                                       "review_list": str(tmp_path / "review.csv"), **(cl_extra or {})}}}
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


def test_s03_courtlistener_usage_rechecked_and_stops(tmp_path, s03, monkeypatch, fixtures_dir):
    run, state, _ = s03
    monkeypatch.setenv("COURTLISTENER_TOKEN", "tok")
    cfg, man = _project(tmp_path, [("missing", ""), ("missing", ""), ("missing", "")],
                        hosts={"www.courtlistener.com": {"min_interval_seconds": 1}},
                        cl_extra={"usage_check_every": 1})
    usage_ok = _cl_json(fixtures_dir, "courtlistener_usage.json")
    low = json.loads(usage_ok)
    for r in low["current_usage"]:
        r["remaining"] = 1
    surl = fetch.courtlistener_search_url("Alpha Corp. v. Beta, Inc.", "2025-03-01", 30)
    routes = {CL_ROBOTS: ROBOTS_ALLOW,
              mh.COURTLISTENER_BASE + "api-usage/": [FakeResp(200, usage_ok), FakeResp(200, json.dumps(low).encode())],
              surl: FakeResp(200, b'{"results": []}')}
    sess = run([], routes, cfg)
    urls = [u for u, _ in sess.calls]
    assert urls.count(mh.COURTLISTENER_BASE + "api-usage/") == 2
    assert urls.count(surl) == 1                         # first lookup (search cached for the others anyway)
    assert list(_man(man).index) == ["1"]
    assert "quota" in state["records"][-1]["extra"]["stop_reason"]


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
    _corrupt_throttle(Path(base_cfg["http"]["cache_dir"]), "www.courtlistener.com")
    with pytest.raises(mh.ThrottleStateError):
        fetch.fetch_courtlistener(c, "tok", _cl_task(), tmp_path, {})


def test_s03_corrupt_throttle_file_stops_without_manifest_rows(tmp_path, s03):
    run, state, _ = s03
    url = f"{SITE}/documents/1/x.pdf"
    cfg, man = _project(tmp_path, [("charlotin_pdf", url), ("missing", "")])
    _corrupt_throttle(tmp_path / "cache", "slow.example")
    with pytest.raises(SystemExit, match="throttle state file") as ei:
        run([], {f"{SITE}/robots.txt": ROBOTS_ALLOW, url: PDF}, cfg)
    assert "no manifest rows" in str(ei.value) and "COURTLISTENER_TOKEN" not in str(ei.value)
    assert not man.exists() and state["sessions"][-1].calls == []


def test_usage_without_window_seconds_is_a_clear_error(base_cfg, fixtures_dir):
    usage = json.loads(_cl_json(fixtures_dir, "courtlistener_usage.json"))
    for r in usage["current_usage"]:
        r.pop("window_seconds")
    c, _, _ = make_client(base_cfg, {CL_ROBOTS: ROBOTS_ALLOW,
                                     mh.COURTLISTENER_BASE + "api-usage/": FakeResp(200, json.dumps(usage).encode())})
    with pytest.raises(fetch.UsageFormatError, match="window_seconds") as ei:
        fetch.check_courtlistener_quota(c, "tok", 5)
    assert "'remaining'" in str(ei.value) and "'rate'" in str(ei.value)   # keys received are printed


def test_s03_usage_format_error_message_has_no_token_hint(tmp_path, s03, monkeypatch):
    run, state, _ = s03
    monkeypatch.setenv("COURTLISTENER_TOKEN", "tok")
    cfg, man = _project(tmp_path, [("missing", "")], hosts={"www.courtlistener.com": {"min_interval_seconds": 1}})
    run([], {CL_ROBOTS: ROBOTS_ALLOW, mh.COURTLISTENER_BASE + "api-usage/": FakeResp(200, b'{"detail": "x"}')}, cfg)
    reason = state["records"][-1]["extra"]["stop_reason"]
    assert "unexpected CourtListener /api-usage/ format" in reason and "COURTLISTENER_TOKEN" not in reason
    assert not man.exists()


def test_record_existing_keeps_courtlistener_url_and_source(tmp_path):
    p = tmp_path / "3.txt"
    p.write_text("opinion text")
    last = {"decision_id": "3", "source": "courtlistener", "status": "ok", "file": "3.txt",
            "url": mh.COURTLISTENER_BASE + "opinions/9222/", "match_score": "0.93",
            "retrieved_at": "2026-11-18T01:00:00+00:00"}
    t = fetch.FetchTask("3", "external_other", "https://blog.example/x", "have_file")
    row = fetch.record_existing(t, p, None, last)
    assert row["url"] == last["url"] and row["source"] == "courtlistener" and row["match_score"] == "0.93"
    assert row["retrieved_at"] == last["retrieved_at"]
    assert fetch.record_existing(t, p, None, None)["url"] == "https://blog.example/x"
    man = pd.DataFrame([{**last}, {**last, "status": "http_error", "url": "u2"}])
    assert fetch.last_ok_rows(man)["3"]["url"] == last["url"]


def test_s03_rerun_keeps_courtlistener_row_unchanged(tmp_path, s03):
    run, state, _ = s03
    cfg, man = _project(tmp_path, [("external_other", "https://blog.example/x")])
    (tmp_path / "dec").mkdir()
    (tmp_path / "dec" / "1.txt").write_text("opinion")
    cl_url = mh.COURTLISTENER_BASE + "opinions/9222/"
    fetch.append_manifest(man, [{"decision_id": "1", "source": "courtlistener", "url": cl_url, "status": "ok",
                                 "sha256": fetch.sha256_file(tmp_path / "dec" / "1.txt"), "file": "1.txt"}])
    run([], {}, cfg)
    df = fetch.read_manifest(man)
    assert len(df) == 1 and state["records"][-1]["counts"]["unchanged"] == 1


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
