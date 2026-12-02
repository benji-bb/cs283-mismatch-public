"""Tests for mismatch.http with a fake session (no real network)."""
from __future__ import annotations

import json

import pytest
import requests

from mismatch import http as mh


class FakeResp:
    def __init__(self, status=200, content=b"ok", headers=None, url=""):
        self.status_code = status
        self.content = content
        self.headers = headers or {"Content-Type": "text/plain"}
        self.url = url


class FakeSession:
    """Returns queued responses per URL and records every call."""

    def __init__(self, routes):
        self.routes = {k: list(v) if isinstance(v, list) else [v] for k, v in routes.items()}
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, headers=None, timeout=None, allow_redirects=True):
        self.calls.append((url, dict(headers or {})))
        q = self.routes.get(url)
        if not q:
            return FakeResp(404, b"", url=url)
        r = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(r, Exception):
            raise r
        r.url = url
        return r


class FakeClock:
    def __init__(self, t=1_000_000.0):
        self.t = t
        self.sleeps: list[float] = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def make_client(cfg, routes, clock=None):
    clock = clock or FakeClock()
    sess = FakeSession(routes)
    c = mh.HttpClient(cfg, session=sess, sleep=clock.sleep, clock=clock)
    return c, sess, clock


ROBOTS_ALLOW = FakeResp(200, b"User-agent: *\nAllow: /\n")


def test_network_guard_blocks_real_requests():
    with pytest.raises(Exception) as ei:
        requests.get("http://example.com", timeout=2)
    assert "real network request" in str(ei.value) or "NetworkBlocked" in repr(ei.value)


def test_compute_wait_min_interval():
    p = mh.HostPolicy(min_interval_seconds=5)
    assert mh.compute_wait(100.0, [], p) == 0
    assert mh.compute_wait(100.0, [98.0], p) == pytest.approx(3.0)
    assert mh.compute_wait(100.0, [90.0], p) == 0
    assert mh.compute_wait(100.0, [98.0], p, extra_min_interval=10) == pytest.approx(8.0)


def test_compute_wait_rolling_windows():
    p = mh.HostPolicy(min_interval_seconds=0, max_per_minute=5, max_per_hour=50, max_per_day=125)
    now = 10_000.0
    ts = [now - 50, now - 40, now - 30, now - 20, now - 10]  # 5 in last minute
    assert mh.compute_wait(now, ts, p) == pytest.approx(10.0)  # oldest leaves window at now+10
    day = [now - 80_000 + i for i in range(125)]
    assert mh.compute_wait(now, day, p) > 3600


def test_user_agent_robots_and_cache(base_cfg):
    url = "https://slow.example/a.pdf"
    c, sess, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW,
                                        url: FakeResp(200, b"%PDF-1.4 data")})
    r1 = c.get(url)
    assert r1.content == b"%PDF-1.4 data" and not r1.from_cache
    assert all(h["User-Agent"] == base_cfg["http"]["user_agent"] for _, h in sess.calls)
    r2 = c.get(url)
    assert r2.from_cache and r2.content == r1.content
    assert [u for u, _ in sess.calls] == ["https://slow.example/robots.txt", url]
    # a fresh client re-uses the on-disk cache (robots.txt included)
    c2, sess2, _ = make_client(base_cfg, {})
    assert c2.get(url).from_cache and sess2.calls == []


def test_min_interval_enforced_between_requests(base_cfg):
    c, sess, clock = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW,
                                            "https://slow.example/1": FakeResp(),
                                            "https://slow.example/2": FakeResp()})
    c.get("https://slow.example/1")
    c.get("https://slow.example/2")
    # robots, 1, 2: two waits of 5 s each
    assert clock.sleeps == [pytest.approx(5.0), pytest.approx(5.0)]


def test_throttle_shared_across_clients(base_cfg):
    clock = FakeClock()
    routes = {"https://slow.example/robots.txt": ROBOTS_ALLOW, "https://slow.example/x": FakeResp(),
              "https://slow.example/y": FakeResp()}
    c1, _, _ = make_client(base_cfg, routes, clock)
    c2, _, _ = make_client(base_cfg, routes, clock)
    c1.get("https://slow.example/x")
    clock.sleeps.clear()
    c2.get("https://slow.example/y")  # robots cached on disk; must still wait 5 s after c1
    assert clock.sleeps == [pytest.approx(5.0)]


def test_robots_disallow(base_cfg):
    c, sess, _ = make_client(base_cfg, {
        "https://slow.example/robots.txt": FakeResp(200, b"User-agent: *\nDisallow: /private/\n")})
    with pytest.raises(mh.RobotsDisallowed):
        c.get("https://slow.example/private/doc.pdf")
    assert [u for u, _ in sess.calls] == ["https://slow.example/robots.txt"]


def test_robots_absent_allows_and_crawl_delay(base_cfg):
    c, _, _ = make_client(base_cfg, {"https://other.example/p": FakeResp()})  # robots 404
    assert c.get("https://other.example/p").ok
    c2, _, clock = make_client(base_cfg, {
        "https://delay.example/robots.txt": FakeResp(200, b"User-agent: *\nCrawl-delay: 30\nAllow: /\n"),
        "https://delay.example/q": FakeResp()})
    c2.get("https://delay.example/q")
    assert clock.sleeps[-1] == pytest.approx(30.0)


def test_retry_backoff_and_retry_after(base_cfg):
    url = "https://slow.example/flaky"
    c, sess, clock = make_client(base_cfg, {
        "https://slow.example/robots.txt": ROBOTS_ALLOW,
        url: [FakeResp(503), FakeResp(429, headers={"Retry-After": "60"}), FakeResp(200, b"fine")]})
    r = c.get(url)
    assert r.ok and r.content == b"fine"
    assert any(abs(s - 2.0) < 1e-6 for s in clock.sleeps)  # first backoff
    assert any(abs(s - 60.0) < 1e-6 for s in clock.sleeps)
    assert sum(1 for u, _ in sess.calls if u == url) == 3


def test_retries_exhausted_returns_last_and_not_cached(base_cfg):
    url = "https://slow.example/down"
    c, sess, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW, url: FakeResp(500)})
    r = c.get(url)
    assert r.status_code == 500
    assert c.cached(url) is None
    assert sum(1 for u, _ in sess.calls if u == url) == base_cfg["http"]["max_retries"] + 1


def test_connection_error_raises_after_retries(base_cfg):
    url = "https://slow.example/err"
    c, _, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW,
                                     url: requests.ConnectionError("boom")})
    with pytest.raises(mh.HttpError):
        c.get(url)


def test_auth_header_not_cached(base_cfg, tmp_path):
    url = "https://cl.example/api/x"
    c, _, _ = make_client(base_cfg, {"https://cl.example/robots.txt": ROBOTS_ALLOW,
                                     url: FakeResp(200, b"{}", headers={"Content-Type": "application/json",
                                                                         "Set-Cookie": "s=1"})})
    c.get(url, headers={"Authorization": "Token SECRET123"})
    for p in (tmp_path / "cache").rglob("*"):
        if p.is_file():
            assert b"SECRET123" not in p.read_bytes()
    meta = json.loads(c._cache_paths(url)[1].read_text())
    assert "Set-Cookie" not in meta["headers"]


def test_budget_exceeded(base_cfg):
    c, _, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW,
                                     "https://slow.example/1": FakeResp(), "https://slow.example/2": FakeResp()})
    c.set_budget("slow.example", 2)
    c.get("https://slow.example/1")  # robots + 1 = 2
    with pytest.raises(mh.BudgetExceeded):
        c.get("https://slow.example/2")


def test_quota_exceeded_stops_cleanly(base_cfg):
    base_cfg["http"]["max_wait_seconds"] = 30
    routes = {"https://cl.example/robots.txt": ROBOTS_ALLOW}
    routes.update({f"https://cl.example/{i}": FakeResp() for i in range(60)})
    c, _, _ = make_client(base_cfg, routes)
    with pytest.raises(mh.QuotaExceeded):
        for i in range(60):  # hourly cap (50) forces a wait far above 30 s
            c.get(f"https://cl.example/{i}")


def test_user_agent_requires_contact(base_cfg):
    base_cfg["http"]["user_agent"] = "no-contact"
    with pytest.raises(mh.HttpError):
        mh.HttpClient(base_cfg, session=FakeSession({}))


# ------------------------------------------------------------------ fix round 1 (D-029e/f and review items)
import datetime as _dt  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

BLACKOUT = {"weekday": "Thursday", "start": "21:00", "end": "23:59", "timezone": "America/Los_Angeles"}


def _epoch(y, mo, d, h, mi, s=0, tz="America/Los_Angeles"):
    return _dt.datetime(y, mo, d, h, mi, s, tzinfo=ZoneInfo(tz)).timestamp()


@pytest.mark.parametrize("when,inside", [
    (_epoch(2026, 11, 19, 21, 0), True),        # Thursday 21:00 PT: start, inclusive
    (_epoch(2026, 11, 19, 23, 59, 59), True),   # Thursday 23:59:59 PT: end minute, inclusive
    (_epoch(2026, 11, 19, 20, 59, 59), False),  # just before
    (_epoch(2026, 11, 20, 0, 0), False),        # Friday 00:00 PT
    (_epoch(2026, 11, 18, 22, 0), False),       # Wednesday same hour
    (_epoch(2026, 7, 16, 22, 30), True),        # Thursday in summer time (PDT)
])
def test_blackout_window_contains(when, inside):
    w = mh.BlackoutWindow.from_dict(BLACKOUT)
    assert w.contains(when) is inside


def test_blackout_window_rejects_bad_config():
    with pytest.raises(mh.HttpError):
        mh.BlackoutWindow.from_dict({**BLACKOUT, "weekday": "Thurs"})
    with pytest.raises(mh.HttpError):
        mh.BlackoutWindow.from_dict({**BLACKOUT, "start": "23:00", "end": "01:00"})


def test_blackout_blocks_live_requests_but_not_cache(base_cfg):
    base_cfg["http"]["hosts"]["cl.example"]["blackout"] = BLACKOUT
    url = "https://cl.example/api/x"
    clock = FakeClock(_epoch(2026, 11, 19, 20, 0))     # Thursday 20:00 PT: allowed
    c, sess, _ = make_client(base_cfg, {"https://cl.example/robots.txt": ROBOTS_ALLOW, url: FakeResp(200, b"{}"),
                                        "https://cl.example/api/y": FakeResp(200, b"{}")}, clock)
    assert c.get(url).ok
    clock.t = _epoch(2026, 11, 19, 22, 15)              # inside the window
    n = len(sess.calls)
    assert c.get(url).from_cache                        # cached responses are still served
    with pytest.raises(mh.QuotaExceeded, match="maintenance window"):
        c.get("https://cl.example/api/y")
    assert len(sess.calls) == n                         # nothing went out
    other = "https://slow.example/z"                    # other hosts are unaffected
    c2, _, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW, other: FakeResp()}, clock)
    assert c2.get(other).ok
    clock.t = _epoch(2026, 11, 20, 0, 1)                # Friday: allowed again
    assert c.get("https://cl.example/api/y").ok


def test_blackout_reached_during_throttle_wait(base_cfg):
    base_cfg["http"]["hosts"]["cl.example"]["blackout"] = BLACKOUT
    clock = FakeClock(_epoch(2026, 11, 19, 20, 59, 55))
    c, sess, _ = make_client(base_cfg, {"https://cl.example/robots.txt": ROBOTS_ALLOW,
                                        "https://cl.example/a": FakeResp()}, clock)
    with pytest.raises(mh.QuotaExceeded):              # robots at 20:59:55, then a 12 s wait -> 21:00:07
        c.get("https://cl.example/a")
    assert [u for u, _ in sess.calls] == ["https://cl.example/robots.txt"]


def test_config_yaml_has_courtlistener_blackout():
    from mismatch.config import load_config

    cfg = load_config()
    pol = mh.HostPolicy.from_dict(cfg["http"]["hosts"]["www.courtlistener.com"])
    assert pol.blackout and pol.blackout_at(_epoch(2026, 11, 19, 22, 0)) is not None
    assert pol.blackout_at(_epoch(2026, 11, 19, 12, 0)) is None


@pytest.mark.parametrize("status", [401, 403, 407, 408])
def test_auth_failures_not_cached_and_good_token_then_works(base_cfg, status):
    url = "https://cl.example/api/z"
    c, sess, _ = make_client(base_cfg, {"https://cl.example/robots.txt": ROBOTS_ALLOW,
                                        url: [FakeResp(status, b"denied"), FakeResp(200, b'{"ok": 1}')]})
    r1 = c.get(url, headers={"Authorization": "Token BAD"})
    assert r1.status_code == status and c.cached(url) is None
    r2 = c.get(url, headers={"Authorization": "Token GOOD"})
    assert r2.ok and not r2.from_cache and r2.json() == {"ok": 1}
    assert c.get(url).from_cache                        # the good response is cached
    assert sum(1 for u, _ in sess.calls if u == url) == 2


def test_legacy_cached_401_is_ignored(base_cfg):
    url = "https://slow.example/old"
    c, sess, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW, url: FakeResp(200, b"new")})
    c._store(mh.Response(url=url, status_code=401, headers={}, content=b"old", fetched_at=1.0))
    assert c.cached(url) is None
    assert c.get(url).content == b"new"


def test_429_on_rolling_window_host_is_quota(base_cfg):
    url = "https://cl.example/api/q"
    c, sess, _ = make_client(base_cfg, {"https://cl.example/robots.txt": ROBOTS_ALLOW,
                                        url: [FakeResp(429), FakeResp(200)]})
    with pytest.raises(mh.QuotaExceeded, match="429"):
        c.get(url)
    assert sum(1 for u, _ in sess.calls if u == url) == 1    # no retry on a rolling-window host


def test_global_budget_counts_all_hosts(base_cfg):
    routes = {"https://slow.example/robots.txt": ROBOTS_ALLOW, "https://slow.example/1": FakeResp(),
              "https://other.example/2": FakeResp()}
    clock = FakeClock()
    sess = FakeSession(routes)
    c = mh.HttpClient(base_cfg, session=sess, sleep=clock.sleep, clock=clock, max_requests=3)
    c.get("https://slow.example/1")                    # robots + 1 = 2
    with pytest.raises(mh.BudgetExceeded, match="global"):
        c.get("https://other.example/2")               # robots.txt (404) = 3, then the page would be 4
    assert c.total_requests == 3
    assert c.get("https://slow.example/1").from_cache  # cache hits never count


def test_throttle_state_atomic_and_corrupt_file_raises(base_cfg):
    c, _, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW, "https://slow.example/1": FakeResp()})
    c.get("https://slow.example/1")
    state_dir = c.cache_dir / "_throttle"
    state = state_dir / "slow.example.json"
    assert len(json.loads(state.read_text())) == 2
    assert not list(state_dir.glob("*.tmp"))
    state.write_text("{not json")
    c2, _, _ = make_client(base_cfg, {"https://slow.example/2": FakeResp()})
    with pytest.raises(mh.ThrottleStateError, match="not reset"):
        c2.get("https://slow.example/2")
    assert state.read_text() == "{not json"            # never silently reset


def test_cross_host_redirect_followed_through_get(base_cfg):
    a, b = "https://slow.example/doc", "https://files.example/real.pdf"
    c, sess, clock = make_client(base_cfg, {
        "https://slow.example/robots.txt": ROBOTS_ALLOW,
        a: FakeResp(302, b"", {"Location": b}),
        "https://files.example/robots.txt": FakeResp(200, b"User-agent: *\nAllow: /\n"),
        b: FakeResp(200, b"%PDF-1.4 x", {"Content-Type": "application/pdf"})})
    r = c.get(a, headers={"Authorization": "Token SECRET"})
    assert r.ok and r.content == b"%PDF-1.4 x" and r.final_url == b and r.url == a
    urls = [u for u, _ in sess.calls]
    assert urls == [ "https://slow.example/robots.txt", a, "https://files.example/robots.txt", b]
    hdr_b = dict(sess.calls[3][1])
    assert "Authorization" not in hdr_b and hdr_b["User-Agent"] == base_cfg["http"]["user_agent"]
    assert c.network_requests == {"slow.example": 2, "files.example": 2}
    n = len(sess.calls)
    assert c.get(a).from_cache and c.get(b).from_cache and len(sess.calls) == n


def test_redirect_into_robots_disallowed_and_hop_limit(base_cfg):
    a = "https://slow.example/r"
    c, _, _ = make_client(base_cfg, {
        "https://slow.example/robots.txt": FakeResp(200, b"User-agent: *\nDisallow: /private/\n"),
        a: FakeResp(301, b"", {"Location": "/private/x.pdf"})})
    with pytest.raises(mh.RobotsDisallowed):
        c.get(a)
    base_cfg["http"]["max_redirects"] = 2
    loop = {"https://slow.example/robots.txt": ROBOTS_ALLOW}
    loop.update({f"https://slow.example/h{i}": FakeResp(302, b"", {"Location": f"/h{i + 1}"}) for i in range(10)})
    c2, _, _ = make_client(base_cfg, loop)
    with pytest.raises(mh.HttpError, match="redirects"):
        c2.get("https://slow.example/h0")


def test_robots_ttl_refetches_after_expiry(base_cfg):
    base_cfg["http"]["robots_ttl_hours"] = 24
    robots = "https://slow.example/robots.txt"
    clock = FakeClock()
    routes = {robots: [FakeResp(200, b"User-agent: *\nAllow: /\n"), FakeResp(200, b"User-agent: *\nDisallow: /\n")],
              "https://slow.example/1": FakeResp(), "https://slow.example/2": FakeResp(),
              "https://slow.example/3": FakeResp()}
    c, sess, _ = make_client(base_cfg, routes, clock)
    c.get("https://slow.example/1")
    clock.t += 3600                                    # within TTL: robots reused
    c.get("https://slow.example/2")
    assert sum(1 for u, _ in sess.calls if u == robots) == 1
    clock.t += 24 * 3600                               # expired: re-fetched (new rules apply)
    with pytest.raises(mh.RobotsDisallowed):
        c.get("https://slow.example/3")
    assert sum(1 for u, _ in sess.calls if u == robots) == 2
    # a fresh process within the TTL re-uses the on-disk copy
    c2, sess2, _ = make_client(base_cfg, {}, clock)
    with pytest.raises(mh.RobotsDisallowed):
        c2.get("https://slow.example/3")
    assert sess2.calls == []


def test_safe_headers_filters_sensitive():
    h = {"Content-Type": "text/csv", "Set-Cookie": "a=1", "set-cookie2": "b", "Authorization": "x",
         "WWW-Authenticate": "Basic", "Cookie": "c"}
    assert mh.safe_headers(h) == {"Content-Type": "text/csv"}


# ------------------------------------------------------------------ fix round 2
def test_corrupt_cache_meta_is_a_miss_with_warning(base_cfg):
    url = "https://slow.example/c"
    c, sess, _ = make_client(base_cfg, {"https://slow.example/robots.txt": ROBOTS_ALLOW, url: FakeResp(200, b"v2")})
    c._store(mh.Response(url=url, status_code=200, headers={}, content=b"v1", fetched_at=1.0))
    body_p, meta_p = c._cache_paths(url)
    meta_p.write_text("{truncated")
    with pytest.warns(RuntimeWarning, match=str(meta_p.name)):
        assert c.cached(url) is None
    with pytest.warns(RuntimeWarning):
        assert c.get(url).content == b"v2"
    assert c.cached(url).content == b"v2"             # repaired by the new response


def test_https_to_http_redirect_drops_auth(base_cfg):
    a, b = "https://slow.example/s", "http://slow.example/s"
    c, sess, _ = make_client(base_cfg, {
        "https://slow.example/robots.txt": ROBOTS_ALLOW, "http://slow.example/robots.txt": ROBOTS_ALLOW,
        a: FakeResp(302, b"", {"Location": b}), b: FakeResp(200, b"plain")})
    assert c.get(a, headers={"Authorization": "Token SECRET"}).content == b"plain"
    hdr_b = [h for u, h in sess.calls if u == b][0]
    assert "Authorization" not in hdr_b
    assert [h for u, h in sess.calls if u == a][0]["Authorization"] == "Token SECRET"


def test_throttle_verify_all(base_cfg):
    c, _, _ = make_client(base_cfg, {})
    c.throttle.verify_all()                           # no files: fine
    (c.cache_dir / "_throttle" / "x.example.json").write_text("nope")
    with pytest.raises(mh.ThrottleStateError):
        c.throttle.verify_all()
