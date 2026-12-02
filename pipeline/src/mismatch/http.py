"""The only module in the pipeline allowed to make network requests.

Features (spec section 2):

* **Per-host throttle** shared across processes. Request timestamps per host live in a
  small JSON file guarded by a file lock, so two scripts running at once still respect
  the minimum interval and the rolling-window limits (CourtListener: 5/min, 50/h, 125/day
  by default; Charlotin: at least 5 s between requests). Values come from config.
* **Maintenance blackout**: a host policy may list weekly windows (CourtListener:
  Thursday 21:00-23:59 America/Los_Angeles) during which no live request is made;
  :class:`QuotaExceeded` is raised instead, so batch jobs stop cleanly.
* **robots.txt** is fetched per host (through the same throttle and cache), re-fetched when
  the cached copy is older than ``http.robots_ttl_hours`` (default 24), and checked before
  every request. A ``Crawl-delay`` larger than the configured interval wins.
* **Retries** with exponential backoff on 429 / 5xx / connection errors; ``Retry-After``
  is honoured. On hosts with rolling-window limits (e.g. CourtListener) a 429 means the
  server-side quota is used up, so it raises :class:`QuotaExceeded` at once (no retry).
* **Redirects** are followed manually (``allow_redirects=False``), each hop going through
  ``_get`` so robots.txt and the throttle apply per host; at most ``http.max_redirects``
  hops; auth headers are only forwarded to the same host.
* **On-disk cache**: final 2xx and non-retryable 4xx responses are stored, keyed by
  method + URL (auth headers are never part of the key or stored). Auth/timeout failures
  (401, 403, 407, 408) and retryable statuses are never cached, so fixing a token works.
  A cached URL is never fetched again unless ``refresh=True``.
* **Budgets**: an optional per-host budget and an optional global budget (all hosts
  together, e.g. script 03's ``--max-requests``) raise :class:`BudgetExceeded` before any
  live attempt that would go over it.

Secrets: tokens are passed in by callers (read from env) and are never written to disk.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import json
import os
import tempfile
import time
import urllib.robotparser
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import requests
from filelock import FileLock

from .config import resolve

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
#: Statuses that are never written to the cache: retryable ones, plus auth/timeout
#: failures that a later run (e.g. with a fixed token) should retry (D-029e).
NO_CACHE_STATUS = RETRYABLE_STATUS | {401, 403, 407, 408}
REDIRECT_STATUS = {301, 302, 303, 307, 308}
# Headers that must never be persisted (cache, meta.json, logs).
_SENSITIVE_HEADERS = {"authorization", "cookie", "set-cookie", "proxy-authorization",
                      "proxy-authenticate", "www-authenticate", "set-cookie2"}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def safe_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Copy of ``headers`` without sensitive ones (cookies, auth). Use before persisting."""
    return {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE_HEADERS}


class HttpError(RuntimeError):
    """Base error for http.py."""


class RobotsDisallowed(HttpError):
    """robots.txt forbids fetching this URL for our User-Agent."""


class QuotaExceeded(HttpError):
    """A rolling-window limit would require waiting longer than ``max_wait_seconds``."""


class BudgetExceeded(HttpError):
    """The caller-specified request budget (per host or global) is used up."""


class ThrottleStateError(HttpError):
    """The on-disk throttle state file cannot be read (never silently reset)."""


def _hhmm(value: str) -> tuple[int, int]:
    h, m = str(value).strip().split(":")
    hh, mm = int(h), int(m)
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(value)
    return hh, mm


@dataclass(frozen=True)
class BlackoutWindow:
    """A weekly window (local time, both ends inclusive to the minute) with no live requests.

    Config form: ``{weekday: Thursday, start: "21:00", end: "23:59", timezone: America/Los_Angeles}``.
    ``end`` "23:59" covers 23:59:00-23:59:59. Windows that cross midnight are not supported
    (list two windows instead).
    """

    weekday: int
    start: tuple[int, int]
    end: tuple[int, int]
    timezone: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BlackoutWindow":
        try:
            wd = _WEEKDAYS.index(str(d["weekday"]).strip().lower())
            start, end = _hhmm(d["start"]), _hhmm(d["end"])
            tz = str(d.get("timezone", "UTC"))
            ZoneInfo(tz)
        except Exception as exc:
            raise HttpError(f"invalid http blackout window {dict(d)!r}: expected weekday (e.g. Thursday), "
                            f"start/end as HH:MM and an IANA timezone ({exc})") from exc
        if end < start:
            raise HttpError(f"blackout window {dict(d)!r} ends before it starts; split it at midnight.")
        return cls(wd, start, end, tz)

    def contains(self, epoch: float) -> bool:
        local = dt.datetime.fromtimestamp(epoch, ZoneInfo(self.timezone))
        return local.weekday() == self.weekday and self.start <= (local.hour, local.minute) <= self.end

    def describe(self) -> str:
        return (f"{_WEEKDAYS[self.weekday].capitalize()} {self.start[0]:02d}:{self.start[1]:02d}-"
                f"{self.end[0]:02d}:{self.end[1]:02d} {self.timezone}")


@dataclass
class HostPolicy:
    """Throttle settings for one host."""

    min_interval_seconds: float = 5.0
    max_per_minute: int | None = None
    max_per_hour: int | None = None
    max_per_day: int | None = None
    blackout: tuple[BlackoutWindow, ...] = ()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "HostPolicy":
        d = d or {}
        bo = d.get("blackout") or []
        if isinstance(bo, Mapping):
            bo = [bo]
        return cls(
            min_interval_seconds=float(d.get("min_interval_seconds", 5.0)),
            max_per_minute=d.get("max_per_minute"),
            max_per_hour=d.get("max_per_hour"),
            max_per_day=d.get("max_per_day"),
            blackout=tuple(BlackoutWindow.from_dict(w) for w in bo),
        )

    def blackout_at(self, epoch: float) -> BlackoutWindow | None:
        """The blackout window containing ``epoch``, or None."""
        for w in self.blackout:
            if w.contains(epoch):
                return w
        return None

    def windows(self) -> list[tuple[float, int]]:
        """(window_seconds, max_requests) pairs that are set."""
        out = []
        for secs, lim in ((60, self.max_per_minute), (3600, self.max_per_hour), (86400, self.max_per_day)):
            if lim:
                out.append((float(secs), int(lim)))
        return out


@dataclass
class Response:
    """Minimal response object returned by :class:`HttpClient` (live or cached)."""

    url: str
    status_code: int
    headers: dict[str, str]
    content: bytes
    from_cache: bool = False
    fetched_at: float = 0.0
    final_url: str | None = None

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    @property
    def text(self) -> str:
        ctype = self.headers.get("Content-Type", self.headers.get("content-type", ""))
        enc = "utf-8"
        if "charset=" in ctype:
            enc = ctype.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        return self.content.decode(enc, errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


def compute_wait(
    now: float, timestamps: list[float], policy: HostPolicy, extra_min_interval: float = 0.0
) -> float:
    """Seconds to wait before the next request is allowed (pure function, unit-tested).

    ``timestamps`` are past request times (epoch seconds) for this host.
    """
    wait = 0.0
    interval = max(policy.min_interval_seconds, extra_min_interval)
    if timestamps:
        wait = max(wait, timestamps[-1] + interval - now)
    for window, limit in policy.windows():
        recent = sorted(t for t in timestamps if t > now - window)
        if len(recent) >= limit:
            # Wait until enough old requests fall out of the window.
            oldest_needed = recent[len(recent) - limit]
            wait = max(wait, oldest_needed + window - now)
    return max(0.0, wait)


class _Throttle:
    """Cross-process per-host throttle backed by a JSON timestamp file + file lock."""

    def __init__(self, state_dir: Path, max_wait_seconds: float, sleep: Callable[[float], None], clock: Callable[[], float]):
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.max_wait = max_wait_seconds
        self.sleep = sleep
        self.clock = clock

    def _paths(self, host: str) -> tuple[Path, Path]:
        safe = host.replace(":", "_")
        return self.state_dir / f"{safe}.json", self.state_dir / f"{safe}.lock"

    @staticmethod
    def _read_state(state_path: Path, host: str) -> list[float]:
        if not state_path.exists():
            return []
        try:
            return [float(t) for t in json.loads(state_path.read_text())]
        except Exception as exc:
            raise ThrottleStateError(
                f"Cannot read the throttle state file {state_path} ({type(exc).__name__}: {exc}). "
                f"It records recent request times so rate limits hold across runs; it is not reset "
                f"automatically. If no other script is running, inspect it, then delete it to start "
                f"over (rate-limit history for {host} is then lost; wait a day before a big "
                f"CourtListener batch)."
            ) from exc

    def verify_all(self) -> None:
        """Raise ThrottleStateError if any host's state file is unreadable (call before a batch)."""
        for p in sorted(self.state_dir.glob("*.json")):
            self._read_state(p, p.stem)

    def acquire(self, host: str, policy: HostPolicy, extra_min_interval: float = 0.0) -> None:
        """Block until a request to ``host`` is allowed, then record it."""
        state_path, lock_path = self._paths(host)
        with FileLock(str(lock_path)):
            ts = self._read_state(state_path, host)
            now = self.clock()
            wait = compute_wait(now, ts, policy, extra_min_interval)
            if wait > self.max_wait:
                raise QuotaExceeded(
                    f"Rate limit for {host} needs a wait of {wait:.0f}s (> max {self.max_wait:.0f}s). "
                    f"Stopping cleanly; re-run later and cached work will be skipped."
                )
            if wait > 0:
                self.sleep(wait)
            now = self.clock()
            ts = [t for t in ts if t > now - 86400] + [now]
            _atomic_write_text(state_path, json.dumps(ts))


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same directory + os.replace (no torn files)."""
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class HttpClient:
    """Throttled, cached, robots-aware HTTP GET client.

    Parameters
    ----------
    cfg: the full project config dict (uses ``cfg['http']``).
    session: optional ``requests.Session`` (tests inject a fake).
    max_requests: optional global budget of live network attempts (all hosts together,
        retries, robots.txt and redirect hops included); see :meth:`set_total_budget`.
    """

    def __init__(
        self,
        cfg: Mapping[str, Any],
        session: requests.Session | None = None,
        cache_dir: Path | str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        max_retries: int | None = None,
        timeout: float | None = None,
        max_requests: int | None = None,
    ):
        http_cfg = dict(cfg.get("http", {}))
        # The contact email comes from the environment (CONTACT_EMAIL in .env), so no
        # personal address is stored in the repository.
        self.user_agent: str = os.path.expandvars(http_cfg.get("user_agent") or "")
        if "@" not in self.user_agent:
            raise HttpError("config http.user_agent must include a contact email: set CONTACT_EMAIL in .env "
                            "(the user-agent template uses ${CONTACT_EMAIL}).")
        self.cache_dir = resolve(cache_dir or http_cfg.get("cache_dir", "data/cache/http"))
        (self.cache_dir / "responses").mkdir(parents=True, exist_ok=True)
        self.hosts: dict[str, HostPolicy] = {
            h: HostPolicy.from_dict(p) for h, p in (http_cfg.get("hosts") or {}).items()
        }
        self.default_policy = HostPolicy.from_dict(http_cfg.get("default_host") or {"min_interval_seconds": 5})
        self.max_retries = int(max_retries if max_retries is not None else http_cfg.get("max_retries", 4))
        self.backoff_base = float(http_cfg.get("backoff_base_seconds", 5))
        self.timeout = float(timeout if timeout is not None else http_cfg.get("timeout_seconds", 60))
        self.respect_robots = bool(http_cfg.get("respect_robots", True))
        self.robots_ttl = float(http_cfg.get("robots_ttl_hours", 24)) * 3600.0
        self.max_redirects = int(http_cfg.get("max_redirects", 5))
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self.throttle = _Throttle(
            self.cache_dir / "_throttle", float(http_cfg.get("max_wait_seconds", 900)), sleep, clock
        )
        # host -> (parser or None, time loaded)
        self._robots: dict[str, tuple[urllib.robotparser.RobotFileParser | None, float]] = {}
        self._crawl_delay: dict[str, float] = {}
        self.budgets: dict[str, int] = {}
        self.total_budget: int | None = max_requests
        self.network_requests: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def policy_for(self, host: str) -> HostPolicy:
        return self.hosts.get(host, self.default_policy)

    def set_budget(self, host: str, max_requests: int) -> None:
        """Cap live network requests to ``host`` made by this client instance."""
        self.budgets[host] = max_requests

    def set_total_budget(self, max_requests: int | None) -> None:
        """Cap live network attempts to all hosts together (None = no cap)."""
        self.total_budget = max_requests

    @property
    def total_requests(self) -> int:
        """Live network attempts made by this client so far (all hosts)."""
        return sum(self.network_requests.values())

    @staticmethod
    def cache_key(url: str, method: str = "GET") -> str:
        return hashlib.sha256(f"{method.upper()} {url}".encode()).hexdigest()

    def _cache_paths(self, url: str) -> tuple[Path, Path]:
        k = self.cache_key(url)
        d = self.cache_dir / "responses" / k[:2]
        return d / f"{k}.body", d / f"{k}.json"

    def cached(self, url: str) -> Response | None:
        """Return the cached response for ``url`` or None.

        Entries with a never-cache status (e.g. a 401 stored by an older version) are
        ignored, so they are fetched again.
        """
        body_p, meta_p = self._cache_paths(url)
        if not (body_p.exists() and meta_p.exists()):
            return None
        try:
            meta = json.loads(meta_p.read_text())
            status = int(meta["status_code"])
        except Exception as exc:
            warnings.warn(f"Ignoring corrupt HTTP cache entry {meta_p} ({type(exc).__name__}: {exc}); "
                          f"{url} will be fetched again.", RuntimeWarning, stacklevel=2)
            return None
        if status in NO_CACHE_STATUS:
            return None
        return Response(
            url=url,
            status_code=meta["status_code"],
            headers=meta.get("headers", {}),
            content=body_p.read_bytes(),
            from_cache=True,
            fetched_at=meta.get("fetched_at", 0.0),
            final_url=meta.get("final_url"),
        )

    def _store(self, resp: Response) -> None:
        body_p, meta_p = self._cache_paths(resp.url)
        body_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = body_p.with_suffix(".body.tmp")
        tmp.write_bytes(resp.content)
        tmp.replace(body_p)
        _atomic_write_text(meta_p, json.dumps(
            {
                "url": resp.url,
                "final_url": resp.final_url,
                "status_code": resp.status_code,
                "headers": safe_headers(resp.headers),
                "fetched_at": resp.fetched_at,
                "bytes": len(resp.content),
                "sha256": hashlib.sha256(resp.content).hexdigest(),
            },
            indent=1,
        ))

    # ------------------------------------------------------------------ robots
    def robots_for(self, scheme: str, host: str) -> urllib.robotparser.RobotFileParser | None:
        """Fetch, cache and parse robots.txt for host. None means 'no robots.txt'.

        The parsed copy is reused while it is younger than ``http.robots_ttl_hours``
        (measured from when it was fetched, also across runs via the on-disk cache).
        """
        now = self.clock()
        if host in self._robots and now - self._robots[host][1] < self.robots_ttl:
            return self._robots[host][0]
        url = f"{scheme}://{host}/robots.txt"
        hit = self.cached(url)
        stale = hit is None or (now - float(hit.fetched_at or 0.0)) >= self.robots_ttl
        resp = self._get(url, check_robots=False, refresh=stale)
        rp: urllib.robotparser.RobotFileParser | None
        if resp.status_code in (401, 403):
            rp = urllib.robotparser.RobotFileParser()
            rp.disallow_all = True
        elif 400 <= resp.status_code < 500:
            rp = None  # absent: everything allowed
        elif resp.ok:
            rp = urllib.robotparser.RobotFileParser()
            rp.parse(resp.text.splitlines())
            delay = rp.crawl_delay(self.user_agent) or rp.crawl_delay("*")
            if delay:
                self._crawl_delay[host] = float(delay)
        else:
            # 5xx after retries: be conservative and refuse.
            rp = urllib.robotparser.RobotFileParser()
            rp.disallow_all = True
        self._robots[host] = (rp, float(resp.fetched_at or now) if resp.from_cache else now)
        return rp

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        rp = self.robots_for(parts.scheme, parts.netloc)
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    # ------------------------------------------------------------------ main API
    def get(
        self,
        url: str,
        headers: Mapping[str, str] | None = None,
        refresh: bool = False,
        check_robots: bool | None = None,
        cache: bool = True,
    ) -> Response:
        """GET ``url`` through cache, blackout check, robots check, throttle and retries."""
        return self._get(url, headers=headers, refresh=refresh,
                         check_robots=self.respect_robots if check_robots is None else check_robots,
                         cache=cache)

    def check_blackout(self, host: str) -> None:
        """Raise QuotaExceeded if ``host`` is inside a configured maintenance blackout now."""
        w = self.policy_for(host).blackout_at(self.clock())
        if w is not None:
            raise QuotaExceeded(
                f"{host} is in its scheduled maintenance window ({w.describe()}); no requests are made "
                f"then. Stopping cleanly; re-run after the window and cached work will be skipped."
            )

    def _check_budget(self, host: str) -> None:
        used = self.network_requests.get(host, 0)
        if host in self.budgets and used >= self.budgets[host]:
            raise BudgetExceeded(f"request budget for {host} ({self.budgets[host]}) used up")
        if self.total_budget is not None and self.total_requests >= self.total_budget:
            raise BudgetExceeded(f"global request budget ({self.total_budget} live requests, all hosts) used up")

    def _get(
        self,
        url: str,
        headers: Mapping[str, str] | None = None,
        refresh: bool = False,
        check_robots: bool = True,
        cache: bool = True,
        _hops: int = 0,
    ) -> Response:
        if cache and not refresh:
            hit = self.cached(url)
            if hit is not None:
                return hit
        parts = urlsplit(url)
        host = parts.netloc
        self.check_blackout(host)
        if check_robots and not self.allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")
        policy = self.policy_for(host)
        hdrs = {"User-Agent": self.user_agent}
        if headers:
            hdrs.update(headers)

        attempt = 0
        while True:
            self._check_budget(host)
            self.check_blackout(host)
            self.throttle.acquire(host, policy, self._crawl_delay.get(host, 0.0))
            self.check_blackout(host)          # the throttle wait may have run into the window
            self.network_requests[host] = self.network_requests.get(host, 0) + 1
            status: int | None = None
            r = None
            try:
                r = self.session.get(url, headers=hdrs, timeout=self.timeout, allow_redirects=False)
                status = r.status_code
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise HttpError(f"GET {url} failed after {attempt + 1} attempts: {exc}") from exc
            if status == 429 and policy.windows():
                raise QuotaExceeded(
                    f"{host} answered HTTP 429 (Too Many Requests): its server-side quota is used up. "
                    f"Stopping cleanly; re-run later (check /api-usage/ for CourtListener)."
                )
            if status is not None and status not in RETRYABLE_STATUS:
                break
            if attempt >= self.max_retries:
                break
            delay = self.backoff_base * (2 ** attempt)
            if r is not None:
                ra = r.headers.get("Retry-After")
                if ra:
                    delay = max(delay, _parse_retry_after(ra, self.clock()))
            self.sleep(delay)
            attempt += 1

        assert r is not None
        location = r.headers.get("Location") or r.headers.get("location")
        if r.status_code in REDIRECT_STATUS and location:
            if _hops >= self.max_redirects:
                raise HttpError(f"GET {url}: more than {self.max_redirects} redirects; giving up.")
            nxt = urljoin(url, location)
            np_ = urlsplit(nxt)
            downgrade = parts.scheme == "https" and np_.scheme != "https"
            same_host = np_.netloc == host and not downgrade   # https->http counts as a host change
            fwd = dict(headers or {}) if same_host else {
                k: v for k, v in (headers or {}).items() if k.lower() not in _SENSITIVE_HEADERS}
            # Each hop is its own cached, throttled, robots-checked request.
            target = self._get(nxt, headers=fwd, refresh=refresh, check_robots=check_robots,
                               cache=cache, _hops=_hops + 1)
            resp = Response(url=url, status_code=target.status_code, headers=dict(target.headers),
                            content=target.content, from_cache=False,
                            fetched_at=target.fetched_at or self.clock(),
                            final_url=target.final_url or nxt)
        else:
            resp = Response(
                url=url,
                status_code=r.status_code,
                headers=dict(r.headers),
                content=r.content,
                from_cache=False,
                fetched_at=self.clock(),
                final_url=url,
            )
        if cache and resp.status_code not in NO_CACHE_STATUS and resp.status_code not in REDIRECT_STATUS:
            self._store(resp)
        return resp


def _parse_retry_after(value: str, now: float) -> float:
    try:
        return float(value)
    except ValueError:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - now) if dt else 0.0


# ---------------------------------------------------------------------- CourtListener
COURTLISTENER_BASE = "https://www.courtlistener.com/api/rest/v4/"


def courtlistener_usage(client: HttpClient, token: str) -> dict[str, Any]:
    """Return CourtListener's ``/api-usage/`` JSON (never cached; token not stored).

    Call this before any batch and stop if the remaining quota is near zero.
    """
    resp = client.get(COURTLISTENER_BASE + "api-usage/", headers={"Authorization": f"Token {token}"}, cache=False)
    if not resp.ok:
        raise HttpError(f"CourtListener api-usage returned HTTP {resp.status_code}")
    return resp.json()
