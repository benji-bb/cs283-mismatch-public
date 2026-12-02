"""Provider-agnostic LLM client, call logging, cost accounting and the spend guard.

Spec section 7.1; decisions D-005 (Anthropic, $30 budget), D-009 (no temperature,
thinking off via ``between_tools`` on Sonnet 5.5, structured outputs instead of forced
tool use or prefill), D-018 (prompt caching, Batch API for the full run).

Layers, from the bottom up:

* :class:`LLMRequest` / :class:`LLMResponse`: plain data, independent of any provider.
* :class:`LLMClient` and its implementations:
  - :class:`AnthropicClient`: the Anthropic Python SDK (``messages.create`` with
    ``output_config.format`` structured outputs; ``messages.batches.*`` for batches).
    A gateway that speaks the Anthropic Messages API can be used by setting
    ``llm.base_url``. (An OpenAI-compatible client was removed in fix round 1: it would
    have been a second network exception not covered by D-025, and its package is not
    installed or approved.)
  - :class:`MockClient`: canned or scripted responses for tests and dry runs. Never
    touches the network. :class:`ErrorMockClient` adds scripted API errors and
    stop-reason variants (``max_tokens``, ``refusal``).
* :class:`CallLogger`: appends every call to ``llm_runs/<run_id>/calls.jsonl`` (request
  without secrets, response, model, token usage, latency, prompt hash) and lets the
  caller reuse a logged response instead of re-sending an identical request.
* Cost: :func:`compute_cost` from config prices; :class:`SpendLedger` for
  ``results/llm_spend.csv`` (one row per paid call, written as soon as the call returns);
  :class:`BudgetGuard` stops a run before it can exceed either the approved per-run
  amount (``--approve-cost``) or the project budget in config. Prior spend is the larger
  of the ledger total and the sum of ``cost_usd`` over every ``llm_runs/*/calls.jsonl``;
  submitted-but-uncollected batches count at their worst-case estimate.
* API errors: authentication, permission, credit and billing errors are re-raised at
  once (:class:`FatalAPIError`); after ``llm.max_consecutive_api_errors`` other API
  errors in a row the run stops (:class:`TooManyAPIErrors`).

Network note: the Anthropic SDK makes its own HTTPS requests (it does not go through
``mismatch.http``, which is a GET-only scraper client with robots.txt rules). This is
the single, documented exception; every LLM call is still logged and never repeated.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .schemas import LLM_SPEND_COLUMNS

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Base class for LLM-stage errors."""


class BudgetExceeded(LLMError):
    """Raised before a call that could push spend past the approved amount or budget."""


class CostNotApproved(LLMError):
    """Raised when a paid step is attempted without an explicit ``--approve-cost``."""


class RealCallForbidden(LLMError):
    """Raised when a real client is used where only mock calls are allowed."""


class FatalAPIError(LLMError):
    """Authentication, permission, credit or billing error: retrying cannot help. Re-raised."""


class TooManyAPIErrors(LLMError):
    """Raised after ``max_consecutive_api_errors`` API errors in a row (outage, bad request shape)."""


_FATAL_STATUS = {401, 402, 403}
_FATAL_TYPE_NAMES = {"AuthenticationError", "PermissionDeniedError"}
_FATAL_ERROR_TYPES = {"authentication_error", "permission_error", "billing_error"}
_FATAL_PHRASES = ("credit balance", "billing", "insufficient credit", "insufficient_quota", "payment required")


def is_fatal_api_error(exc_or_text: Any) -> bool:
    """True for errors where retrying cannot help: auth (401), permission (403), payment (402),
    billing or credit messages. Works on SDK exceptions (``status_code`` attribute, class
    name) and on error strings (batch result error types)."""
    if isinstance(exc_or_text, BaseException):
        if type(exc_or_text).__name__ in _FATAL_TYPE_NAMES:
            return True
        if getattr(exc_or_text, "status_code", None) in _FATAL_STATUS:
            return True
        etype = getattr(exc_or_text, "error_type", None)
        if etype in _FATAL_ERROR_TYPES:
            return True
        text = str(exc_or_text)
    else:
        text = str(exc_or_text or "")
    low = text.lower()
    return any(t in low for t in _FATAL_ERROR_TYPES) or any(p in low for p in _FATAL_PHRASES)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON (sorted keys, no spaces) used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class LLMRequest:
    """One provider-independent labelling request.

    ``system_blocks`` is a list of ``{"text": str, "cache": bool}``; blocks marked
    ``cache`` get a prompt-caching breakpoint (Anthropic ``cache_control``).
    """

    custom_id: str
    model: str
    system_blocks: list[dict[str, Any]]
    user_text: str
    output_schema: dict[str, Any]
    max_tokens: int
    thinking: dict[str, Any] | None = None
    effort: str | None = None
    temperature: float | None = None
    prompt_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        """Everything that determines the model's answer (used for the request hash)."""
        return {
            "model": self.model,
            "system_blocks": self.system_blocks,
            "user_text": self.user_text,
            "output_schema": self.output_schema,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
            "effort": self.effort,
            "temperature": self.temperature,
        }

    def sha256(self) -> str:
        """Hash of the request content; identical hash = identical request."""
        return sha256_text(canonical_json(self.payload()))

    def approx_input_chars(self) -> int:
        return sum(len(b["text"]) for b in self.system_blocks) + len(self.user_text)


@dataclass
class Usage:
    """Token usage of one call. ``input_tokens`` excludes cache reads and writes
    (Anthropic semantics: uncached input only)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
            self.cache_creation_input_tokens + other.cache_creation_input_tokens,
        )


@dataclass
class LLMResponse:
    """Provider-independent response."""

    custom_id: str
    text: str
    stop_reason: str | None
    usage: Usage
    model: str
    request_id: str | None = None
    latency_s: float = 0.0
    error: str | None = None
    batch: bool = False
    raw: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


class LLMClient(ABC):
    """Interface every provider implements."""

    provider: str = "abstract"
    is_mock: bool = False

    @abstractmethod
    def complete(self, req: LLMRequest) -> LLMResponse:
        """Send one request synchronously."""

    # Batch interface (optional). Results are keyed by ``custom_id``.
    supports_batch: bool = False

    def submit_batch(self, reqs: Sequence[LLMRequest]) -> str:
        raise NotImplementedError(f"{self.provider} client does not support batches")

    def poll_batch(self, batch_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def batch_results(self, batch_id: str) -> dict[str, LLMResponse]:
        raise NotImplementedError


def thinking_for_model(cfg_llm: Mapping[str, Any], model: str) -> dict[str, Any] | None:
    """Thinking setting for ``model`` (D-009).

    ``llm.thinking_by_model`` maps a model ID to the exact ``thinking`` object. Sonnet 5.5
    turns thinking off with ``{"type": "between_tools"}`` (accepted only on that model);
    Haiku 5.5 accepts ``{"type": "disabled"}`` at effort high or below. Unknown models get
    no ``thinking`` field (provider default).
    """
    by_model = cfg_llm.get("thinking_by_model") or {}
    if model in by_model:
        val = by_model[model]
        return dict(val) if val else None
    legacy = cfg_llm.get("thinking")
    if legacy == "between_tools" and model.startswith("claude-sonnet-5-5"):
        return {"type": "between_tools"}
    return None


class AnthropicClient(LLMClient):
    """Anthropic Messages API via the official Python SDK.

    Request shape (verified against the bundled Claude API reference and the installed
    SDK ``anthropic`` 2.10.0, whose ``Messages.create`` accepts ``output_config`` and
    ``thinking``; ``ThinkingConfigBetweenToolsParam`` exists in ``anthropic.types``):

    * ``system``: list of text blocks; the frozen instructions+rulebook block carries
      ``cache_control: {"type": "ephemeral"}`` (5-minute TTL).
    * ``messages``: one user turn (no assistant prefill: 400 on these models).
    * ``output_config``: ``{"format": {"type": "json_schema", "schema": ...},
      "effort": ...}`` (structured outputs; forced ``tool_choice`` is a 400 on Sonnet 5.5).
    * ``thinking``: from :func:`thinking_for_model`.
    * ``temperature``: omitted unless configured (non-default values 400 on 5.5 models).

    The API key is read from the environment variable named in config only when the
    first real request is made; constructing the client makes no network call.
    """

    provider = "anthropic"
    supports_batch = True

    def __init__(
        self,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str | None = None,
        timeout_s: float = 300.0,
        max_retries: int = 2,
        sdk_client: Any = None,
    ) -> None:
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._sdk = sdk_client  # injected in tests

    # -- SDK construction -------------------------------------------------
    def sdk(self) -> Any:
        if self._sdk is None:
            import anthropic  # local import so tests without the SDK still import this module

            key = os.environ.get(self.api_key_env)
            if not key:
                raise LLMError(
                    f"Environment variable {self.api_key_env} is not set. Add it to .env "
                    f"(see .env.example). The value is never printed or stored."
                )
            kwargs: dict[str, Any] = {
                "api_key": key,
                "timeout": self.timeout_s,
                "max_retries": self.max_retries,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._sdk = anthropic.Anthropic(**kwargs)
        return self._sdk

    # -- request building -------------------------------------------------
    @staticmethod
    def build_params(req: LLMRequest) -> dict[str, Any]:
        """Keyword arguments for ``client.messages.create`` (also used inside batches)."""
        system = []
        for b in req.system_blocks:
            block: dict[str, Any] = {"type": "text", "text": b["text"]}
            if b.get("cache"):
                block["cache_control"] = {"type": "ephemeral"}
            system.append(block)
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": req.output_schema}
        }
        if req.effort:
            output_config["effort"] = req.effort
        params: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": req.user_text}],
            "output_config": output_config,
        }
        if req.thinking:
            params["thinking"] = dict(req.thinking)
        if req.temperature is not None:
            params["temperature"] = req.temperature
        return params

    @staticmethod
    def _parse_message(custom_id: str, msg: Any, latency: float, batch: bool) -> LLMResponse:
        text_parts = [getattr(b, "text", "") for b in msg.content if getattr(b, "type", None) == "text"]
        u = msg.usage
        usage = Usage(
            input_tokens=int(getattr(u, "input_tokens", 0) or 0),
            output_tokens=int(getattr(u, "output_tokens", 0) or 0),
            cache_read_input_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
            cache_creation_input_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
        )
        raw = msg.to_dict() if hasattr(msg, "to_dict") else None
        return LLMResponse(
            custom_id=custom_id,
            text="".join(text_parts),
            stop_reason=getattr(msg, "stop_reason", None),
            usage=usage,
            model=getattr(msg, "model", ""),
            request_id=getattr(msg, "_request_id", None) or getattr(msg, "id", None),
            latency_s=latency,
            batch=batch,
            raw=raw,
        )

    def complete(self, req: LLMRequest) -> LLMResponse:
        t0 = time.monotonic()
        msg = self.sdk().messages.create(**self.build_params(req))
        return self._parse_message(req.custom_id, msg, time.monotonic() - t0, batch=False)

    # -- batches ----------------------------------------------------------
    def submit_batch(self, reqs: Sequence[LLMRequest]) -> str:
        batch = self.sdk().messages.batches.create(
            requests=[{"custom_id": r.custom_id, "params": self.build_params(r)} for r in reqs]
        )
        return batch.id

    def poll_batch(self, batch_id: str) -> dict[str, Any]:
        b = self.sdk().messages.batches.retrieve(batch_id)
        rc = b.request_counts
        return {
            "id": b.id,
            "processing_status": b.processing_status,
            "request_counts": {
                k: int(getattr(rc, k, 0) or 0)
                for k in ("processing", "succeeded", "errored", "canceled", "expired")
            },
        }

    def batch_results(self, batch_id: str) -> dict[str, LLMResponse]:
        out: dict[str, LLMResponse] = {}
        for item in self.sdk().messages.batches.results(batch_id):
            r = item.result
            if r.type == "succeeded":
                out[item.custom_id] = self._parse_message(item.custom_id, r.message, 0.0, batch=True)
            else:
                err = getattr(getattr(r, "error", None), "type", None) or r.type
                out[item.custom_id] = LLMResponse(
                    custom_id=item.custom_id, text="", stop_reason=None, usage=Usage(),
                    model="", error=f"batch_{r.type}:{err}", batch=True,
                )
        return out


#: A scripted mock reply: a dict (serialised to JSON), a raw string (e.g. invalid JSON),
#: an :class:`LLMResponse`, a :class:`MockStop` (stop-reason variant) or an exception
#: instance (raised from ``complete``, like an SDK error).
MockReply = Any


@dataclass
class MockStop:
    """A scripted reply that ends with a non-standard stop reason (``max_tokens``, ``refusal``)."""

    stop_reason: str
    text: str = ""


class MockAPIError(Exception):
    """Stand-in for an SDK error in tests: ``status_code`` and ``error_type`` mimic the API."""

    def __init__(self, message: str, status_code: int | None = None, error_type: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class MockClient(LLMClient):
    """Offline client returning canned or scripted responses.

    ``script`` maps a key to a list of replies consumed in order; the key is matched
    against ``req.metadata["decision_id"]`` first, then ``req.custom_id``. When a key has
    no (remaining) scripted reply, ``default`` is used: a callable ``(req) -> reply`` or a
    fixed reply. Usage figures are synthetic (characters / 4) so cost code is exercised.
    """

    provider = "mock"
    is_mock = True
    supports_batch = True

    def __init__(self, script: Mapping[str, Sequence[MockReply]] | None = None,
                 default: MockReply | Callable[[LLMRequest], MockReply] | None = None) -> None:
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.default = default
        self.calls: list[LLMRequest] = []
        self._batches: dict[str, list[LLMRequest]] = {}

    def _reply_for(self, req: LLMRequest) -> MockReply:
        for key in (req.metadata.get("decision_id"), req.custom_id):
            if key is not None and self.script.get(key):
                return self.script[key].pop(0)
        if callable(self.default):
            return self.default(req)
        if self.default is not None:
            return self.default
        raise LLMError(f"MockClient has no reply for {req.custom_id}")

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)
        reply = self._reply_for(req)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        stop = "end_turn"
        if isinstance(reply, MockStop):
            stop, reply = reply.stop_reason, reply.text
        text = reply if isinstance(reply, str) else json.dumps(reply)
        cached = sum(len(b["text"]) for b in req.system_blocks if b.get("cache")) // 4
        return LLMResponse(
            custom_id=req.custom_id,
            text=text,
            stop_reason=stop,
            usage=Usage(input_tokens=len(req.user_text) // 4, output_tokens=max(1, len(text) // 4),
                        cache_read_input_tokens=cached),
            model=req.model,
            request_id=f"mock-{len(self.calls)}",
        )

    def submit_batch(self, reqs: Sequence[LLMRequest]) -> str:
        bid = f"mockbatch_{len(self._batches) + 1}"
        self._batches[bid] = list(reqs)
        return bid

    def poll_batch(self, batch_id: str) -> dict[str, Any]:
        n = len(self._batches[batch_id])
        return {"id": batch_id, "processing_status": "ended",
                "request_counts": {"processing": 0, "succeeded": n, "errored": 0, "canceled": 0, "expired": 0}}

    def batch_results(self, batch_id: str) -> dict[str, LLMResponse]:
        out = {}
        for r in self._batches[batch_id]:
            try:
                resp = self.complete(r)
            except Exception as exc:  # a scripted error becomes an errored batch item
                etype = getattr(exc, "error_type", None) or type(exc).__name__
                resp = LLMResponse(custom_id=r.custom_id, text="", stop_reason=None, usage=Usage(),
                                   model="", error=f"batch_errored:{etype}")
            resp.batch = True
            out[r.custom_id] = resp
        return out


class ErrorMockClient(MockClient):
    """MockClient for failure paths. ``errors`` maps a decision ID (or custom ID) to a list of
    failures consumed before the normal script/default replies. A failure is an exception
    instance (raised as an API error), ``"max_tokens"`` or ``"refusal"`` (a response with
    that stop reason and truncated / empty text). Never touches the network."""

    def __init__(self, errors: Mapping[str, Sequence[Any]] | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        for key, seq in (errors or {}).items():
            conv: list[Any] = []
            for e in seq:
                if e == "max_tokens":
                    conv.append(MockStop("max_tokens", '{"variable_a": {"categories": ["fabri'))
                elif e == "refusal":
                    conv.append(MockStop("refusal", ""))
                else:
                    conv.append(e)
            self.script[key] = conv + self.script.get(key, [])


def make_client(cfg: Mapping[str, Any], mock: bool = False,
                mock_client: MockClient | None = None) -> LLMClient:
    """Build the client named by ``llm.provider`` (or a mock). Makes no network call."""
    if mock:
        return mock_client or MockClient()
    llm = cfg.get("llm", {})
    provider = llm.get("provider", "anthropic")
    kwargs = dict(
        api_key_env=llm.get("api_key_env", "ANTHROPIC_API_KEY"),
        base_url=llm.get("base_url"),
        timeout_s=float(llm.get("request_timeout_seconds", 300)),
        max_retries=int(llm.get("sdk_max_retries", 2)),
    )
    if provider == "anthropic":
        return AnthropicClient(**kwargs)
    raise LLMError(f"unknown llm.provider {provider!r}. Only 'anthropic' is supported (D-005, D-025); a "
                   f"gateway that speaks the Anthropic Messages API can be used via llm.base_url.")


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


@dataclass
class Prices:
    """USD per million tokens for one model."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    @classmethod
    def from_config(cls, cfg_llm: Mapping[str, Any], model: str, prompt_tokens: int = 0) -> "Prices":
        table = cfg_llm.get("prices_usd_per_mtok") or {}
        if model not in table:
            raise LLMError(f"no price for model {model!r} in config llm.prices_usd_per_mtok")
        p = dict(table[model])
        long_cut = p.get("long_prompt_threshold_tokens")
        if long_cut and prompt_tokens > int(long_cut):
            p["input"] = p.get("long_input", p["input"])
            p["output"] = p.get("long_output", p["output"])
        inp = float(p["input"])
        # Defaults documented for these models: cache reads 0.1x input, 5-min writes 1.25x.
        return cls(
            input=inp,
            output=float(p["output"]),
            cache_read=float(p.get("cache_read", 0.1 * inp)),
            cache_write=inp * float(p.get("cache_write_5m_multiplier", 1.25)),
        )


def compute_cost(usage: Usage, model: str, cfg_llm: Mapping[str, Any], batch: bool = False) -> float:
    """Estimated USD cost of one call from its token usage and config prices."""
    prompt = usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
    p = Prices.from_config(cfg_llm, model, prompt_tokens=prompt)
    cost = (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.cache_write
    ) / 1_000_000
    if batch:
        cost *= float(cfg_llm.get("batch_discount", 0.5))
    return cost


def estimate_tokens(chars: int, cfg_llm: Mapping[str, Any]) -> int:
    """Offline token estimate: characters / chars_per_token x safety factor (clearly an estimate)."""
    te = cfg_llm.get("token_estimate") or {}
    cpt = float(te.get("chars_per_token", 4.0))
    sf = float(te.get("safety_factor", 1.3))
    return int(round(chars / cpt * sf))


def worst_case_cost(req: LLMRequest, cfg_llm: Mapping[str, Any], batch: bool = False) -> float:
    """Worst-case cost ESTIMATE of one request: estimated input at the most expensive input
    rate (cache write) plus ``max_tokens`` output. Used by the budget guard before each
    real call.

    This is an estimate, NOT a hard upper bound: the input token count is a character-based
    estimate (chars / chars_per_token x safety_factor), so a text that tokenises unusually
    densely can cost more. Output is bounded by ``max_tokens``, which the API enforces."""
    te = cfg_llm.get("token_estimate") or {}
    overhead = int(te.get("structured_output_overhead_tokens", 300))
    tin = estimate_tokens(req.approx_input_chars(), cfg_llm) + overhead
    # cache writes cost more than plain input; bound with the write rate
    p = Prices.from_config(cfg_llm, req.model, prompt_tokens=tin)
    cost = (tin * max(p.input, p.cache_write) + req.max_tokens * p.output) / 1_000_000
    if batch:
        cost *= float(cfg_llm.get("batch_discount", 0.5))
    return cost


class SpendLedger:
    """Append-only CSV ledger ``results/llm_spend.csv`` (columns: LLM_SPEND_COLUMNS)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._total: float | None = None

    def rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def total(self) -> float:
        if self._total is None:
            self._total = sum(float(r.get("estimated_cost_usd") or 0) for r in self.rows())
        return self._total

    def append(self, run_id: str, step: str, model: str, calls: int, usage: Usage,
               cost_usd: float, approved_budget_usd: float) -> dict[str, Any]:
        """Append one row and flush it to disk at once (so an interrupted step is still counted)."""
        cumulative = self.total() + cost_usd
        row = {
            "run_id": run_id, "step": step, "model": model, "calls": calls,
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cache_read_input_tokens,
            "cache_write_tokens": usage.cache_creation_input_tokens,
            "output_tokens": usage.output_tokens,
            "estimated_cost_usd": f"{cost_usd:.6f}",
            "cumulative_cost_usd": f"{cumulative:.6f}",
            "approved_budget_usd": f"{approved_budget_usd:.2f}",
            "timestamp": _now(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(LLM_SPEND_COLUMNS))
            if new:
                w.writeheader()
            w.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
        self._total = cumulative
        return row


def logged_call_spend(runs_dir: Path) -> float:
    """Sum of ``cost_usd`` over every ``llm_runs/*/calls.jsonl`` (mock calls cost 0)."""
    total = 0.0
    for f in sorted(Path(runs_dir).glob("*/calls.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        total += float(json.loads(line).get("cost_usd") or 0.0)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue  # a half-written last line after a crash
    return total


def prior_spend(ledger_path: Path, runs_dir: Path) -> float:
    """Spend before this step: the larger of the ledger total and the logged per-call costs.

    The two normally agree (one ledger row per call); taking the maximum still counts
    calls if either record was lost (e.g. a crash between the call log and the ledger)."""
    return max(SpendLedger(ledger_path).total(), logged_call_spend(runs_dir))


def pending_batch_usd(runs_dir: Path, exclude: Iterable[Path] = ()) -> tuple[float, list[str]]:
    """Worst-case cost of batches submitted but not yet collected (``llm_runs/*/batch_*.json``
    with ``status: submitted``), excluding the state files in ``exclude`` (the batches this
    invocation will resume). Returns (total USD, batch IDs)."""
    ex = {Path(p).resolve() for p in exclude}
    total, ids = 0.0, []
    for f in sorted(Path(runs_dir).glob("*/batch_*.json")):
        if f.resolve() in ex:
            continue
        try:
            st = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if st.get("status") == "submitted":
            total += float(st.get("worst_case_usd") or 0.0)
            ids.append(str(st.get("batch_id")))
    return total, ids


class BudgetGuard:
    """Stops a run before any call that could exceed the approved amount or the budget.

    * ``approved_usd``: the amount the user approved for this step (``--approve-cost``).
    * ``budget_usd``: ``llm.approved_budget_usd`` from config (project total, $30).
    * ``prior_spend_usd``: spend before this step (:func:`prior_spend`).
    * ``pending_usd``: worst-case cost of other submitted, uncollected batches
      (:func:`pending_batch_usd`); it is reserved against the project budget.

    Mock runs use ``mock=True``: no approval needed, nothing is charged.
    """

    def __init__(self, approved_usd: float | None, budget_usd: float, prior_spend_usd: float,
                 mock: bool = False, pending_usd: float = 0.0) -> None:
        if not mock and approved_usd is None:
            raise CostNotApproved(
                "This step makes paid API calls. Run with --estimate-cost first, show the "
                "estimate to the user, and re-run with --approve-cost <USD> once approved."
            )
        if not mock and approved_usd is not None and approved_usd <= 0:
            raise CostNotApproved("--approve-cost must be a positive amount in USD")
        self.approved = approved_usd
        self.budget = float(budget_usd)
        self.prior = float(prior_spend_usd)
        self.pending = float(pending_usd)
        self.mock = mock
        self.spent = 0.0

    @property
    def project_remaining(self) -> float:
        """Project budget left after prior spend, pending batches and this step's spend."""
        return self.budget - self.prior - self.pending - self.spent

    @property
    def remaining(self) -> float:
        if self.mock:
            return float("inf")
        return min(self.approved - self.spent, self.project_remaining)  # type: ignore[operator]

    def check(self, upcoming_worst_case: float, what: str = "next call") -> None:
        if self.mock:
            return
        if upcoming_worst_case > self.remaining:
            raise BudgetExceeded(
                f"Stopping before {what}: worst-case cost ${upcoming_worst_case:.4f} exceeds the "
                f"remaining allowance ${max(self.remaining, 0):.4f} (approved for this step "
                f"${self.approved:.2f}, spent this step ${self.spent:.4f}; project budget "
                f"${self.budget:.2f}, spent before this step ${self.prior:.4f}, reserved for "
                f"uncollected batches ${self.pending:.4f}). Worst-case figures are estimates."
            )

    def record(self, cost: float) -> None:
        self.spent += cost


# ---------------------------------------------------------------------------
# Call log
# ---------------------------------------------------------------------------


def read_jsonl_tolerant(path: Path, warn: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Read a JSONL file. An undecodable LAST line (a write cut off by a crash) is skipped with
    a warning so a resume is not blocked; an undecodable line anywhere else is an error."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        lines = [l for l in fh if l.strip()]
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1:
                (warn or eprint)(f"WARNING: skipping an incomplete last line in {path} ({exc.msg}); "
                                 f"it was probably cut off by an interruption.")
                continue
            raise LLMError(f"{path}: line {i + 1} is not valid JSON ({exc.msg}); the file is damaged.") from None
    return out


class CallLogger:
    """Append-only call log ``llm_runs/<run_id>/calls.jsonl``.

    Each line: request (no secrets; the API key never enters this object), request hash,
    response text, stop reason, model, usage, latency, prompt-template hash, cost.
    :meth:`lookup` returns a previously logged successful response for an identical
    request so it is never sent twice.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._index: dict[str, dict[str, Any]] = {}
        for rec in read_jsonl_tolerant(self.path):
            if rec.get("error") is None:
                self._index[rec["request_sha256"]] = rec

    def lookup(self, req: LLMRequest) -> LLMResponse | None:
        rec = self._index.get(req.sha256())
        if rec is None:
            return None
        return LLMResponse(
            custom_id=req.custom_id, text=rec["response_text"], stop_reason=rec.get("stop_reason"),
            usage=Usage(**rec["usage"]), model=rec.get("response_model", ""),
            request_id=rec.get("request_id"), latency_s=0.0, batch=bool(rec.get("batch")),
        )

    def log(self, req: LLMRequest, resp: LLMResponse, provider: str, cost_usd: float) -> dict[str, Any]:
        rec = {
            "logged_at": _now(),
            "custom_id": req.custom_id,
            "provider": provider,
            "request_sha256": req.sha256(),
            "prompt_sha256": req.prompt_sha256,
            "request": {**req.payload(), "metadata": req.metadata},
            "response_text": resp.text,
            "stop_reason": resp.stop_reason,
            "response_model": resp.model,
            "request_model": req.model,
            "request_id": resp.request_id,
            "usage": resp.usage.as_dict(),
            "latency_s": round(resp.latency_s, 3),
            "batch": resp.batch,
            "cost_usd": round(cost_usd, 8),
            "error": resp.error,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if resp.error is None:
            self._index[rec["request_sha256"]] = rec
        return rec

    def records(self) -> list[dict[str, Any]]:
        return read_jsonl_tolerant(self.path)


@dataclass
class CallStats:
    """Running totals for one script invocation (new calls only, not reused ones)."""

    calls: int = 0
    reused: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0


class Caller:
    """Sends requests through a client with logging, reuse, the budget guard, a per-call
    ledger row and API-error handling.

    * Each real (non-mock) call is written to calls.jsonl and to the spend ledger as soon
      as it returns, so an interrupted step is still counted.
    * Fatal API errors (auth, permission, credit, billing) are logged and re-raised.
    * After ``max_consecutive_errors`` API errors in a row, :class:`TooManyAPIErrors` is raised.
    """

    def __init__(self, client: LLMClient, logger: CallLogger, guard: BudgetGuard,
                 cfg_llm: Mapping[str, Any], *, ledger: SpendLedger | None = None, run_id: str = "",
                 step: str = "", on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.client = client
        self.logger = logger
        self.guard = guard
        self.cfg_llm = cfg_llm
        self.ledger = ledger
        self.run_id = run_id
        self.step = step
        self.on_event = on_event or (lambda e: None)
        self.max_consecutive_errors = int(cfg_llm.get("max_consecutive_api_errors", 3))
        self.consecutive_errors = 0
        self.stats = CallStats()

    def _account(self, req: LLMRequest, resp: LLMResponse) -> None:
        cost = 0.0 if self.client.is_mock else compute_cost(resp.usage, req.model, self.cfg_llm, batch=resp.batch)
        self.logger.log(req, resp, self.client.provider, cost)
        if self.ledger is not None and not self.client.is_mock:
            self.ledger.append(self.run_id, self.step + ("_batch" if resp.batch else ""), req.model, 1, resp.usage,
                               cost, self.guard.budget)
        self.guard.record(cost)
        self.stats.calls += 1
        self.stats.usage = self.stats.usage + resp.usage
        self.stats.cost_usd += cost

    def _after_error_count(self, resp: LLMResponse) -> None:
        if resp.error is None:
            self.consecutive_errors = 0
            return
        self.consecutive_errors += 1
        if self.consecutive_errors >= self.max_consecutive_errors:
            raise TooManyAPIErrors(
                f"{self.consecutive_errors} API errors in a row (last: {resp.error}); stopping so a systematic "
                f"problem does not burn through the queue. Outputs so far are kept; re-run the same command to "
                f"resume once the cause is fixed (llm.max_consecutive_api_errors = {self.max_consecutive_errors}).")

    def call(self, req: LLMRequest) -> LLMResponse:
        cached = self.logger.lookup(req)
        if cached is not None:
            self.stats.reused += 1
            return cached
        if not self.client.is_mock:  # mock runs: no price lookup, nothing to guard
            self.guard.check(worst_case_cost(req, self.cfg_llm), what=f"call {req.custom_id}")
        try:
            resp = self.client.complete(req)
        except LLMError:
            raise  # our own errors (missing key, budget, approval) are never "API errors"
        except Exception as exc:  # provider error: log it (no secret in message)
            resp = LLMResponse(custom_id=req.custom_id, text="", stop_reason=None, usage=Usage(),
                               model=req.model, error=f"{type(exc).__name__}: {exc}")
            self._account(req, resp)
            if is_fatal_api_error(exc):
                raise FatalAPIError(f"Stopping: the API refused the request for a reason retrying cannot fix "
                                    f"({type(exc).__name__}: {exc}). Check the API key, permissions and "
                                    f"credit balance.") from None
            self._after_error_count(resp)
            return resp
        self._account(req, resp)
        self._after_error_count(resp)
        return resp

    def call_batch(self, reqs: Sequence[LLMRequest], state_path: Path,
                   poll_seconds: float = 60.0, sleep: Callable[[float], None] = time.sleep,
                   echo: Callable[[str], None] = print) -> dict[str, LLMResponse]:
        """Submit ``reqs`` as one batch (resumable via ``state_path``) and return responses.

        Requests already in the call log are not resubmitted. The worst-case cost of the
        whole batch is checked against the guard before submission. A collected batch
        whose requests still lack a successful result (e.g. every item errored) is
        resubmitted as a new batch; the old state is kept in ``previous_batches``.
        If polling is interrupted, the batch stays ``submitted`` (its worst case keeps being
        reserved by every BudgetGuard) and a pending row is written to the ledger.
        """
        out: dict[str, LLMResponse] = {}
        todo: list[LLMRequest] = []
        for r in reqs:
            c = self.logger.lookup(r)
            if c is not None:
                out[r.custom_id] = c
                self.stats.reused += 1
            else:
                todo.append(r)
        if not todo:
            return out
        state_path = Path(state_path)
        state = json.loads(state_path.read_text()) if state_path.exists() else None
        by_id = {r.custom_id: r for r in todo}
        resume = (state is not None and state.get("status") == "submitted"
                  and set(state.get("custom_ids", [])) == set(by_id))
        if state is not None and state.get("status") == "submitted" and not resume:
            raise LLMError(
                f"{state_path} records batch {state['batch_id']} for a different request set "
                f"that has not been collected; resolve it before submitting a new batch.")
        if not resume:
            previous = []
            if state is not None:  # collected earlier, but some requests have no successful result
                previous = list(state.get("previous_batches", [])) + [
                    {k: state.get(k) for k in ("batch_id", "submitted_at", "collected_at", "worst_case_usd")}]
                echo(f"Batch {state.get('batch_id')} was collected but {len(todo)} request(s) have no successful "
                     f"result; resubmitting them as a new batch.")
            total = 0.0 if self.client.is_mock else sum(worst_case_cost(r, self.cfg_llm, batch=True) for r in todo)
            self.guard.check(total, what=f"batch of {len(todo)} requests")
            bid = self.client.submit_batch(todo)
            state = {"batch_id": bid, "custom_ids": sorted(by_id), "submitted_at": _now(),
                     "status": "submitted", "worst_case_usd": total, "previous_batches": previous}
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2))
            self.on_event({"event": "batch_submitted", "batch_id": bid, "n": len(todo), "worst_case_usd": total})
            echo(f"Submitted batch {bid} with {len(todo)} requests (state in {state_path}).")
        assert state is not None
        bid = state["batch_id"]
        try:
            while True:
                st = self.client.poll_batch(bid)
                if st["processing_status"] == "ended":
                    break
                echo(f"Batch {bid}: {st['processing_status']} {st['request_counts']}; waiting {poll_seconds:.0f}s "
                     f"(safe to interrupt; re-run the same command to resume).")
                sleep(poll_seconds)
        except BaseException as exc:  # Ctrl-C or a polling error: record the outstanding batch
            state["poll_interrupted_at"] = _now()
            state_path.write_text(json.dumps(state, indent=2))
            self.on_event({"event": "batch_poll_interrupted", "batch_id": bid, "error": type(exc).__name__,
                           "worst_case_usd": state.get("worst_case_usd")})
            if self.ledger is not None and not self.client.is_mock:
                self.ledger.append(self.run_id, f"batch_pending:{bid}:worst_case_usd="
                                   f"{float(state.get('worst_case_usd') or 0):.4f}", todo[0].model, 0, Usage(),
                                   0.0, self.guard.budget)
            raise
        results = self.client.batch_results(bid)
        fatal: list[str] = []
        for cid, req in by_id.items():
            resp = results.get(cid) or LLMResponse(custom_id=cid, text="", stop_reason=None, usage=Usage(),
                                                   model=req.model, error="batch_missing_result", batch=True)
            self._account(req, resp)
            if resp.error and is_fatal_api_error(resp.error):
                fatal.append(f"{cid}: {resp.error}")
            out[cid] = resp
        state["status"] = "collected"
        state["collected_at"] = _now()
        state["n_errored"] = sum(1 for cid in by_id if out[cid].error)
        state_path.write_text(json.dumps(state, indent=2))
        if fatal:
            raise FatalAPIError("Batch items failed with authentication/permission/billing errors: "
                                + "; ".join(fatal[:5]))
        return out


def eprint(*a: Any) -> None:
    print(*a, file=sys.stderr)
