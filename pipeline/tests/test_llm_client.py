"""Tests for mismatch.llm_client: request shape, cost, ledger, budget guard, call log, no network."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mismatch.config import load_config
from mismatch import llm_client as LC
from mismatch.llm_client import (AnthropicClient, BudgetExceeded, BudgetGuard, Caller, CallLogger, CostNotApproved,
                                 ErrorMockClient, FatalAPIError, LLMError, LLMRequest, LLMResponse, MockAPIError,
                                 MockClient, SpendLedger, TooManyAPIErrors, Usage, compute_cost, is_fatal_api_error,
                                 logged_call_spend, make_client, pending_batch_usd, prior_spend, thinking_for_model,
                                 worst_case_cost)
from mismatch.schemas import LLM_SPEND_COLUMNS

CFG = load_config()
LLM = CFG["llm"]


def _req(model: str = "claude-sonnet-5-5", user: str = "hello", cid: str = "d1__label__a1") -> LLMRequest:
    return LLMRequest(custom_id=cid, model=model, system_blocks=[{"text": "SYSTEM " * 100, "cache": True}],
                      user_text=user, output_schema={"type": "object", "properties": {}, "required": [],
                                                     "additionalProperties": False},
                      max_tokens=1500, thinking=thinking_for_model(LLM, model), effort=LLM.get("effort"),
                      temperature=LLM.get("temperature"), prompt_sha256="p", metadata={"decision_id": "d1"})


def test_sonnet_request_shape_follows_d009():
    p = AnthropicClient.build_params(_req())
    assert p["model"] == "claude-sonnet-5-5"
    assert "temperature" not in p                       # 5.5 models reject non-default temperature
    assert p["thinking"] == {"type": "between_tools"}   # thinking off, no other fields
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert p["output_config"]["effort"] in ("low", "medium", "high")  # between_tools needs <= high
    assert "tool_choice" not in p and "tools" not in p  # forced tool use is a 400 on Sonnet 5.5
    assert p["messages"] == [{"role": "user", "content": "hello"}]  # no assistant prefill
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_haiku_thinking_disabled_not_between_tools():
    assert thinking_for_model(LLM, "claude-haiku-5-5") == {"type": "disabled"}
    assert thinking_for_model(LLM, "some-other-model") is None


def test_client_construction_needs_no_key_or_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = make_client(CFG)
    assert isinstance(c, AnthropicClient) and not c.is_mock
    with pytest.raises(LLMError) as ei:
        c.sdk()
    assert "ANTHROPIC_API_KEY" in str(ei.value)


def test_real_sdk_call_is_blocked_by_network_guard(monkeypatch, tmp_path):
    """Even with a (fake) key, a real request cannot leave the machine in tests."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    c = AnthropicClient(max_retries=0, timeout_s=5)
    with pytest.raises(Exception) as ei:
        c.complete(_req())
    assert "network" in repr(ei.value).lower() or "connection" in repr(ei.value).lower()
    # through the Caller the error is logged (without the key) and no cost is recorded
    caller = Caller(c, CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(1.0, 30.0, 0.0), LLM)
    resp = caller.call(_req())
    assert resp.error and caller.stats.cost_usd == 0.0
    assert "sk-test" not in (tmp_path / "calls.jsonl").read_text()


class _FakeMessages:
    def __init__(self):
        self.created = []
        self.batches = SimpleNamespace(create=self._bcreate, retrieve=self._bretrieve, results=self._bresults)
        self._breqs = []

    def _msg(self, text="{}"):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", model="claude-sonnet-5-5",
            id="msg_1", usage=SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=900,
                                              cache_creation_input_tokens=0))

    def create(self, **kw):
        self.created.append(kw)
        return self._msg('{"a": 1}')

    def _bcreate(self, requests):
        self._breqs = requests
        return SimpleNamespace(id="msgbatch_1")

    def _bretrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status="ended",
                               request_counts=SimpleNamespace(processing=0, succeeded=1, errored=1, canceled=0, expired=0))

    def _bresults(self, bid):
        ok = SimpleNamespace(custom_id=self._breqs[0]["custom_id"],
                             result=SimpleNamespace(type="succeeded", message=self._msg('{"b": 2}')))
        bad = SimpleNamespace(custom_id=self._breqs[1]["custom_id"],
                              result=SimpleNamespace(type="errored", error=SimpleNamespace(type="invalid_request")))
        return iter([ok, bad])


def test_anthropic_client_parses_message_and_batches_with_injected_sdk():
    fm = _FakeMessages()
    c = AnthropicClient(sdk_client=SimpleNamespace(messages=fm))
    r = c.complete(_req())
    assert r.text == '{"a": 1}' and r.usage.cache_read_input_tokens == 900 and r.ok
    assert fm.created[0]["thinking"] == {"type": "between_tools"}
    bid = c.submit_batch([_req(cid="x1"), _req(cid="x2")])
    assert fm._breqs[0]["params"]["output_config"]["format"]["type"] == "json_schema"
    assert c.poll_batch(bid)["processing_status"] == "ended"
    res = c.batch_results(bid)
    assert res["x1"].text == '{"b": 2}' and res["x1"].batch
    assert res["x2"].error.startswith("batch_errored")


def test_compute_cost_sonnet_and_batch_and_haiku_defaults():
    u = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=1_000_000,
              cache_creation_input_tokens=1_000_000)
    # 2.00 + 1.00 + 0.20 + 2.50
    assert compute_cost(u, "claude-sonnet-5-5", LLM) == pytest.approx(5.70)
    assert compute_cost(u, "claude-sonnet-5-5", LLM, batch=True) == pytest.approx(2.85)
    assert compute_cost(Usage(50_000, 50_000), "claude-haiku-5-5", LLM) == pytest.approx(0.03)
    # prompts over 100K tokens use Haiku 5.5's long-prompt rate card ($0.50 input)
    assert compute_cost(Usage(200_000, 0), "claude-haiku-5-5", LLM) == pytest.approx(0.10)
    with pytest.raises(LLMError):
        compute_cost(u, "claude-opus-5-5", LLM)  # no price configured -> refuse rather than guess


def test_ledger_cumulative(tmp_path):
    led = SpendLedger(tmp_path / "llm_spend.csv")
    led.append("r1", "label", "claude-sonnet-5-5", 3, Usage(10, 20), 0.5, 30.0)
    row = led.append("r2", "label", "claude-sonnet-5-5", 1, Usage(1, 2), 0.25, 30.0)
    assert row["cumulative_cost_usd"] == "0.750000"
    assert list(led.rows()[0].keys()) == list(LLM_SPEND_COLUMNS)
    assert led.total() == pytest.approx(0.75)


def test_budget_guard_requires_approval_and_stops():
    with pytest.raises(CostNotApproved):
        BudgetGuard(None, 30.0, 0.0)
    BudgetGuard(None, 30.0, 0.0, mock=True).check(1e9)  # mock never blocks
    g = BudgetGuard(1.0, 30.0, 29.5)
    assert g.remaining == pytest.approx(0.5)  # project budget is the tighter limit
    with pytest.raises(BudgetExceeded):
        g.check(0.6)
    g2 = BudgetGuard(0.10, 30.0, 0.0)
    g2.record(0.09)
    with pytest.raises(BudgetExceeded):
        g2.check(0.02)


def test_caller_never_resends_logged_call_and_checks_budget(tmp_path):
    mc = MockClient(default={"ok": True})
    log = CallLogger(tmp_path / "calls.jsonl")
    caller = Caller(mc, log, BudgetGuard(None, 30.0, 0.0, mock=True), LLM)
    caller.call(_req())
    caller.call(_req())
    assert len(mc.calls) == 1 and caller.stats.reused == 1
    # a fresh logger reading the same file also reuses it
    caller2 = Caller(mc, CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(None, 30.0, 0.0, mock=True), LLM)
    caller2.call(_req())
    assert len(mc.calls) == 1
    rec = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
    for k in ("request", "response_text", "usage", "latency_s", "prompt_sha256", "request_model", "request_sha256"):
        assert k in rec
    assert rec["usage"].keys() >= {"cache_read_input_tokens", "cache_creation_input_tokens"}


def test_worst_case_cost_positive_and_batch_cheaper():
    r = _req(user="x" * 4000)
    assert worst_case_cost(r, LLM) > worst_case_cost(r, LLM, batch=True) > 0


def test_mock_scripted_then_default():
    mc = MockClient(script={"d1": ["not json"]}, default={"x": 1})
    assert mc.complete(_req()).text == "not json"
    assert json.loads(mc.complete(_req()).text) == {"x": 1}


# --------------------------------------------------------------------------- fix round 1


class _Paid(MockClient):
    """Non-mock fake (no network) with fixed usage, to exercise ledger and guard paths."""

    is_mock = False
    provider = "fake_paid"

    def complete(self, req):
        r = super().complete(req)
        r.usage = Usage(input_tokens=5000, output_tokens=1500)   # $0.025 on Sonnet 5.5
        return r


class _PaidErr(ErrorMockClient):
    is_mock = False
    provider = "fake_paid"


def test_only_anthropic_provider_and_no_openai_client():
    assert not hasattr(LC, "OpenAICompatibleClient")
    with pytest.raises(LLMError, match="Only 'anthropic'"):
        make_client({"llm": {"provider": "openai_compatible"}})
    assert not hasattr(AnthropicClient, "count_tokens")   # --count-tokens-api removed (cost [UNVERIFIED])


def test_fatal_error_classification():
    assert is_fatal_api_error(MockAPIError("bad key", status_code=401))
    assert is_fatal_api_error(MockAPIError("nope", status_code=403))
    assert is_fatal_api_error(MockAPIError("Your credit balance is too low", status_code=400))
    assert is_fatal_api_error("batch_errored:billing_error")
    assert not is_fatal_api_error(MockAPIError("overloaded", status_code=529))
    assert not is_fatal_api_error(MockAPIError("rate limited", status_code=429))
    assert not is_fatal_api_error(ConnectionError("network down"))


def test_caller_reraises_fatal_and_logs_it(tmp_path):
    c = _PaidErr(errors={"d1": [MockAPIError("invalid x-api-key", status_code=401)]}, default={"ok": True})
    caller = Caller(c, CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(1.0, 30.0, 0.0), LLM)
    with pytest.raises(FatalAPIError, match="API key"):
        caller.call(_req())
    rec = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
    assert rec["error"].startswith("MockAPIError") and rec["cost_usd"] == 0


def test_caller_stops_after_k_consecutive_errors(tmp_path):
    errs = [MockAPIError("overloaded", status_code=529)] * 5
    c = ErrorMockClient(errors={"d1": errs}, default={"ok": True})
    cfg = {**LLM, "max_consecutive_api_errors": 3}
    caller = Caller(c, CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(None, 30.0, 0.0, mock=True), cfg)
    assert caller.call(_req(cid="a1")).error
    assert caller.call(_req(cid="a2")).error
    with pytest.raises(TooManyAPIErrors):
        caller.call(_req(cid="a3"))
    # a success resets the counter
    c2 = ErrorMockClient(errors={"d1": [MockAPIError("x", status_code=500)] * 2}, default={"ok": True})
    caller2 = Caller(c2, CallLogger(tmp_path / "c2.jsonl"), BudgetGuard(None, 30.0, 0.0, mock=True), cfg)
    for i in range(2):
        assert caller2.call(_req(cid=f"b{i}")).error
    assert caller2.call(_req(cid="b3")).ok and caller2.consecutive_errors == 0


def test_own_llm_errors_are_not_swallowed_as_api_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    caller = Caller(AnthropicClient(), CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(1.0, 30.0, 0.0), LLM)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        caller.call(_req())
    assert not (tmp_path / "calls.jsonl").exists()


def test_error_mock_stop_variants():
    c = ErrorMockClient(errors={"d1": ["max_tokens", "refusal"]}, default={"x": 1})
    r1, r2, r3 = c.complete(_req()), c.complete(_req()), c.complete(_req())
    assert r1.stop_reason == "max_tokens" and r2.stop_reason == "refusal" and r3.stop_reason == "end_turn"


def test_ledger_row_per_call_and_prior_spend_counts_interrupted_step(tmp_path):
    led = SpendLedger(tmp_path / "results" / "llm_spend.csv")
    runs = tmp_path / "llm_runs"

    class _Boom(_Paid):
        def complete(self, req):
            if len(self.calls) >= 2:
                raise KeyboardInterrupt  # user presses Ctrl-C during the third call
            return super().complete(req)

    caller = Caller(_Boom(default={"ok": True}), CallLogger(runs / "r1" / "calls.jsonl"),
                    BudgetGuard(1.0, 30.0, 0.0), LLM, ledger=led, run_id="r1", step="label")
    caller.call(_req(cid="c1", user="a"))
    caller.call(_req(cid="c2", user="b"))
    with pytest.raises(KeyboardInterrupt):
        caller.call(_req(cid="c3", user="c"))
    rows = SpendLedger(led.path).rows()          # flushed per call, readable by a fresh object
    assert [r["calls"] for r in rows] == ["1", "1"]
    assert SpendLedger(led.path).total() == pytest.approx(0.05)
    assert prior_spend(led.path, runs) == pytest.approx(0.05)
    led.path.unlink()                            # ledger lost: calls.jsonl still counts
    assert logged_call_spend(runs) == pytest.approx(0.05)
    assert prior_spend(led.path, runs) == pytest.approx(0.05)


def test_pending_batches_reserved_and_interrupted_poll_recorded(tmp_path):
    runs = tmp_path / "llm_runs"
    led = SpendLedger(tmp_path / "llm_spend.csv")

    class _SlowBatch(_Paid):
        def poll_batch(self, bid):
            raise KeyboardInterrupt

    events = []
    caller = Caller(_SlowBatch(default={"ok": True}), CallLogger(runs / "r1" / "calls.jsonl"),
                    BudgetGuard(5.0, 30.0, 0.0), LLM, ledger=led, run_id="r1", step="label", on_event=events.append)
    state = runs / "r1" / "batch_label_round0.json"
    with pytest.raises(KeyboardInterrupt):
        caller.call_batch([_req(cid="x1"), _req(cid="x2")], state, sleep=lambda s: None, echo=lambda s: None)
    st = json.loads(state.read_text())
    assert st["status"] == "submitted" and st["poll_interrupted_at"] and st["worst_case_usd"] > 0
    assert any(e["event"] == "batch_poll_interrupted" for e in events)
    rows = led.rows()
    assert rows[-1]["step"].startswith("batch_pending:") and float(rows[-1]["estimated_cost_usd"]) == 0
    total, ids = pending_batch_usd(runs)
    assert total == pytest.approx(st["worst_case_usd"]) and ids == [st["batch_id"]]
    assert pending_batch_usd(runs, exclude=[state])[0] == 0        # the batch being resumed is not reserved
    g = BudgetGuard(30.0, 30.0, 0.0, pending_usd=total)
    assert g.project_remaining == pytest.approx(30.0 - total)
    with pytest.raises(BudgetExceeded, match="uncollected batches"):
        g.check(30.0 - total + 0.01)


def test_fully_errored_collected_batch_is_resubmitted(tmp_path):
    class _ErrThenOk(MockClient):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.n_batches = 0

        def batch_results(self, bid):
            self.n_batches += 1
            if self.n_batches == 1:
                return {r.custom_id: LLMResponse(r.custom_id, "", None, Usage(), "", error="batch_errored:api_error",
                                                 batch=True) for r in self._batches[bid]}
            return super().batch_results(bid)

    c = _ErrThenOk(default={"ok": True})
    caller = Caller(c, CallLogger(tmp_path / "calls.jsonl"), BudgetGuard(None, 30.0, 0.0, mock=True), LLM)
    state = tmp_path / "batch.json"
    reqs = [_req(cid="x1"), _req(cid="x2", user="other")]
    out = caller.call_batch(reqs, state, sleep=lambda s: None, echo=lambda s: None)
    assert all(r.error for r in out.values())
    out = caller.call_batch(reqs, state, sleep=lambda s: None, echo=lambda s: None)
    assert all(r.ok for r in out.values()) and len(c._batches) == 2
    st = json.loads(state.read_text())
    assert st["status"] == "collected" and len(st["previous_batches"]) == 1


def test_mock_skips_worst_case_price_lookup(tmp_path):
    caller = Caller(MockClient(default={"ok": True}), CallLogger(tmp_path / "c.jsonl"),
                    BudgetGuard(None, 30.0, 0.0, mock=True), LLM)
    assert caller.call(_req(model="unpriced-model")).ok   # worst_case_cost would raise "no price"
    caller.call_batch([_req(model="unpriced-model", cid="b1", user="z")], tmp_path / "b.json",
                      sleep=lambda s: None, echo=lambda s: None)
