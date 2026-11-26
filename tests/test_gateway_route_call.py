"""G0 route_call: the per-call cascade + shadow mode + tool/budget guards (FakeLLM)."""

from __future__ import annotations

import pytest

from agentfold.gateway.route_call import BudgetRejected, route_call
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.route.verifier import Verdict, make_heuristic_verifier

CHEAP = "claude-haiku-5-5"
FULL = "claude-sonnet-5-5"
MSGS = [{"role": "user", "content": "what is 2+2?"}]


def _client(tmp_path):
    return BudgetedClient(FakeLLM(), log_path=tmp_path / "g.jsonl", max_usd=100.0)


def _confident(_q, _a):  # verifier stub: always trust cheap
    return Verdict(True, "stub-ok")


def _unsure(_q, _a):  # verifier stub: never trust cheap
    return Verdict(False, "stub-no")


def test_active_confident_returns_cheap_no_escalation(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
    )
    assert res.tier == "cheap"
    assert res.escalated is False
    assert res.mode == "active"
    assert CHEAP in res.response.model
    assert client.n_calls == 1  # only the cheap tier ran


def test_active_unsure_escalates_to_full(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_unsure,
    )
    assert res.tier == "full"
    assert res.escalated is True
    assert FULL in res.response.model
    assert client.n_calls == 2  # cheap, then full


def test_tools_passthrough_to_full(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=True, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
    )
    assert res.tier == "full"
    assert res.escalated is False
    assert "tools" in res.reason
    assert client.n_calls == 1  # straight to full, no cheap/verify


def test_shadow_returns_full_but_records_would_be_cheap(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="shadow",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
    )
    # The caller always receives FULL (quality never at risk in shadow).
    assert res.tier == "full"
    assert FULL in res.response.model
    # ...but cheap + verify + full all ran, and the would-be cascade is recorded.
    assert client.n_calls == 2  # cheap + full (heuristic-stub verifier is free)
    assert res.would_be_tier == "cheap"
    assert res.would_be_cost_usd is not None
    # Would-be saving vs always-full is positive when cheap would have been accepted.
    assert res.would_be_saving_usd is not None and res.would_be_saving_usd > 0


def test_shadow_would_escalate_has_zero_saving(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="shadow",
        cheap_model=CHEAP, full_model=FULL, verifier=_unsure,
    )
    assert res.tier == "full"
    assert res.would_be_tier == "full"
    # If the cascade would have escalated anyway, it would have spent cheap+verify
    # ON TOP of full -> no saving (indeed a small loss). Never claimed as a gain.
    assert res.would_be_saving_usd is not None and res.would_be_saving_usd <= 0


def test_budget_exhausted_reject_raises(tmp_path) -> None:
    client = _client(tmp_path)
    with pytest.raises(BudgetRejected):
        route_call(
            client, system=None, messages=MSGS, has_tools=False, mode="active",
            cheap_model=CHEAP, full_model=FULL, verifier=_confident,
            budget_exhausted=True, on_cap="reject",
        )
    assert client.n_calls == 0  # nothing spent on a rejected request


def test_budget_exhausted_fail_open_uses_full(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
        budget_exhausted=True, on_cap="fail_open",
    )
    assert res.tier == "full"
    assert "budget" in res.reason
    assert client.n_calls == 1


def test_verifier_error_fails_open_to_full(tmp_path) -> None:
    client = _client(tmp_path)

    def boom(_q, _a):
        raise RuntimeError("verifier down")

    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=boom,
    )
    # Correctness-first: a verifier error escalates to full, never drops the request.
    assert res.tier == "full"
    assert res.escalated is True
    assert "verifier-error" in res.reason
    assert client.n_calls == 2


def test_tools_passthrough_forwards_tools_and_returns_tool_calls(tmp_path) -> None:
    client = _client(tmp_path)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    res = route_call(
        client, system=None, messages=MSGS, has_tools=True, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident, tools=tools,
    )
    assert res.tier == "full"
    assert "tools" in res.reason
    assert client.n_calls == 1  # no cheap/verify
    # Tools reached the model (FakeLLM emits a tool_call), surfaced on the response.
    assert res.response.tool_calls is not None
    assert res.response.tool_calls[0]["function"]["name"] == "lookup"
    assert res.response.finish_reason == "tool_calls"


def test_force_full_stream_passthrough(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident, force_full=True,
    )
    assert res.tier == "full"
    assert res.reason == "stream-passthrough"
    assert client.n_calls == 1


def test_on_event_fires_fail_open_on_verifier_error(tmp_path) -> None:
    client = _client(tmp_path)
    events: list[tuple[str, dict]] = []

    def boom(_q, _a):
        raise RuntimeError("down")

    route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=boom,
        on_event=lambda kind, info: events.append((kind, info)),
    )
    kinds = [k for k, _ in events]
    assert "fail_open" in kinds
    info = dict(events)["fail_open"]
    assert "verifier-error" in info["reason"]


def test_on_event_fires_accepted_and_escalated(tmp_path) -> None:
    ev_ok: list[str] = []
    route_call(
        _client(tmp_path), system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
        on_event=lambda k, _i: ev_ok.append(k),
    )
    assert ev_ok == ["accepted"]

    ev_esc: list[str] = []
    route_call(
        _client(tmp_path), system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_unsure,
        on_event=lambda k, _i: ev_esc.append(k),
    )
    assert ev_esc == ["escalated"]


def test_shadow_measures_agreement(tmp_path) -> None:
    from agentfold.gateway.agreement import AgreementVerdict

    res = route_call(
        _client(tmp_path), system=None, messages=MSGS, has_tools=False, mode="shadow",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
        agreement=lambda q, c, f: AgreementVerdict(True, "stub"),
    )
    assert res.would_be_agree is True

    res2 = route_call(
        _client(tmp_path), system=None, messages=MSGS, has_tools=False, mode="shadow",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
        agreement=lambda q, c, f: AgreementVerdict(False, "stub"),
    )
    assert res2.would_be_agree is False


def test_active_monitor_serves_cheap_but_measures_agreement(tmp_path) -> None:
    from agentfold.gateway.agreement import AgreementVerdict

    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident, monitor=True,
        agreement=lambda q, c, f: AgreementVerdict(False, "stub"),
    )
    # Monitored: cheap is still served (active behavior), but full ran and agreement
    # was measured to feed the controller.
    assert res.tier == "cheap" and res.escalated is False
    assert res.monitored_agree is False
    assert client.n_calls == 2  # cheap + full (full run only for monitoring)


def test_force_full_quality_floor_reason(tmp_path) -> None:
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
        force_full=True, force_reason="quality-floor",
    )
    assert res.tier == "full" and res.reason == "quality-floor"
    assert client.n_calls == 1  # straight to full, cheap skipped


def test_shadow_without_agreement_leaves_agree_none(tmp_path) -> None:
    res = route_call(
        _client(tmp_path), system=None, messages=MSGS, has_tools=False, mode="shadow",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident,
    )
    assert res.would_be_agree is None


def test_cache_flag_forwarded_to_calls(tmp_path) -> None:
    from agentfold.llm.types import LLMResponse, Usage

    seen: list = []

    class _Spy:
        prices = None
        spent_usd = 0.0

        def call(self, **kw):
            seen.append(kw.get("cache"))
            return LLMResponse(text="ok", model=kw["model"], usage=Usage(output_tokens=1))

    route_call(
        _Spy(), system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_confident, cache=True,
    )
    assert seen and all(c is True for c in seen)


def test_heuristic_verifier_accepts_fake_answer(tmp_path) -> None:
    # Integration sanity: the real heuristic verifier trusts a normal (non-empty,
    # non-hedging) FakeLLM answer, so active mode returns cheap.
    client = _client(tmp_path)
    res = route_call(
        client, system=None, messages=MSGS, has_tools=False, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=make_heuristic_verifier(),
    )
    assert res.tier == "cheap"
    assert client.n_calls == 1
