"""Regression tests for the 2026-11-29 code review (offline, FakeLLM / stub clients)."""

from __future__ import annotations

import operator
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

import pytest

from agentfold.gateway.agreement import make_heuristic_agreement
from agentfold.gateway.budget_store import InMemoryBudgetStore, SqliteBudgetStore
from agentfold.gateway.config import GatewayConfig
from agentfold.gateway.route_call import route_call
from agentfold.gateway.stream import _content_pieces
from agentfold.gateway.translate import extract_params, openai_to_internal
from agentfold.llm.anthropic import AnthropicProvider
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.openai import OpenAIProvider
from agentfold.route.verifier import Verdict

CHEAP = "claude-haiku-5-5"
FULL = "claude-sonnet-5-5"
MSGS = [{"role": "user", "content": "q"}]


def _ok(_q: str, _a: str) -> Verdict:
    return Verdict(True, "ok")


def _unsure(_q: str, _a: str) -> Verdict:
    return Verdict(False, "no")


# 1. streaming -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The quick brown fox jumps over the lazy dog and keeps running far away",
        "    indented = code\n    more  =  spaced   " * 5,
        "x" * 120 + " tail",
    ],
)
def test_stream_pieces_reassemble_exactly(text: str) -> None:
    assert "".join(_content_pieces(text)) == text


# 2. generation settings ---------------------------------------------------


def test_extract_params_reads_client_settings() -> None:
    body = {
        "max_completion_tokens": 4000,
        "temperature": 0.2,
        "stop": "END",
        "response_format": {"type": "json_object"},
    }
    assert extract_params(body) == {
        "max_tokens": 4000,
        "temperature": 0.2,
        "stop_sequences": ["END"],
        "response_format": {"type": "json_object"},
    }
    assert extract_params({"response_format": {"type": "text"}}) == {}


@pytest.mark.parametrize(
    "body", [{"max_tokens": 0}, {"max_tokens": "9"}, {"temperature": "hot"}, {"stop": 3}]
)
def test_extract_params_rejects_bad_values(body: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        extract_params(body)


class _Capture(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any):
        self.seen.append(kwargs)
        return super().complete(**kwargs)


@pytest.mark.parametrize("has_tools", [False, True])
def test_params_reach_every_tier(tmp_path, has_tools: bool) -> None:
    provider = _Capture()
    client = BudgetedClient(provider, log_path=tmp_path / "l.jsonl", max_usd=100)
    params = {"max_tokens": 4000, "stop_sequences": ["END"], "temperature": 0.0}
    route_call(
        client, system=None, messages=MSGS, has_tools=has_tools, mode="active",
        cheap_model=CHEAP, full_model=FULL, verifier=_unsure, params=params,
    )
    for call in provider.seen:
        assert {k: call[k] for k in params} == params


def _anthropic_sdk(seen: dict[str, Any]) -> Any:
    def create(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(content=[], usage=SimpleNamespace(), stop_reason="end_turn")

    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_anthropic_honors_max_tokens_and_reports_ignored_temperature() -> None:
    seen: dict[str, Any] = {}
    resp = AnthropicProvider(client=_anthropic_sdk(seen)).complete(
        model=FULL, system=None, messages=MSGS, max_tokens=4000, temperature=0.2
    )
    assert seen["max_tokens"] == 4000
    assert "temperature" not in seen
    assert resp.ignored_params == ["temperature"]


def test_anthropic_rejects_response_format_it_cannot_honor() -> None:
    with pytest.raises(ValueError) as err:
        AnthropicProvider(client=_anthropic_sdk({})).complete(
            model=FULL, system=None, messages=MSGS, response_format={"type": "json_object"}
        )
    assert err.value.status_code == 400  # type: ignore[attr-defined]


def test_openai_forwards_settings() -> None:
    seen: dict[str, Any] = {}

    def create(**kwargs: Any) -> Any:
        seen.update(kwargs)
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None
        )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    OpenAIProvider(client=sdk).complete(
        model="gpt", system=None, messages=MSGS, max_tokens=4000, temperature=0.2,
        response_format={"type": "json_object"},
    )
    assert (seen["max_tokens"], seen["temperature"]) == (4000, 0.2)
    assert seen["response_format"] == {"type": "json_object"}


def test_gateway_default_output_cap_is_not_512(monkeypatch) -> None:
    from agentfold.gateway import __main__ as launcher

    built: dict[str, Any] = {}
    monkeypatch.setattr(
        "agentfold.llm.anthropic.AnthropicProvider",
        lambda **kw: built.update(kw),
    )
    launcher._build_provider("anthropic")
    assert built["max_tokens"] >= 4096


# 3. monthly cap -------------------------------------------------------------


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_spend_resets_each_month(tmp_path, kind: str) -> None:
    now = [datetime(2026, 11, 30, tzinfo=UTC)]
    clock = lambda: now[0]  # noqa: E731
    store = (
        InMemoryBudgetStore(clock=clock)
        if kind == "memory"
        else SqliteBudgetStore(tmp_path / "b.db", clock=clock)
    )
    store.add("k", 5.0)
    assert store.exhausted("k", 5.0)
    now[0] = datetime(2026, 12, 1, tzinfo=UTC)
    assert store.spent("k") == 0.0
    assert not store.exhausted("k", 5.0)


def test_old_lifetime_table_counts_toward_current_month(tmp_path) -> None:
    path = tmp_path / "b.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE spend (key TEXT PRIMARY KEY, usd REAL NOT NULL)")
        conn.execute("INSERT INTO spend VALUES ('k', 3.5)")
    conn.close()
    store = SqliteBudgetStore(path)
    assert store.spent("k") == 3.5
    store.close()
    assert SqliteBudgetStore(path).spent("k") == 3.5  # migrated once, not doubled


# 4. no plaintext keys in errors ----------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"route": "nope"},
        {"route": "r", "mode": "x"},
        {"route": "r", "on_cap": "x"},
        {"route": "r", "min_agreement": 2},
        {"route": "r", "monitor_sample": 2},
    ],
)
def test_config_errors_never_print_the_key(bad: dict[str, Any]) -> None:
    secret = "sk-live-SUPERSECRET-1234567890"
    with pytest.raises(ValueError) as err:
        GatewayConfig.from_dict(
            {"routes": {"r": {"cheap": CHEAP, "full": FULL}}, "keys": {secret: bad}}
        )
    assert "SUPERSECRET" not in str(err.value)


# 5. multimodal parts are refused, not dropped -----------------------------------


@pytest.mark.parametrize("kind", ["image_url", "input_audio", "file"])
def test_unsupported_content_parts_are_rejected(kind: str) -> None:
    content = [{"type": "text", "text": "what is this?"}, {"type": kind, kind: {}}]
    with pytest.raises(ValueError, match=kind):
        openai_to_internal({"messages": [{"role": "user", "content": content}]})


# 6. optional/cheap failures ------------------------------------------------------


class _FailModel(FakeLLM):
    def __init__(self, bad: str) -> None:
        super().__init__()
        self.bad = bad

    def complete(self, *, model: str, **kwargs: Any):
        if model == self.bad:
            raise RuntimeError("429")
        return super().complete(model=model, **kwargs)


def _route(tmp_path, provider: Any, **kwargs: Any):
    client = BudgetedClient(provider, log_path=tmp_path / "l.jsonl", max_usd=100)
    kwargs.setdefault("verifier", _ok)
    return route_call(
        client, system=None, messages=MSGS, has_tools=False,
        cheap_model=CHEAP, full_model=FULL, **kwargs,
    )


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_cheap_failure_falls_back_to_full(tmp_path, mode: str) -> None:
    res = _route(tmp_path, _FailModel(CHEAP), mode=mode)
    assert res.tier == "full"
    assert res.reason.startswith("cheap-error")


def _broken_judge(_q: str, _c: str, _f: str):
    raise RuntimeError("judge down")


def test_shadow_survives_judge_failure(tmp_path) -> None:
    res = _route(tmp_path, FakeLLM(), mode="shadow", agreement=_broken_judge)
    assert res.tier == "full"
    assert res.would_be_agree is None


def test_monitored_request_survives_judge_or_full_failure(tmp_path) -> None:
    res = _route(tmp_path, FakeLLM(), mode="active", monitor=True, agreement=_broken_judge)
    assert (res.tier, res.monitored_agree) == ("cheap", None)
    res = _route(tmp_path, _FailModel(FULL), mode="active", monitor=True)
    assert res.tier == "cheap"


def test_failed_escalation_reports_spend_already_incurred(tmp_path) -> None:
    with pytest.raises(RuntimeError) as err:
        _route(tmp_path, _FailModel(FULL), mode="active", verifier=_unsure)
    assert err.value.partial_cost_usd > 0  # type: ignore[attr-defined]


# 7. agreement judge -------------------------------------------------------------


@pytest.mark.parametrize(
    ("cheap", "full"),
    [
        ("4", "42"),
        ("no", "I do not know"),
        ("42", "The answer is 4"),
        ("Paris", "It is not Paris"),
        ("art", "Paris is the start"),
    ],
)
def test_heuristic_agreement_rejects_false_matches(cheap: str, full: str) -> None:
    assert not make_heuristic_agreement()("q", cheap, full).agree


@pytest.mark.parametrize(
    ("cheap", "full"),
    [
        ("Paris", "The capital is Paris."),
        ("4", "The answer is 4.0"),
        ("Yes", "Yes, it does."),
        ("1,000", "1000"),
    ],
)
def test_heuristic_agreement_keeps_true_matches(cheap: str, full: str) -> None:
    assert make_heuristic_agreement()("q", cheap, full).agree


# 8-10. importer and compile -----------------------------------------------------


class _State(TypedDict, total=False):
    log: Annotated[list, operator.add]


def _graph():
    lg = pytest.importorskip("langgraph.graph")
    g = lg.StateGraph(_State)
    for name in ("a", "b", "c"):
        g.add_node(name, lambda s: {"log": ["x"]}, metadata={"model": CHEAP})
    g.add_edge(lg.START, "a")
    return g, lg.END


def test_static_plus_conditional_edge_is_refused() -> None:
    from agentfold.importers.langgraph import import_graph
    from agentfold.ir import UnsupportedGraph

    g, end = _graph()
    g.add_edge("a", "b")
    g.add_conditional_edges("a", lambda s: "c", {"c": "c"})
    g.add_edge("b", end)
    g.add_edge("c", end)
    with pytest.raises(UnsupportedGraph, match="'a'"):
        import_graph(g)


def test_async_router_is_refused() -> None:
    from agentfold.importers.langgraph import import_graph
    from agentfold.ir import UnsupportedGraph

    async def route(_state):
        return "b"

    g, end = _graph()
    g.add_conditional_edges("a", route, {"b": "b", "c": "c"})
    g.add_edge("b", end)
    g.add_edge("c", end)
    with pytest.raises(UnsupportedGraph, match="async"):
        import_graph(g)


def _hitl_graph():
    from langgraph.checkpoint.memory import MemorySaver

    g, end = _graph()
    g.add_edge("a", "b")
    g.add_edge("b", "c")
    g.add_edge("c", end)
    return g.compile(checkpointer=MemorySaver(), interrupt_before=["c"])


def test_compile_never_skips_a_human_approval_step(tmp_path) -> None:
    from agentfold.analyze import analyze_graph
    from agentfold.compile import compile, compile_from_analysis
    from agentfold.importers.langgraph import import_graph

    app = _hitl_graph()
    client = BudgetedClient(FakeLLM(), log_path=tmp_path / "l.jsonl", max_usd=100)
    with pytest.raises(ValueError, match="human"):
        compile_from_analysis(analyze_graph(app), client)
    with pytest.raises(ValueError, match="human"):
        compile(import_graph(app), client)
