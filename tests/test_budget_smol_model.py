"""Budget spike — the BudgetedClient <-> smolagents adapter (offline, no smolagents).

Covers message translation, the metered call, and the budget backstop invariant. The
smolagents Model subclass itself is only built in make_budgeted_model (lazy import), so
these tests run without smolagents installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentfold.budget import smol_model as sm
from agentfold.llm.client import BudgetedClient
from agentfold.llm.types import BudgetExceeded, LLMResponse, Usage

# --- message translation ------------------------------------------------------


def test_to_provider_messages_system_and_roles() -> None:
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "tool-response", "content": "T1"},  # -> user
    ]
    system, turns = sm.to_provider_messages(msgs)
    assert system == "SYS"
    assert turns == [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "T1"},
    ]


def test_to_provider_messages_merges_consecutive_same_role() -> None:
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},  # merges with previous user turn
        {"role": "assistant", "content": "c"},
        {"role": "tool-call", "content": "d"},  # assistant, merges
    ]
    system, turns = sm.to_provider_messages(msgs)
    assert system is None
    assert turns == [
        {"role": "user", "content": "a\nb"},
        {"role": "assistant", "content": "c\nd"},
    ]


def test_to_provider_messages_flattens_block_content_and_joins_system() -> None:
    msgs = [
        {"role": "system", "content": "S1"},
        {"role": "system", "content": "S2"},
        {"role": "user", "content": [{"type": "text", "text": "hello"},
                                     {"type": "image", "url": "x"},  # non-text dropped
                                     {"type": "text", "text": "world"}]},
    ]
    system, turns = sm.to_provider_messages(msgs)
    assert system == "S1\n\nS2"
    assert turns == [{"role": "user", "content": "hello\nworld"}]


class _Role:
    """Mimics smolagents' MessageRole (a str enum exposing .value)."""

    def __init__(self, value: str) -> None:
        self.value = value


class _Msg:
    def __init__(self, role: _Role, content: Any) -> None:
        self.role = role
        self.content = content


def test_to_provider_messages_duck_types_objects() -> None:
    msgs = [
        _Msg(_Role("system"), "S"),
        _Msg(_Role("user"), "U"),
    ]
    system, turns = sm.to_provider_messages(msgs)
    assert system == "S"
    assert turns == [{"role": "user", "content": "U"}]


# --- metered call -------------------------------------------------------------


class _Script:
    """Records what it received and returns a fixed-usage response."""

    def __init__(self, usage: Usage) -> None:
        self.usage = usage
        self.last_system: str | None = None
        self.last_messages: Any = None

    def complete(self, *, model: str, system: str | None, messages: Any,
                 cache: bool = False) -> LLMResponse:
        self.last_system = system
        self.last_messages = messages
        return LLMResponse(text="ANSWER", model=model, usage=self.usage)


def test_budgeted_generate_routes_and_meters(tmp_path: Path) -> None:
    script = _Script(Usage(input_tokens=100, output_tokens=20))
    client = BudgetedClient(script, max_usd=1.0, log_path=tmp_path / "r.jsonl")
    resp = sm.budgeted_generate(
        client, "claude-haiku-5-5",
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}],
        label="budget:test",
    )
    assert resp.text == "ANSWER"
    # translation reached the provider
    assert script.last_system == "S"
    assert script.last_messages == [{"role": "user", "content": "Q"}]
    # metered: one logged call with positive cost
    assert client.n_calls == 1
    assert client.spent_usd > 0
    assert (tmp_path / "r.jsonl").read_text().count("\n") == 1


class _StopRecorder:
    """Records stop_sequences it receives (accepts the optional kwarg)."""

    def __init__(self) -> None:
        self.last_stop: Any = "UNSET"

    def complete(self, *, model: str, system: str | None, messages: Any,
                 cache: bool = False, stop_sequences: Any = None) -> LLMResponse:
        self.last_stop = stop_sequences
        return LLMResponse(text="A", model=model, usage=Usage(input_tokens=1, output_tokens=1))


def test_budgeted_generate_forwards_stop_sequences(tmp_path: Path) -> None:
    rec = _StopRecorder()
    client = BudgetedClient(rec, max_usd=1.0, log_path=tmp_path / "r.jsonl")
    sm.budgeted_generate(
        client, "claude-haiku-5-5", [{"role": "user", "content": "Q"}],
        stop_sequences=["</code>"],
    )
    assert rec.last_stop == ["</code>"]


def test_budgeted_generate_without_stop_sequences_passes_none(tmp_path: Path) -> None:
    rec = _StopRecorder()
    client = BudgetedClient(rec, max_usd=1.0, log_path=tmp_path / "r.jsonl")
    sm.budgeted_generate(client, "claude-haiku-5-5", [{"role": "user", "content": "Q"}])
    assert rec.last_stop is None


# --- budget backstop invariant (the board's #1 condition) ---------------------


def test_budget_backstop_halts_the_run(tmp_path: Path) -> None:
    # each call is expensive; the cap must stop the run (best-effort-with-backstop).
    script = _Script(Usage(input_tokens=1_000_000, output_tokens=200_000))
    client = BudgetedClient(script, max_usd=0.05, log_path=tmp_path / "r.jsonl")
    msgs = [{"role": "user", "content": "Q"}]

    calls_made = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(1000):
            sm.budgeted_generate(client, "claude-haiku-5-5", msgs)
            calls_made += 1
    # it stopped, and it stopped promptly (the cap is small vs per-call cost)
    assert client.spent_usd >= client.max_usd
    assert client.n_calls == calls_made + 1  # the tripping call ran then raised

    # once tripped, no further call is even started (pre-call gate)
    before = client.n_calls
    with pytest.raises(BudgetExceeded, match="cap reached before call"):
        sm.budgeted_generate(client, "claude-haiku-5-5", msgs)
    assert client.n_calls == before  # no new provider call happened


# --- lazy-import boundary -----------------------------------------------------


def test_make_budgeted_model_requires_smolagents(tmp_path: Path) -> None:
    # The module imports fine without smolagents; only make_budgeted_model needs it.
    client = BudgetedClient(_Script(Usage()), max_usd=1.0, log_path=tmp_path / "r.jsonl")
    try:
        import smolagents  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            sm.make_budgeted_model(client, "claude-haiku-5-5")
    else:
        model = sm.make_budgeted_model(client, "claude-haiku-5-5")
        assert hasattr(model, "generate")
