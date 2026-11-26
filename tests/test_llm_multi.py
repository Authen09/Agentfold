"""MultiProvider: dispatch each call to the provider that owns its model."""

from __future__ import annotations

import pytest

from agentfold.llm.fake import FakeLLM
from agentfold.llm.multi import MultiProvider

MSGS = [{"role": "user", "content": "x"}]


def _mp(default=None):
    a, b = FakeLLM(), FakeLLM()
    mp = MultiProvider(
        {"anthropic": a, "openai": b},
        {"claude-haiku-5-5": "anthropic", "gpt-x": "openai"},
        default=default,
    )
    return mp, a, b


def test_dispatch_by_model() -> None:
    mp, a, b = _mp()
    mp.complete(model="claude-haiku-5-5", system=None, messages=MSGS)
    assert (a.calls, b.calls) == (1, 0)
    mp.complete(model="gpt-x", system=None, messages=MSGS)
    assert (a.calls, b.calls) == (1, 1)


def test_unknown_model_without_default_raises() -> None:
    mp, _a, _b = _mp()
    with pytest.raises(KeyError):
        mp.complete(model="mystery", system=None, messages=MSGS)


def test_default_provider_handles_unmapped() -> None:
    mp, a, _b = _mp(default="anthropic")
    mp.complete(model="mystery", system=None, messages=MSGS)
    assert a.calls == 1


def test_empty_providers_rejected() -> None:
    with pytest.raises(ValueError):
        MultiProvider({}, {})
