"""AnthropicProvider adapter tests using an injected recording client (no SDK,
no network, no key). Verifies the request kwargs the adapter builds."""

from __future__ import annotations

from agentfold.llm.anthropic import AnthropicProvider


class _Usage:
    input_tokens = 10
    cache_read_input_tokens = 0
    cache_creation_input_tokens = 0
    output_tokens = 5


class _Block:
    type = "text"
    text = "FIRST"


class _Resp:
    content = [_Block()]
    usage = _Usage()


class _RecorderClient:
    def __init__(self) -> None:
        self.last_kwargs: dict | None = None
        self.messages = self

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _Resp()


def _call(provider: AnthropicProvider, model: str) -> dict:
    provider.complete(model=model, system="s", messages=[{"role": "user", "content": "x"}])
    assert provider._client.last_kwargs is not None
    return provider._client.last_kwargs


def test_thinking_off_is_model_aware() -> None:
    p = AnthropicProvider(thinking=False, client=_RecorderClient())
    # Haiku accepts the plain disabled token...
    assert _call(p, "claude-haiku-5-5")["thinking"] == {"type": "disabled"}
    # ...Sonnet/Opus 5.x require between_tools to run without pre-response thinking.
    assert _call(p, "claude-sonnet-5-5")["thinking"] == {"type": "between_tools"}
    assert _call(p, "claude-opus-5-5")["thinking"] == {"type": "between_tools"}


def test_thinking_on_is_adaptive() -> None:
    p = AnthropicProvider(thinking=True, client=_RecorderClient())
    assert _call(p, "claude-sonnet-5-5")["thinking"] == {"type": "adaptive"}
    assert _call(p, "claude-haiku-5-5")["thinking"] == {"type": "adaptive"}


def test_cache_control_only_when_requested() -> None:
    p = AnthropicProvider(client=_RecorderClient())
    p.complete(model="claude-haiku-5-5", system="s", messages=[{"role": "user", "content": "x"}])
    assert "cache_control" not in p._client.last_kwargs
    p.complete(
        model="claude-haiku-5-5", system="s",
        messages=[{"role": "user", "content": "x"}], cache=True,
    )
    assert p._client.last_kwargs["cache_control"] == {"type": "ephemeral"}


def test_timeout_and_retries_stored() -> None:
    p = AnthropicProvider(timeout=30.0, max_retries=2, client=_RecorderClient())
    assert p.timeout == 30.0
    assert p.max_retries == 2
