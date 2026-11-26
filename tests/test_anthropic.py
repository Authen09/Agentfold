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


def test_stop_sequences_forwarded_when_present() -> None:
    # smolagents' CodeAgent passes stop sequences (e.g. the code-block terminator);
    # the adapter must forward them so generation stops cleanly instead of running on.
    p = AnthropicProvider(client=_RecorderClient())
    p.complete(
        model="claude-sonnet-5-5", system="s",
        messages=[{"role": "user", "content": "x"}],
        stop_sequences=["</code>", "Observation:"],
    )
    assert p._client.last_kwargs["stop_sequences"] == ["</code>", "Observation:"]


def test_stop_sequences_omitted_when_none_or_empty_and_filtered() -> None:
    p = AnthropicProvider(client=_RecorderClient())
    # default: nothing sent
    p.complete(model="claude-haiku-5-5", system="s",
               messages=[{"role": "user", "content": "x"}])
    assert "stop_sequences" not in p._client.last_kwargs
    # empty list: nothing sent
    p.complete(model="claude-haiku-5-5", system="s",
               messages=[{"role": "user", "content": "x"}], stop_sequences=[])
    assert "stop_sequences" not in p._client.last_kwargs
    # empties filtered out; >4 capped to the API's limit of 4
    p.complete(model="claude-haiku-5-5", system="s",
               messages=[{"role": "user", "content": "x"}],
               stop_sequences=["", "a", "b", "c", "d", "e"])
    assert p._client.last_kwargs["stop_sequences"] == ["a", "b", "c", "d"]


class _ToolUseBlock:
    type = "tool_use"
    id = "tu_1"
    name = "get_weather"
    input = {"city": "Paris"}


class _ToolResp:
    content = [_ToolUseBlock()]
    usage = _Usage()
    stop_reason = "tool_use"


class _ToolRecorder:
    def __init__(self) -> None:
        self.last_kwargs: dict | None = None
        self.messages = self

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _ToolResp()


def test_tools_translated_to_anthropic_schema() -> None:
    p = AnthropicProvider(client=_RecorderClient())
    p.complete(
        model="claude-sonnet-5-5", system="s",
        messages=[{"role": "user", "content": "x"}],
        tools=[{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "look up weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }],
    )
    tool = p._client.last_kwargs["tools"][0]
    assert tool["name"] == "get_weather"
    assert tool["description"] == "look up weather"
    assert tool["input_schema"]["properties"]["city"]["type"] == "string"


def test_tool_use_block_becomes_openai_tool_calls() -> None:
    import json

    p = AnthropicProvider(client=_ToolRecorder())
    resp = p.complete(
        model="claude-sonnet-5-5", system="s",
        messages=[{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    assert resp.finish_reason == "tool_calls"
    assert resp.tool_calls is not None
    call = resp.tool_calls[0]
    assert call["id"] == "tu_1"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


def test_text_response_has_stop_finish_reason() -> None:
    # The plain text recorder has no stop_reason -> defaults to "stop", no tool_calls.
    p = AnthropicProvider(client=_RecorderClient())
    resp = p.complete(
        model="claude-haiku-5-5", system="s", messages=[{"role": "user", "content": "x"}]
    )
    assert resp.finish_reason == "stop"
    assert resp.tool_calls is None


def test_plain_messages_pass_through_unchanged() -> None:
    from agentfold.llm.anthropic import _to_anthropic_messages

    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert _to_anthropic_messages(msgs) == msgs


def test_multi_turn_tool_conversation_translated() -> None:
    from agentfold.llm.anthropic import _to_anthropic_messages

    msgs = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "15C sunny"},
    ]
    out = _to_anthropic_messages(msgs)
    assert out[0] == {"role": "user", "content": "weather in Paris?"}
    # assistant tool_calls -> tool_use block
    assert out[1]["role"] == "assistant"
    tu = out[1]["content"][0]
    assert tu["type"] == "tool_use"
    assert tu["id"] == "call_1" and tu["name"] == "get_weather"
    assert tu["input"] == {"city": "Paris"}
    # tool result -> user message with tool_result block
    assert out[2]["role"] == "user"
    tr = out[2]["content"][0]
    assert tr == {"type": "tool_result", "tool_use_id": "call_1", "content": "15C sunny"}


def test_tool_choice_translation() -> None:
    from agentfold.llm.anthropic import _openai_tool_choice_to_anthropic as f

    assert f(None) is None
    assert f("auto") is None
    assert f("none") is None
    assert f("required") == {"type": "any"}
    assert f({"type": "function", "function": {"name": "g"}}) == {"type": "tool", "name": "g"}


def test_tool_choice_forwarded_in_complete() -> None:
    p = AnthropicProvider(client=_RecorderClient())
    p.complete(
        model="claude-sonnet-5-5", system="s", messages=[{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "g"}}], tool_choice="required",
    )
    assert p._client.last_kwargs["tool_choice"] == {"type": "any"}
