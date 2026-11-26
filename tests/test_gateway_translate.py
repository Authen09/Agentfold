"""G0 translate: OpenAI chat request <-> internal messages, and LLMResponse -> OpenAI."""

from __future__ import annotations

from agentfold.gateway.translate import (
    extract_tool_choice,
    extract_tools,
    internal_to_openai,
    openai_to_internal,
)
from agentfold.llm.types import LLMResponse, Usage


def test_openai_to_internal_splits_system_and_turns() -> None:
    body = {
        "model": "agentfold-auto",
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "2+2?"},
        ],
    }
    system, messages, has_tools, alias, stream = openai_to_internal(body)
    assert system == "be terse"
    assert messages == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "2+2?"},
    ]
    assert has_tools is False
    assert alias == "agentfold-auto"
    assert stream is False


def test_openai_to_internal_flattens_content_parts() -> None:
    body = {
        "model": "m",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "part one"},
                {"type": "text", "text": "part two"},
            ]},
        ],
    }
    system, messages, _, _, _ = openai_to_internal(body)
    assert system is None
    assert messages == [{"role": "user", "content": "part one\npart two"}]


def test_openai_to_internal_detects_tools_and_stream() -> None:
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "stream": True,
    }
    _, _, has_tools, _, stream = openai_to_internal(body)
    assert has_tools is True
    assert stream is True


def test_openai_to_internal_detects_tool_role() -> None:
    body = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "tool", "content": "result"},
        ],
    }
    _, _, has_tools, _, _ = openai_to_internal(body)
    assert has_tools is True


def test_openai_to_internal_rejects_non_dict_message() -> None:
    import pytest

    with pytest.raises(ValueError, match="each message"):
        openai_to_internal({"model": "m", "messages": ["oops"]})


def test_openai_to_internal_rejects_non_list_messages() -> None:
    import pytest

    with pytest.raises(ValueError, match="must be a list"):
        openai_to_internal({"model": "m", "messages": "oops"})


def test_internal_to_openai_shape_and_usage() -> None:
    resp = LLMResponse(
        text="forty-two",
        model="claude-haiku-5-5",
        usage=Usage(input_tokens=10, cache_read_tokens=5, output_tokens=7),
    )
    out = internal_to_openai(resp, model="agentfold-auto", request_id="chatcmpl-xyz", created=123)
    assert out["id"] == "chatcmpl-xyz"
    assert out["object"] == "chat.completion"
    assert out["created"] == 123
    assert out["model"] == "agentfold-auto"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "forty-two"}
    assert out["choices"][0]["finish_reason"] == "stop"
    # prompt_tokens = all input (incl. cache); completion = output; total = sum.
    assert out["usage"] == {
        "prompt_tokens": 15,
        "completion_tokens": 7,
        "total_tokens": 22,
    }


def test_internal_to_openai_autogenerates_id_and_created() -> None:
    resp = LLMResponse(text="x", model="m", usage=Usage(output_tokens=1))
    out = internal_to_openai(resp, model="m")
    assert out["id"].startswith("chatcmpl-")
    assert isinstance(out["created"], int) and out["created"] > 0


def test_internal_to_openai_carries_tool_calls() -> None:
    tc = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    resp = LLMResponse(
        text="", model="m", usage=Usage(output_tokens=1),
        tool_calls=tc, finish_reason="tool_calls",
    )
    out = internal_to_openai(resp, model="agentfold-auto")
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == tc
    assert choice["message"]["content"] is None  # empty text -> null, OpenAI-style


def test_extract_tools_from_tools_field() -> None:
    body = {"tools": [{"type": "function", "function": {"name": "f"}}]}
    assert extract_tools(body) == [{"type": "function", "function": {"name": "f"}}]


def test_extract_tools_normalizes_legacy_functions() -> None:
    body = {"functions": [{"name": "f", "parameters": {}}]}
    tools = extract_tools(body)
    assert tools == [{"type": "function", "function": {"name": "f", "parameters": {}}}]


def test_extract_tools_none_when_absent() -> None:
    assert extract_tools({"messages": []}) is None


def test_extract_tool_choice() -> None:
    assert extract_tool_choice({"tool_choice": "required"}) == "required"
    assert extract_tool_choice({"function_call": "auto"}) == "auto"  # legacy
    assert extract_tool_choice({"messages": []}) is None


def test_openai_to_internal_preserves_tool_calls_and_results() -> None:
    body = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "15C sunny"},
        ],
    }
    _system, messages, has_tools, _alias, _stream = openai_to_internal(body)
    assert has_tools is True
    # Assistant tool_calls preserved on the turn.
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["id"] == "c1"
    # Tool result preserved (not dropped) with its call id.
    assert messages[2] == {"role": "tool", "content": "15C sunny", "tool_call_id": "c1"}
