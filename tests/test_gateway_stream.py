"""G1 SSE rendering: buffered answer -> OpenAI chat.completion.chunk stream."""

from __future__ import annotations

import json

from agentfold.gateway.stream import _content_pieces, sse_stream


def _parse(events: list[str]) -> list:
    out = []
    for e in events:
        assert e.startswith("data: ") and e.endswith("\n\n")
        body = e[len("data: "):].strip()
        if body == "[DONE]":
            out.append("[DONE]")
        else:
            out.append(json.loads(body))
    return out


def test_content_pieces_reassemble() -> None:
    text = "the quick brown fox jumps over the lazy dog " * 5
    pieces = _content_pieces(text)
    assert len(pieces) > 1
    assert " ".join(p.strip() for p in " ".join(pieces).split()) == " ".join(text.split())


def test_short_text_single_piece() -> None:
    assert _content_pieces("hi") == ["hi"]
    assert _content_pieces("") == []


def test_sse_stream_shape_and_done() -> None:
    events = _parse(
        list(sse_stream("hello world", model="agentfold-auto", request_id="x", created=1))
    )
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    # First chunk is the role delta.
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["id"] == "x" and c["created"] == 1 for c in chunks)
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "hello world"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_sse_stream_usage_chunk() -> None:
    usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    events = _parse(list(sse_stream("hi", model="m", usage=usage)))
    assert events[-1] == "[DONE]"
    usage_chunks = [c for c in events[:-1] if isinstance(c, dict) and c.get("usage")]
    assert usage_chunks[-1]["usage"]["total_tokens"] == 4
    assert usage_chunks[-1]["choices"] == []


def test_sse_stream_no_usage_chunk_by_default() -> None:
    events = _parse(list(sse_stream("hi", model="m")))
    assert not any(isinstance(c, dict) and c.get("usage") for c in events[:-1])


def test_sse_stream_tool_calls() -> None:
    tc = [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    events = _parse(list(sse_stream("", model="m", tool_calls=tc, finish_reason="tool_calls")))
    assert events[-1] == "[DONE]"
    deltas = [
        c["choices"][0]["delta"]["tool_calls"]
        for c in events[:-1]
        if isinstance(c, dict) and "tool_calls" in c["choices"][0]["delta"]
    ]
    assert deltas[0][0]["function"]["name"] == "f"
    assert deltas[0][0]["index"] == 0
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
