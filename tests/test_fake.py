"""FakeLLM behavior, especially its simulated prompt caching."""

from __future__ import annotations

from agentfold.llm.fake import FakeLLM, approx_tokens


def _msgs(*contents: str) -> list[dict]:
    roles = ["user", "assistant"]
    return [{"role": roles[i % 2], "content": c} for i, c in enumerate(contents)]


def test_uncached_counts_full_input() -> None:
    fake = FakeLLM()
    system = "S" * 400  # ~100 tokens
    msgs = _msgs("U" * 400, "A" * 400, "U" * 40)
    r = fake.complete(model="m", system=system, messages=msgs, cache=False)
    assert r.usage.cache_read_tokens == 0
    assert r.usage.cache_write_tokens == 0
    # full input = prefix + last
    expected_prefix = approx_tokens(system + "\n" + "U" * 400 + "\n" + "A" * 400)
    assert r.usage.input_tokens == expected_prefix + approx_tokens("U" * 40)


def test_second_identical_cached_prefix_is_a_cache_read() -> None:
    fake = FakeLLM()
    system = "S" * 4000
    msgs = _msgs("U" * 4000, "A" * 4000, "question")

    first = fake.complete(model="m", system=system, messages=msgs, cache=True)
    # First sight: prefix is written to cache, not read.
    assert first.usage.cache_write_tokens > 0
    assert first.usage.cache_read_tokens == 0

    second = fake.complete(model="m", system=system, messages=msgs, cache=True)
    # Same prefix again: served from cache.
    assert second.usage.cache_read_tokens == first.usage.cache_write_tokens
    assert second.usage.cache_write_tokens == 0
    # Only the final message is fresh input.
    assert second.usage.input_tokens == approx_tokens("question")


def test_different_prefixes_do_not_hit_cache() -> None:
    """Separate-agent-calls pattern: differing prefixes => no cache reuse."""
    fake = FakeLLM()
    a = fake.complete(model="m", system="agent-A sys", messages=_msgs("ctx", "x"), cache=True)
    b = fake.complete(model="m", system="agent-B sys", messages=_msgs("ctx", "x"), cache=True)
    assert a.usage.cache_read_tokens == 0
    assert b.usage.cache_read_tokens == 0


def test_deterministic_text() -> None:
    fake = FakeLLM()
    r1 = fake.complete(model="m", system=None, messages=_msgs("hello"), cache=False)
    r2 = fake.complete(model="m", system=None, messages=_msgs("hello"), cache=False)
    assert r1.text == r2.text


def test_emits_tool_call_when_tools_present() -> None:
    fake = FakeLLM()
    resp = fake.complete(
        model="claude-haiku-5-5", system=None, messages=_msgs("weather?"),
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    assert resp.text == ""
    assert resp.finish_reason == "tool_calls"
    assert resp.tool_calls is not None
    assert resp.tool_calls[0]["function"]["name"] == "get_weather"


def test_no_tool_calls_without_tools() -> None:
    resp = FakeLLM().complete(model="m", system=None, messages=_msgs("x"))
    assert resp.tool_calls is None
    assert resp.finish_reason == "stop"
