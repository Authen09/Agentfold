"""OpenAIProvider adapter tests using an injected fake SDK client (no SDK/network/key)."""

from __future__ import annotations

from agentfold.llm.openai import OpenAIProvider


class _Fn:
    def __init__(self, name, args):
        self.name = name
        self.arguments = args


class _TC:
    def __init__(self, id, name, args):
        self.id = id
        self.type = "function"
        self.function = _Fn(name, args)


class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, msg, finish):
        self.message = msg
        self.finish_reason = finish


class _Details:
    cached_tokens = 2


class _Usage:
    prompt_tokens = 10
    completion_tokens = 5
    prompt_tokens_details = _Details()


class _Resp:
    def __init__(self, choice, usage=None):
        self.choices = [choice]
        self.usage = usage or _Usage()


class _Completions:
    def __init__(self, outer):
        self._outer = outer

    def create(self, **kwargs):
        self._outer.last_kwargs = kwargs
        return self._outer.resp


class _Chat:
    def __init__(self, outer):
        self.completions = _Completions(outer)


class _FakeClient:
    def __init__(self, resp):
        self.resp = resp
        self.last_kwargs = None
        self.chat = _Chat(self)


def _provider(resp):
    return OpenAIProvider(client=_FakeClient(resp))


def test_text_response_and_usage_mapping() -> None:
    p = _provider(_Resp(_Choice(_Msg(content="hi there"), "stop")))
    r = p.complete(model="gpt-x", system="be terse", messages=[{"role": "user", "content": "x"}])
    assert r.text == "hi there"
    assert r.finish_reason == "stop"
    assert r.tool_calls is None
    # cached_tokens -> cache_read; input = prompt - cached.
    assert r.usage.input_tokens == 8
    assert r.usage.cache_read_tokens == 2
    assert r.usage.output_tokens == 5


def test_system_prepended_and_tools_forwarded() -> None:
    p = _provider(_Resp(_Choice(_Msg(content="ok"), "stop")))
    tools = [{"type": "function", "function": {"name": "g"}}]
    p.complete(
        model="gpt-x", system="sys", messages=[{"role": "user", "content": "x"}],
        tools=tools, tool_choice="auto",
    )
    kw = p._client.last_kwargs
    assert kw["messages"][0] == {"role": "system", "content": "sys"}
    assert kw["messages"][1] == {"role": "user", "content": "x"}
    assert kw["tools"] == tools
    assert kw["tool_choice"] == "auto"


def test_tool_calls_parsed() -> None:
    msg = _Msg(content=None, tool_calls=[_TC("call_1", "get_weather", '{"city":"Paris"}')])
    p = _provider(_Resp(_Choice(msg, "tool_calls")))
    r = p.complete(model="gpt-x", system=None, messages=[{"role": "user", "content": "x"}])
    assert r.finish_reason == "tool_calls"
    assert r.tool_calls[0]["id"] == "call_1"
    assert r.tool_calls[0]["function"]["name"] == "get_weather"
    assert r.tool_calls[0]["function"]["arguments"] == '{"city":"Paris"}'
