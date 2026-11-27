"""GeminiProvider — reuses the OpenAI adapter against Google's compat endpoint."""

from __future__ import annotations

from agentfold.llm.gemini import GEMINI_OPENAI_BASE, GeminiProvider

# Reuse the fake OpenAI SDK client shape from the OpenAI provider tests.
from tests.test_openai_provider import _Choice, _FakeClient, _Msg, _Resp


def test_gemini_parses_like_openai() -> None:
    p = GeminiProvider(client=_FakeClient(_Resp(_Choice(_Msg(content="bonjour"), "stop"))))
    r = p.complete(
        model="gemini-2.5-flash", system="s", messages=[{"role": "user", "content": "x"}]
    )
    assert r.text == "bonjour"
    assert r.finish_reason == "stop"
    # usage mapping is inherited from OpenAIProvider.
    assert r.usage.output_tokens == 5


def test_gemini_base_url_constant() -> None:
    # Sanity: the compat endpoint is Google's, not api.openai.com.
    assert GEMINI_OPENAI_BASE.startswith("https://generativelanguage.googleapis.com")
    assert GEMINI_OPENAI_BASE.endswith("/openai/")


def test_openai_provider_accepts_base_url_and_key() -> None:
    # The plumbing GeminiProvider relies on: base_url/api_key reach the SDK.
    import openai

    captured = {}

    class _SpySDK:
        def __init__(self, **kw):
            captured.update(kw)
            self.chat = None

    orig = openai.OpenAI
    openai.OpenAI = _SpySDK  # type: ignore[assignment]
    try:
        from agentfold.llm.openai import OpenAIProvider

        OpenAIProvider(base_url="http://x/v1", api_key="k-123")
    finally:
        openai.OpenAI = orig  # type: ignore[assignment]
    assert captured["base_url"] == "http://x/v1"
    assert captured["api_key"] == "k-123"
