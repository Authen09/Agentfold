"""Tavily search core: parsing, retry/backoff, formatting (offline, injected HTTP)."""
from __future__ import annotations

from typing import Any

import pytest

from agentfold.budget import search as s


def _resp(*titles: str) -> dict[str, Any]:
    return {"results": [{"title": t, "url": f"http://x/{t}", "content": f"body {t}"}
                        for t in titles]}


def test_tavily_search_parses_results() -> None:
    def post(url: str, headers: dict, body: dict, timeout: float) -> dict:
        assert url == s.TAVILY_URL
        assert headers["Authorization"] == "Bearer tvly-KEY"
        assert body["query"] == "q" and body["max_results"] == 3
        return _resp("A", "B")

    out = s.tavily_search("q", api_key="tvly-KEY", max_results=3, post=post, sleep=lambda _: None)
    assert out == [
        {"title": "A", "url": "http://x/A", "content": "body A"},
        {"title": "B", "url": "http://x/B", "content": "body B"},
    ]


def test_tavily_search_retries_then_succeeds() -> None:
    calls = {"n": 0}
    slept: list[float] = []

    def flaky_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise ConnectionError("refused")
        return _resp("OK")

    out = s.tavily_search("q", api_key="k", max_retries=2, post=flaky_post, sleep=slept.append)
    assert [r["title"] for r in out] == ["OK"]
    assert calls["n"] == 3  # two failures + one success
    assert len(slept) == 2  # backed off before each retry


def test_tavily_search_raises_after_exhausting_retries() -> None:
    def always_fail(url: str, headers: dict, body: dict, timeout: float) -> dict:
        raise TimeoutError("timeout")

    with pytest.raises(RuntimeError, match="tavily search failed"):
        s.tavily_search("q", api_key="k", max_retries=2, post=always_fail, sleep=lambda _: None)


def test_format_results() -> None:
    assert s.format_results([]) == "No results found."
    txt = s.format_results([{"title": "T", "url": "U", "content": "C"}])
    assert "T" in txt and "U" in txt and "C" in txt


def test_make_tavily_tool_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
        s.make_tavily_tool()
