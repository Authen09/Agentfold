"""Tavily web search for the budget spike's ReAct solver.

Phase 0 used smolagents' free (scraped) DuckDuckGo tool, which rate-limited under
the survey's burst of queries — 29 refusals/timeouts logged — injecting variance
that confounds Acc@B (see docs/budget_phase0.md). Tavily is a keyed search API
built for agents: reliable and free-tier-covered for the spike.

The HTTP core (``tavily_search``) is pure and offline-testable: the POST and the
sleep are injected, so retry/backoff and parsing are tested without network or
smolagents. The smolagents ``Tool`` wrapper is built lazily in ``make_tavily_tool``
so importing this module (and the test suite) needs neither smolagents nor a key.

Search is NOT an LLM call, so it does not go through ``BudgetedClient`` — it has its
own free Tavily quota; only the agent's model calls are metered against budget B.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

TAVILY_URL = "https://api.tavily.com/search"

# post(url, headers, json_body, timeout) -> parsed JSON dict
PostFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _default_post(url: str, headers: dict[str, str], body: dict[str, Any],
                  timeout: float) -> dict[str, Any]:
    import requests  # lazy; bundles certifi so TLS verifies cleanly

    resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def tavily_search(
    query: str,
    *,
    api_key: str,
    max_results: int = 5,
    timeout: float = 30.0,
    max_retries: int = 2,
    post: PostFn = _default_post,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, str]]:
    """Search the web via Tavily; retry with capped exponential backoff on failure.

    Returns a list of ``{title, url, content}``. Raises ``RuntimeError`` only after
    all attempts fail (so a single flaky call does not abort an agent run silently).
    """
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {"query": query, "max_results": max_results}
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            data = post(TAVILY_URL, headers, body, timeout)
            return [
                {"title": str(r.get("title", "")), "url": str(r.get("url", "")),
                 "content": str(r.get("content", ""))}
                for r in data.get("results", [])
            ]
        except Exception as e:  # noqa: BLE001 — retry any transient failure
            last_err = e
            if attempt < max_retries:
                sleep(min(2.0 ** attempt, 4.0))
    raise RuntimeError(f"tavily search failed after {max_retries + 1} attempts: {last_err}")


def format_results(results: list[dict[str, str]]) -> str:
    """Render results as the plain text the agent reads."""
    if not results:
        return "No results found."
    return "\n\n".join(f"[{r['title']}]({r['url']})\n{r['content']}" for r in results)


def make_tavily_tool(*, api_key: str | None = None, max_results: int = 5) -> Any:
    """Build a smolagents ``Tool`` (named ``web_search``) backed by Tavily.

    smolagents is imported lazily. ``api_key`` defaults to ``TAVILY_API_KEY``.
    """
    resolved = api_key or os.environ.get("TAVILY_API_KEY")
    if not resolved:
        raise RuntimeError("TAVILY_API_KEY not set (put it in .env or the environment)")
    key: str = resolved

    from smolagents import Tool  # lazy

    class TavilyTool(Tool):
        name = "web_search"
        description = (
            "Search the web for a query and return the top results "
            "(title, url, and a content snippet)."
        )
        inputs = {"query": {"type": "string", "description": "The search query to perform."}}
        output_type = "string"

        def forward(self, query: str) -> str:  # noqa: D102
            return format_results(tavily_search(query, api_key=key, max_results=max_results))

    return TavilyTool()
