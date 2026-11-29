"""Run the gateway as a server: ``python -m agentfold.gateway``.

Builds an app wired to a real ``BudgetedClient(AnthropicProvider())`` and serves
it with uvicorn, so any OpenAI-compatible client can point ``base_url`` at it.
Config comes from a JSON file argument, or a built-in single-route dev default.

Environment:
  ANTHROPIC_API_KEY   provider key (loaded from .env if present; never logged)
  AGENTFOLD_MAX_USD   hard global spend backstop (BudgetedClient default)
  GATEWAY_MODE        dev default key mode: "active" (default) | "shadow"
  GATEWAY_DEV_KEY     dev default API key (default: sk-agentfold-dev)
  GATEWAY_HOST/PORT   bind address (default 127.0.0.1:8000)

Example:
    export AGENTFOLD_MAX_USD=4
    python -m agentfold.gateway
    curl http://127.0.0.1:8000/v1/chat/completions \
      -H "Authorization: Bearer sk-agentfold-dev" -H "Content-Type: application/json" \
      -d '{"model":"agentfold-auto","messages":[{"role":"user","content":"hi"}]}'
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agentfold.gateway.app import create_app
from agentfold.gateway.config import GatewayConfig


def build_default_config(
    *, mode: str | None = None, dev_key: str | None = None, verifier: str = "binary"
) -> GatewayConfig:
    """A single-route (Haiku cheap / Sonnet full) dev config with one API key."""
    mode = mode or os.environ.get("GATEWAY_MODE", "active")
    dev_key = dev_key or os.environ.get("GATEWAY_DEV_KEY", "sk-agentfold-dev")
    return GatewayConfig.from_dict(
        {
            "routes": {
                "agentfold-auto": {
                    "cheap": "claude-haiku-5-5",
                    "full": "claude-sonnet-5-5",
                    "verifier": verifier,
                }
            },
            "keys": {dev_key: {"mode": mode, "route": "agentfold-auto"}},
        }
    )


def load_config(path: str | Path) -> GatewayConfig:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return GatewayConfig.from_dict(data)


# Output cap when the client sends no max_tokens.
DEFAULT_MAX_TOKENS = 4096


def _build_provider(name: str) -> Any:
    if name == "anthropic":
        from agentfold.llm.anthropic import AnthropicProvider

        return AnthropicProvider(max_tokens=DEFAULT_MAX_TOKENS)
    if name == "openai":
        from agentfold.llm.openai import OpenAIProvider

        return OpenAIProvider(max_tokens=DEFAULT_MAX_TOKENS)
    if name == "gemini":
        from agentfold.llm.gemini import GeminiProvider

        return GeminiProvider(max_tokens=DEFAULT_MAX_TOKENS)
    raise ValueError(f"unknown provider {name!r} (known: anthropic, openai, gemini)")


def build_app(
    config: GatewayConfig | None = None,
    client: Any = None,
    events_log: str | None = None,
    budget_db: str | None = None,
    events_max_bytes: int = 0,
) -> Any:
    """Build the ASGI app. ``client`` is injectable for tests; the default wires a
    live ``BudgetedClient(MultiProvider(...))`` over the providers the config
    references (needs each provider's extra + key).

    Prices are the built-in table merged with the config's ``prices`` section;
    every referenced model MUST have a price (so a cross-provider model with no
    price fails loudly rather than being silently mispriced)."""
    cfg = config or build_default_config()
    if client is None:
        from agentfold.llm.client import BudgetedClient
        from agentfold.llm.multi import MultiProvider
        from agentfold.llm.pricing import PRICES

        merged = {**PRICES, **cfg.prices}
        missing = sorted(m for m in cfg.models() if m not in merged)
        if missing:
            raise ValueError(
                f"no price for model(s) {missing}; add them under the config "
                "'prices' section (provider prices are not hard-coded)"
            )
        providers = {name: _build_provider(name) for name in cfg.provider_names()}
        multi = MultiProvider(providers, cfg.model_providers(), default="anthropic")
        client = BudgetedClient(multi, prices=merged)  # reads AGENTFOLD_MAX_USD
    store = None
    if budget_db:
        from agentfold.gateway.budget_store import SqliteBudgetStore

        store = SqliteBudgetStore(budget_db)
    return create_app(
        cfg, client, events_log=events_log, budget_store=store,
        events_max_bytes=events_max_bytes,
    )


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - serving loop
    import argparse

    import uvicorn

    from agentfold.gateway._env import load_dotenv

    ap = argparse.ArgumentParser(description="Serve the agentfold routing gateway.")
    ap.add_argument("config", nargs="?", help="path to a JSON gateway config (optional)")
    ap.add_argument("--host", default=os.environ.get("GATEWAY_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("GATEWAY_PORT", "8000")))
    args = ap.parse_args(argv)

    load_dotenv()
    cfg = load_config(args.config) if args.config else build_default_config()
    events_log = os.environ.get("GATEWAY_EVENTS_LOG", "runs/gateway_events.jsonl")
    budget_db = os.environ.get("GATEWAY_BUDGET_DB")  # persistent per-key caps if set
    events_max_bytes = int(os.environ.get("GATEWAY_EVENTS_MAX_BYTES", "0"))  # 0 = no rotation
    app = build_app(
        cfg, events_log=events_log, budget_db=budget_db, events_max_bytes=events_max_bytes
    )
    routes = ", ".join(cfg.routes)
    print(
        f"agentfold gateway: http://{args.host}:{args.port}  "
        f"routes=[{routes}]  keys={len(cfg.keys)}  events={events_log}"
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
