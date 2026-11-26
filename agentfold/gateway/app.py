"""FastAPI app: the OpenAI-compatible gateway endpoint (G0).

Exposes ``POST /v1/chat/completions`` (non-streaming), ``GET /v1/models``, and
``GET /healthz``. Authenticates a Bearer API key, looks up its route + budget
policy, runs the per-call cascade (``route_call``), tracks per-key spend, and
returns an OpenAI-format response with ``x-agentfold-*`` decision headers.

Importing this module requires FastAPI (the ``gateway`` extra); the pure core
(``translate``/``route_call``/``config``/``budget_store``) does not, so the bulk
of G0 is tested without the extra.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agentfold.gateway.budget_store import BudgetStore, InMemoryBudgetStore
from agentfold.gateway.config import GatewayConfig, RouteConfig
from agentfold.gateway.route_call import BudgetRejected, route_call
from agentfold.gateway.translate import internal_to_openai, openai_to_internal
from agentfold.route.verifier import (
    Verdict,
    Verifier,
    make_heuristic_verifier,
    make_llm_verifier,
    make_scored_verifier,
)


def _bearer(request: Request) -> str:
    """Extract the API key from the Authorization header (Bearer or raw)."""
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return auth.strip()


def _build_verifier(route: RouteConfig, client: Any) -> Verifier:
    """Construct the verifier a route asks for. 'off' trusts cheap unconditionally."""
    mode = route.verifier
    if mode == "off":
        return lambda _q, _a: Verdict(True, "off")
    if mode == "heuristic":
        return make_heuristic_verifier()
    if mode == "binary":
        return make_llm_verifier(client, route.cheap_model, label="gateway:verify")
    if mode == "scored":
        return make_scored_verifier(client, route.cheap_model, label="gateway:verify")
    raise ValueError(f"unknown verifier mode {mode!r}")  # pragma: no cover - config validates


def _error(message: str, status: int, err_type: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": err_type}}, status_code=status)


def create_app(
    config: GatewayConfig,
    client: Any,
    *,
    budget_store: BudgetStore | None = None,
) -> FastAPI:
    """Build the gateway app.

    ``client`` is a ``BudgetedClient`` (the single metering/logging choke point;
    FakeLLM-backed in tests, Anthropic live). ``budget_store`` tracks per-key
    spend (in-memory by default).
    """
    app = FastAPI(title="agentfold gateway", version="0")
    store: BudgetStore = budget_store or InMemoryBudgetStore()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        data = [
            {"id": name, "object": "model", "owned_by": "agentfold"}
            for name in config.routes
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        key = _bearer(request)
        keycfg = config.keys.get(key)
        if keycfg is None:
            return _error("invalid API key", 401, "authentication_error")

        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error("request body is not valid JSON", 400, "invalid_request_error")

        system, messages, has_tools, alias, stream = openai_to_internal(body)
        if not messages:
            return _error("'messages' must be a non-empty list", 400, "invalid_request_error")
        if stream:
            return _error(
                "streaming is not supported yet (planned for G1); send stream=false",
                400, "invalid_request_error",
            )

        route = config.routes.get(keycfg.route)
        if route is None:  # pragma: no cover - config validates key->route at load
            return _error(f"route {keycfg.route!r} is not configured", 500, "config_error")

        verifier = _build_verifier(route, client)
        exhausted = store.exhausted(key, keycfg.monthly_cap_usd)
        try:
            result = route_call(
                client,
                system=system,
                messages=messages,
                has_tools=has_tools,
                mode=keycfg.mode,
                cheap_model=route.cheap_model,
                full_model=route.full_model,
                verifier=verifier,
                budget_exhausted=exhausted,
                on_cap=keycfg.on_cap,
            )
        except BudgetRejected as exc:
            return _error(str(exc), 402, "budget_exceeded")

        store.add(key, result.cost_usd)
        payload = internal_to_openai(result.response, model=alias)
        headers = {
            "x-agentfold-tier": result.tier,
            "x-agentfold-cost-usd": f"{result.cost_usd:.8f}",
            "x-agentfold-escalated": "true" if result.escalated else "false",
            "x-agentfold-mode": result.mode,
        }
        if result.mode == "shadow" and result.would_be_saving_usd is not None:
            headers["x-agentfold-would-tier"] = result.would_be_tier or ""
            headers["x-agentfold-would-save-usd"] = f"{result.would_be_saving_usd:.8f}"
        return JSONResponse(payload, headers=headers)

    return app
