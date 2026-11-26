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

import json
import logging
import random
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from agentfold.gateway.agreement import (
    Agreement,
    make_heuristic_agreement,
    make_llm_agreement,
)
from agentfold.gateway.budget_store import BudgetStore, InMemoryBudgetStore
from agentfold.gateway.config import GatewayConfig, RouteConfig
from agentfold.gateway.controller import QualityController
from agentfold.gateway.route_call import BudgetRejected, route_call
from agentfold.gateway.stream import sse_stream
from agentfold.gateway.translate import (
    extract_tool_choice,
    extract_tools,
    internal_to_openai,
    openai_to_internal,
)
from agentfold.llm.types import BudgetExceeded
from agentfold.route.verifier import (
    Verdict,
    Verifier,
    make_heuristic_verifier,
    make_llm_verifier,
    make_scored_verifier,
)

logger = logging.getLogger("agentfold.gateway")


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


def _build_agreement(route: RouteConfig, client: Any) -> Agreement | None:
    """Agreement judge for shadow quality measurement, or None if off."""
    mode = route.agreement
    if mode == "off":
        return None
    if mode == "heuristic":
        return make_heuristic_agreement()
    if mode == "llm":
        judge_model = route.agreement_model or route.cheap_model
        return make_llm_agreement(client, judge_model, label="gateway:agree")
    raise ValueError(f"unknown agreement mode {mode!r}")  # pragma: no cover - config validates


def _error(message: str, status: int, err_type: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": err_type}}, status_code=status)


def event_row(key: str, route: str, verifier: str, result: Any) -> dict[str, Any]:
    """Structured per-request outcome for the events log / dashboard.

    Carries costs + the routing decision only — never prompt content, and the API
    key redacted to its last 4 chars. ``verifier`` is recorded so the dashboard
    can tell whether a reported saving was quality-checked (binary/scored) or not
    (heuristic/off) — a saving from a non-checking verifier is cost-only.
    """
    row: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(),
        "key": f"…{key[-4:]}" if key else "",
        "route": route,
        "verifier": verifier,
        "mode": result.mode,
        "tier": result.tier,
        "escalated": result.escalated,
        "reason": result.reason,
        "status": 200,
        "cost_usd": round(result.cost_usd, 8),
    }
    if result.monitored_agree is not None:
        row["monitored_agree"] = result.monitored_agree
    if result.mode == "shadow" and result.would_be_saving_usd is not None:
        row["would_be_tier"] = result.would_be_tier
        row["would_be_cost_usd"] = round(result.would_be_cost_usd or 0.0, 8)
        row["would_be_saving_usd"] = round(result.would_be_saving_usd, 8)
        if result.would_be_agree is not None:
            row["would_be_agree"] = result.would_be_agree
    return row


def create_app(
    config: GatewayConfig,
    client: Any,
    *,
    budget_store: BudgetStore | None = None,
    events_log: str | Path | None = None,
) -> FastAPI:
    """Build the gateway app.

    ``client`` is a ``BudgetedClient`` (the single metering/logging choke point;
    FakeLLM-backed in tests, Anthropic live). ``budget_store`` tracks per-key
    spend (in-memory by default).

    Operator notes:
      - The client's global ``AGENTFOLD_MAX_USD`` is a *process-wide safety
        backstop*, not a tenant limit. For a long-running server set it high (or
        very high) and rely on per-key ``monthly_cap_usd`` for real limits —
        otherwise the whole gateway returns 503 once cumulative spend hits it.
      - A ``shadow``-mode key costs ~2-3x an ``active`` one (it runs
        cheap+verify+full every call), so size a shadow key's cap accordingly.
    """
    app = FastAPI(title="agentfold gateway", version="0")
    store: BudgetStore = budget_store or InMemoryBudgetStore()
    rng = random.Random()
    # Per-key quality controllers for active keys that set an agreement floor.
    controllers: dict[str, QualityController] = {
        k: QualityController(kc.min_agreement)
        for k, kc in config.keys.items()
        if kc.mode == "active" and kc.min_agreement is not None
    }
    events_path = Path(events_log) if events_log is not None else None
    if events_path is not None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
    events_lock = threading.Lock()  # serialize appends across the thread pool

    def _write_event(key: str, route: str, verifier: str, result: Any) -> None:
        if events_path is None:
            return
        try:
            line = json.dumps(event_row(key, route, verifier, result)) + "\n"
            with events_lock, events_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:  # a logging failure must never break the request
            logger.exception("failed to write gateway event log")

    def _write_error(key: str, route: str | None, status: int, err_type: str) -> None:
        """Log a failed/rejected request so the dashboard sees errors, not only
        successes. No prompt content; key redacted."""
        if events_path is None:
            return
        row = {
            "ts": datetime.now(UTC).isoformat(),
            "key": f"…{key[-4:]}" if key else "",
            "route": route,
            "mode": "error",
            "tier": "error",
            "status": status,
            "error_type": err_type,
            "cost_usd": 0.0,
        }
        try:
            line = json.dumps(row) + "\n"
            with events_lock, events_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            logger.exception("failed to write gateway error event")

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
    async def chat_completions(request: Request) -> Response:
        key = _bearer(request)
        keycfg = config.keys.get(key)

        def fail(msg: str, status: int, etype: str) -> JSONResponse:
            _write_error(key, keycfg.route if keycfg else None, status, etype)
            return _error(msg, status, etype)

        if keycfg is None:
            return fail("invalid API key", 401, "authentication_error")

        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return fail("request body is not valid JSON", 400, "invalid_request_error")

        try:
            system, messages, has_tools, alias, stream = openai_to_internal(body)
        except (ValueError, TypeError, AttributeError) as exc:
            return fail(str(exc), 400, "invalid_request_error")
        if not messages:
            return fail("'messages' must be a non-empty list", 400, "invalid_request_error")

        route = config.routes.get(keycfg.route)
        if route is None:  # pragma: no cover - config validates key->route at load
            return fail(f"route {keycfg.route!r} is not configured", 500, "config_error")

        tools = extract_tools(body)
        tool_choice = extract_tool_choice(body)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        verifier = _build_verifier(route, client)
        # Quality floor (Phase B): monitor a sample of active traffic + auto-tighten.
        controller = controllers.get(key)
        monitor = controller is not None and rng.random() < keycfg.monitor_sample
        force_full = False
        force_reason = "stream-passthrough"
        if stream and keycfg.stream_passthrough:
            force_full = True
        elif controller is not None and not monitor and controller.should_force_full():
            force_full, force_reason = True, "quality-floor"
        # Agreement is measurable whenever both tiers run: shadow mode, or an active
        # request we're monitoring.
        agreement = (
            _build_agreement(route, client)
            if keycfg.mode == "shadow" or monitor
            else None
        )
        exhausted = store.exhausted(key, keycfg.monthly_cap_usd)
        suffix = key[-4:]
        try:
            # Offload the blocking cascade (provider network I/O) to a worker
            # thread so one in-flight request does not stall the event loop —
            # the gateway must serve concurrent calls.
            result = await run_in_threadpool(
                route_call,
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
                tools=tools,
                tool_choice=tool_choice,
                force_full=force_full,
                force_reason=force_reason,
                cache=route.cache,
                agreement=agreement,
                monitor=monitor,
                on_event=_event_logger(suffix),
            )
        except BudgetRejected as exc:
            logger.warning("gateway reject key=…%s reason=budget-cap", suffix)
            return fail(str(exc), 402, "budget_exceeded")
        except BudgetExceeded:
            # The global spend backstop (AGENTFOLD_MAX_USD) tripped. Never a raw
            # 500: return a clean, retryable error without leaking spend figures.
            logger.error("gateway 503 key=…%s reason=global-backstop", suffix)
            return fail(
                "gateway spend backstop reached; please retry later",
                503, "service_unavailable",
            )
        except Exception as exc:  # noqa: BLE001 - correctness-first: never 500 / leak internals
            # A provider/upstream failure must not corrupt or expose the request.
            # A 4xx from the upstream model is the CALLER's bad request (e.g. an
            # unsupported tool_choice) -> surface that status, not a 502, so they
            # can fix it. Everything else is a 502. Full detail is logged
            # server-side; the caller never sees internal text.
            status = getattr(exc, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500:
                logger.warning("gateway %d key=…%s upstream rejected request", status, suffix)
                return fail(
                    "the upstream model rejected the request", status, "invalid_request_error"
                )
            logger.exception("gateway 502 key=…%s upstream/provider error", suffix)
            return fail("upstream provider error", 502, "upstream_error")

        store.add(key, result.cost_usd)
        # Feed the quality controller so it can tighten/relax routing over time.
        if controller is not None and result.monitored_agree is not None:
            controller.observe(result.monitored_agree)
        _write_event(key, keycfg.route, route.verifier, result)
        headers = {
            "x-agentfold-tier": result.tier,
            "x-agentfold-cost-usd": f"{result.cost_usd:.8f}",
            "x-agentfold-escalated": "true" if result.escalated else "false",
            "x-agentfold-mode": result.mode,
        }
        if result.mode == "shadow" and result.would_be_saving_usd is not None:
            headers["x-agentfold-would-tier"] = result.would_be_tier or ""
            headers["x-agentfold-would-save-usd"] = f"{result.would_be_saving_usd:.8f}"

        if stream:
            usage = None
            if include_usage:
                u = result.response.usage
                usage = {
                    "prompt_tokens": u.total_input,
                    "completion_tokens": u.output_tokens,
                    "total_tokens": u.total_input + u.output_tokens,
                }
            # Routing already chose the answer (buffered); re-emit it as SSE.
            return StreamingResponse(
                sse_stream(
                    result.response.text,
                    model=alias,
                    finish_reason=result.response.finish_reason or "stop",
                    tool_calls=result.response.tool_calls,
                    usage=usage,
                ),
                media_type="text/event-stream",
                headers=headers,
            )
        payload = internal_to_openai(result.response, model=alias)
        return JSONResponse(payload, headers=headers)

    return app


def _event_logger(key_suffix: str):
    """Build a route_call ``on_event`` hook that logs decisions (key redacted)."""

    def hook(kind: str, info: dict[str, Any]) -> None:
        level = logging.WARNING if kind == "fail_open" else logging.INFO
        logger.log(level, "gateway event=%s key=…%s %s", kind, key_suffix, info)

    return hook
