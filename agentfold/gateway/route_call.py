"""The per-call cascade: cheap -> verify -> escalate, with shadow mode + guards.

This is the gateway's heart and it is provider-agnostic: it takes a
``BudgetedClient`` (FakeLLM in tests, Anthropic live) and two model ids, runs the
cascade, and returns what to send back plus what it cost and — in shadow mode —
what routing *would* have done. Every model call goes through the client, so each
is metered and logged (PROJECT.md hard rule #3).

Design (docs/gateway_design.md §2-3, §6):
  - tools present        -> passthrough to full (no final answer to verify);
  - budget exhausted     -> fail-open to full, or reject (402), per policy;
  - active mode          -> run cheap, verify; escalate to full only if unsure;
  - shadow mode          -> ALWAYS return full (quality never at risk), but still
                            run cheap+verify and record the would-be tier/cost/saving;
  - verifier error       -> fail-open (escalate to full), never drop the request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentfold.llm.pricing import cost_usd
from agentfold.llm.types import LLMResponse, Message
from agentfold.route.verifier import Verifier


class BudgetRejected(RuntimeError):
    """Raised when a key's budget is exhausted and its policy is ``on_cap="reject"``.

    The app translates this to HTTP 402. No model call is made.
    """


@dataclass
class RouteCallResult:
    """Outcome of one routed call."""

    response: LLMResponse  # the answer to return to the client
    tier: str  # tier actually returned: "cheap" | "full"
    escalated: bool  # active mode: full ran because cheap was not trusted
    mode: str  # "active" | "shadow"
    reason: str  # human-readable decision trace
    cost_usd: float  # USD actually metered for this request
    # Shadow mode only: what *active* routing would have done, at zero quality risk.
    would_be_tier: str | None = None
    would_be_cost_usd: float | None = None
    would_be_saving_usd: float | None = None  # full_cost - would_be_cost (vs always-full)


def _last_user(messages: list[Message]) -> str:
    """The last user turn's text — the 'question' handed to the verifier."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return str(messages[-1].get("content", "")) if messages else ""


def _call(
    client: Any,
    model: str,
    system: str | None,
    messages: list[Message],
    label: str,
) -> tuple[LLMResponse, float]:
    """One metered call; returns (response, this call's USD cost).

    The cost is priced directly from THIS response's usage (via the same price
    table the client uses), not inferred from the client's cumulative
    ``spent_usd``. That keeps per-request cost attribution correct even when the
    shared client serves several requests concurrently — diffing shared mutable
    state would mis-attribute cost across interleaved calls.
    """
    resp = client.call(model=model, system=system, messages=messages, label=label)
    cost = cost_usd(model, resp.usage, getattr(client, "prices", None))
    return resp, cost


def route_call(
    client: Any,
    *,
    system: str | None,
    messages: list[Message],
    has_tools: bool,
    mode: str,
    cheap_model: str,
    full_model: str,
    verifier: Verifier,
    budget_exhausted: bool = False,
    on_cap: str = "fail_open",
    question: str | None = None,
) -> RouteCallResult:
    q = question if question is not None else _last_user(messages)

    # 1. Tool/function turns have no final answer to verify -> straight to full.
    if has_tools:
        resp, cost = _call(client, full_model, system, messages, "gateway:full")
        shadow = mode == "shadow"
        return RouteCallResult(
            response=resp, tier="full", escalated=False, mode=mode,
            reason="tools-passthrough", cost_usd=cost,
            would_be_tier="full" if shadow else None,
            would_be_cost_usd=cost if shadow else None,
            would_be_saving_usd=0.0 if shadow else None,
        )

    # 2. Budget exhausted for this key.
    if budget_exhausted:
        if on_cap == "reject":
            raise BudgetRejected("per-key budget cap reached; request rejected (on_cap=reject)")
        resp, cost = _call(client, full_model, system, messages, "gateway:full")
        shadow = mode == "shadow"
        return RouteCallResult(
            response=resp, tier="full", escalated=False, mode=mode,
            reason="budget-fail-open", cost_usd=cost,
            would_be_tier="full" if shadow else None,
            would_be_cost_usd=cost if shadow else None,
            would_be_saving_usd=0.0 if shadow else None,
        )

    # 3. Cascade: run cheap, then verify it.
    cheap_resp, cheap_cost = _call(client, cheap_model, system, messages, "gateway:cheap")
    try:
        verdict = verifier(q, cheap_resp.text)
        confident = bool(verdict.confident)
        verify_cost = float(getattr(verdict, "cost_usd", 0.0) or 0.0)
        vreason = verdict.reason
    except Exception as exc:  # noqa: BLE001 - correctness-first: never drop the request
        confident = False  # fail open -> escalate to full
        verify_cost = 0.0
        vreason = f"verifier-error:{type(exc).__name__}"

    would_escalate = not confident
    would_be_tier = "full" if would_escalate else "cheap"

    # 4a. Shadow mode: always return full, but record what the cascade would do.
    if mode == "shadow":
        full_resp, full_cost = _call(client, full_model, system, messages, "gateway:full")
        total = cheap_cost + verify_cost + full_cost
        would_be_cost = cheap_cost + verify_cost + (full_cost if would_escalate else 0.0)
        return RouteCallResult(
            response=full_resp, tier="full", escalated=False, mode="shadow",
            reason=f"shadow:{vreason}", cost_usd=total,
            would_be_tier=would_be_tier,
            would_be_cost_usd=would_be_cost,
            # Saving vs always sending full. Positive only when cheap would have
            # been accepted; <= 0 when the cascade would have escalated anyway
            # (it then pays cheap+verify ON TOP of full). Never overstated.
            would_be_saving_usd=full_cost - would_be_cost,
        )

    # 4b. Active mode: accept cheap if confident, else escalate to full.
    if confident:
        return RouteCallResult(
            response=cheap_resp, tier="cheap", escalated=False, mode="active",
            reason=f"accepted:{vreason}", cost_usd=cheap_cost + verify_cost,
        )
    full_resp, full_cost = _call(client, full_model, system, messages, "gateway:full")
    return RouteCallResult(
        response=full_resp, tier="full", escalated=True, mode="active",
        reason=f"escalated:{vreason}", cost_usd=cheap_cost + verify_cost + full_cost,
    )
