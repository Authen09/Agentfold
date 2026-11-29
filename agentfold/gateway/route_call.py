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
  - verifier error       -> fail-open (escalate to full), never drop the request;
  - cheap call error     -> serve full;
  - judge error          -> the request is served, agreement is not recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentfold.llm.pricing import cost_usd
from agentfold.llm.types import BudgetExceeded, LLMResponse, Message
from agentfold.route.verifier import Verifier

# An observability hook fired at each decision point: (kind, info).
# kind in {"passthrough","accepted","escalated","fail_open","shadow"}.
EventHook = Callable[[str, dict[str, Any]], None]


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
    # Shadow quality signal: did the cheap answer agree with full? (None = not judged)
    would_be_agree: bool | None = None
    # Active-mode monitor signal: on a sampled active request, did cheap agree with
    # full? (None = not a monitored request). Feeds the quality controller.
    monitored_agree: bool | None = None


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
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    cache: bool = False,
    params: dict[str, Any] | None = None,
) -> tuple[LLMResponse, float]:
    """One metered call; returns (response, this call's USD cost).

    The cost is priced directly from THIS response's usage (via the same price
    table the client uses), not inferred from the client's cumulative
    ``spent_usd``. That keeps per-request cost attribution correct even when the
    shared client serves several requests concurrently — diffing shared mutable
    state would mis-attribute cost across interleaved calls.
    """
    resp = client.call(
        model=model, system=system, messages=messages, label=label,
        tools=tools, tool_choice=tool_choice, cache=cache, **(params or {}),
    )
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
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    force_full: bool = False,
    force_reason: str = "stream-passthrough",
    cache: bool = False,
    agreement: Any = None,
    monitor: bool = False,
    on_event: EventHook | None = None,
    params: dict[str, Any] | None = None,
) -> RouteCallResult:
    q = question if question is not None else _last_user(messages)

    def emit(kind: str, info: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(kind, info)

    def _passthrough(
        reason: str,
        pass_tools: list[dict[str, Any]] | None,
        pass_choice: Any = None,
    ) -> RouteCallResult:
        # Full model, no routing. Tools are forwarded so the model can call them.
        resp, cost = _call(
            client, full_model, system, messages, "gateway:full",
            pass_tools, pass_choice, cache, params,
        )
        shadow = mode == "shadow"
        emit("passthrough", {"reason": reason, "tier": "full", "cost_usd": cost})
        return RouteCallResult(
            response=resp, tier="full", escalated=False, mode=mode,
            reason=reason, cost_usd=cost,
            would_be_tier="full" if shadow else None,
            would_be_cost_usd=cost if shadow else None,
            would_be_saving_usd=0.0 if shadow else None,
        )

    # 1. Budget exhausted + reject policy halts EVERYTHING (even tool turns),
    #    before any model call. fail_open falls through to the passthroughs below.
    if budget_exhausted and on_cap == "reject":
        emit("fail_open", {"reason": "budget-reject"})
        raise BudgetRejected("per-key budget cap reached; request rejected (on_cap=reject)")

    # 2. Tool turns have no final answer to verify -> full, with tools + choice.
    if has_tools:
        return _passthrough("tools-passthrough", tools, tool_choice)

    # 3. Forced full (per-key stream passthrough, or the quality floor tightening):
    #    skip routing and serve full. (Monitored requests are NOT force_full — they
    #    run the real cascade so cheap-vs-full agreement can be measured.)
    if force_full:
        return _passthrough(force_reason, None)

    # 4. Budget exhausted (fail_open): serve at full without routing.
    if budget_exhausted:
        return _passthrough("budget-fail-open", None)

    # 5. Cascade: run cheap, then verify it.
    try:
        cheap_resp, cheap_cost = _call(
            client, cheap_model, system, messages, "gateway:cheap", cache=cache, params=params
        )
    except BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - the full model can still answer
        emit("fail_open", {"reason": f"cheap-error:{type(exc).__name__}"})
        return _passthrough(f"cheap-error:{type(exc).__name__}", None)

    def run_full(spent: float) -> tuple[LLMResponse, float]:
        try:
            return _call(
                client, full_model, system, messages, "gateway:full",
                cache=cache, params=params,
            )
        except Exception as exc:
            # Let the caller bill what was already spent on this request.
            exc.partial_cost_usd = spent  # type: ignore[attr-defined]
            raise

    def judge(full_text: str) -> tuple[bool | None, float]:
        if agreement is None:
            return None, 0.0
        try:
            outcome = agreement(q, cheap_resp.text, full_text)
        except Exception as exc:  # noqa: BLE001 - a measurement must not lose the answer
            emit("fail_open", {"reason": f"judge-error:{type(exc).__name__}"})
            return None, 0.0
        return bool(outcome.agree), float(getattr(outcome, "cost_usd", 0.0) or 0.0)

    errored = False
    try:
        verdict = verifier(q, cheap_resp.text)
        confident = bool(verdict.confident)
        verify_cost = float(getattr(verdict, "cost_usd", 0.0) or 0.0)
        vreason = verdict.reason
    except Exception as exc:  # noqa: BLE001 - correctness-first: never drop the request
        errored = True
        confident = False  # fail open -> escalate to full
        verify_cost = 0.0
        vreason = f"verifier-error:{type(exc).__name__}"

    # A cheap answer cut off by OUR default cap is incomplete; don't accept it.
    if cheap_resp.finish_reason == "length" and not (params or {}).get("max_tokens"):
        confident, vreason = False, "truncated"

    would_escalate = not confident
    would_be_tier = "full" if would_escalate else "cheap"

    # 5a. Shadow mode: always return full, but record what the cascade would do.
    if mode == "shadow":
        full_resp, full_cost = run_full(cheap_cost + verify_cost)
        total = cheap_cost + verify_cost + full_cost
        would_be_cost = cheap_cost + verify_cost + (full_cost if would_escalate else 0.0)
        saving = full_cost - would_be_cost
        # QUALITY signal: with both answers in hand, judge whether routing to cheap
        # would have matched full. The judge's cost (if any) is shadow overhead ->
        # added to actual spend, not to the would-be (active) projection.
        agree, agree_cost = judge(full_resp.text)
        total += agree_cost
        emit(
            "shadow",
            {"would_be_tier": would_be_tier, "would_be_saving_usd": saving, "agree": agree},
        )
        return RouteCallResult(
            response=full_resp, tier="full", escalated=False, mode="shadow",
            reason=f"shadow:{vreason}", cost_usd=total,
            would_be_tier=would_be_tier,
            would_be_cost_usd=would_be_cost,
            # Saving vs always sending full. Positive only when cheap would have
            # been accepted; <= 0 when the cascade would have escalated anyway
            # (it then pays cheap+verify ON TOP of full). Never overstated.
            would_be_saving_usd=saving,
            would_be_agree=agree,
        )

    # 5b. Active mode: accept cheap if confident, else escalate to full.
    #     On a MONITORED request we run full even when cheap is accepted, so we can
    #     judge cheap-vs-full agreement and feed the quality controller.
    if confident and not monitor:
        emit("accepted", {"tier": "cheap", "reason": vreason})
        return RouteCallResult(
            response=cheap_resp, tier="cheap", escalated=False, mode="active",
            reason=f"accepted:{vreason}", cost_usd=cheap_cost + verify_cost,
        )

    monitored_agree: bool | None = None
    judge_cost = 0.0
    try:
        full_resp, full_cost = run_full(cheap_cost + verify_cost)
    except BudgetExceeded:
        raise
    except Exception:
        if not confident:
            raise
        # Only the monitoring comparison failed; the accepted answer is fine.
        emit("fail_open", {"reason": "monitor-full-error"})
        return RouteCallResult(
            response=cheap_resp, tier="cheap", escalated=False, mode="active",
            reason=f"monitor-error:{vreason}", cost_usd=cheap_cost + verify_cost,
        )
    if monitor:
        monitored_agree, judge_cost = judge(full_resp.text)
    cost = cheap_cost + verify_cost + full_cost + judge_cost

    if confident:
        # Monitored sample where cheap was trusted: SERVE cheap (active behavior),
        # but we measured agreement and paid for the full counterfactual.
        emit("accepted", {"tier": "cheap", "reason": vreason, "monitored": True})
        return RouteCallResult(
            response=cheap_resp, tier="cheap", escalated=False, mode="active",
            reason=f"monitored:{vreason}", cost_usd=cost, monitored_agree=monitored_agree,
        )
    # A verifier *error* that forced the escalation is a fail-open, not a normal
    # low-confidence escalation — surfaced distinctly so operators can see it.
    emit("fail_open" if errored else "escalated", {"reason": vreason, "tier": "full"})
    return RouteCallResult(
        response=full_resp, tier="full", escalated=True, mode="active",
        reason=f"escalated:{vreason}", cost_usd=cost, monitored_agree=monitored_agree,
    )
