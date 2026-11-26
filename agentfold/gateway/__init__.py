"""agentfold gateway — an OpenAI-compatible routing proxy (design: docs/gateway_design.md).

Delivers the **route** lever (cheap-first, verify, escalate) to any harness that
speaks the OpenAI chat API, with zero per-harness code: the harness points its
``base_url`` at the gateway and sends ``model="agentfold-auto"``. Reuses
agentfold's LLM layer (``llm.client``/``llm.pricing``) and routing primitives
(``route.verifier``) rather than forking them.

G0 scope: ``POST /v1/chat/completions`` (non-streaming), single provider
(Anthropic), the cascade + **shadow mode**, per-key budget tracking, metering.
Streaming, tool passthrough internals, cross-provider routing, and deploy come
in later phases (G1-G4).
"""

from __future__ import annotations

from agentfold.gateway.config import GatewayConfig, KeyConfig, RouteConfig
from agentfold.gateway.route_call import BudgetRejected, RouteCallResult, route_call

__all__ = [
    "GatewayConfig",
    "KeyConfig",
    "RouteConfig",
    "RouteCallResult",
    "BudgetRejected",
    "route_call",
]
