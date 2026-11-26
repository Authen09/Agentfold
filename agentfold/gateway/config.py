"""Gateway configuration: routes (cheap/full model pairs + verifier) and API keys.

Plain dataclasses parsed from a dict (PROJECT.md hard rule #8). A YAML loader is
a thin wrapper to add later (design §5); keeping ``from_dict`` as the core means
the parser is tested without a YAML dependency.

G0 is single-provider (Anthropic), so a ``"provider/model"`` value has its
provider prefix stripped to the bare model id the client/pricing table use.
Cross-provider routing (keeping the provider) is G2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Verifier modes understood by the app (built in app.py against the route).
VERIFIER_MODES = {"heuristic", "binary", "scored", "off"}


def _model_id(value: str) -> str:
    """Strip a ``provider/`` prefix: ``anthropic/claude-haiku-5-5`` -> model id."""
    return value.split("/", 1)[1] if "/" in value else value


@dataclass
class RouteConfig:
    """A model alias the client sends as ``model``, mapped to a (cheap, full) pair."""

    name: str
    cheap_model: str
    full_model: str
    verifier: str = "heuristic"


@dataclass
class KeyConfig:
    """Per-API-key routing + budget policy."""

    key: str
    route: str
    mode: str = "active"  # "active" | "shadow"
    monthly_cap_usd: float | None = None
    on_cap: str = "fail_open"  # "fail_open" | "reject"
    stream_passthrough: bool = False  # streamed calls skip routing -> straight to full


@dataclass
class GatewayConfig:
    routes: dict[str, RouteConfig]
    keys: dict[str, KeyConfig]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GatewayConfig:
        routes: dict[str, RouteConfig] = {}
        for name, r in (data.get("routes") or {}).items():
            verifier = r.get("verifier", "heuristic")
            if verifier not in VERIFIER_MODES:
                raise ValueError(
                    f"route {name!r}: unknown verifier {verifier!r} "
                    f"(expected one of {sorted(VERIFIER_MODES)})"
                )
            routes[name] = RouteConfig(
                name=name,
                cheap_model=_model_id(r["cheap"]),
                full_model=_model_id(r["full"]),
                verifier=verifier,
            )

        keys: dict[str, KeyConfig] = {}
        for key, k in (data.get("keys") or {}).items():
            route = k.get("route", "")
            if route not in routes:
                raise ValueError(
                    f"key {key!r} references unknown route {route!r} "
                    f"(defined routes: {sorted(routes)})"
                )
            mode = k.get("mode", "active")
            if mode not in {"active", "shadow"}:
                raise ValueError(f"key {key!r}: mode must be 'active' or 'shadow', got {mode!r}")
            on_cap = k.get("on_cap", "fail_open")
            if on_cap not in {"fail_open", "reject"}:
                raise ValueError(
                    f"key {key!r}: on_cap must be 'fail_open' or 'reject', got {on_cap!r}"
                )
            keys[key] = KeyConfig(
                key=key,
                route=route,
                mode=mode,
                monthly_cap_usd=k.get("monthly_cap_usd"),
                on_cap=on_cap,
                stream_passthrough=bool(k.get("stream_passthrough", False)),
            )

        return cls(routes=routes, keys=keys)
