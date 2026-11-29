"""Gateway configuration: routes (cheap/full model pairs + verifier) and API keys.

Plain dataclasses parsed from a dict (PROJECT.md hard rule #8). A YAML loader is
a thin wrapper to add later (design §5); keeping ``from_dict`` as the core means
the parser is tested without a YAML dependency.

G0 is single-provider (Anthropic), so a ``"provider/model"`` value has its
provider prefix stripped to the bare model id the client/pricing table use.
Cross-provider routing (keeping the provider) is G2.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from agentfold.llm.pricing import ModelPrice

# Verifier modes understood by the app (built in app.py against the route).
VERIFIER_MODES = {"heuristic", "binary", "scored", "off"}
# Agreement judges for shadow-mode quality measurement (cheap-vs-full).
AGREEMENT_MODES = {"off", "heuristic", "llm"}

DEFAULT_PROVIDER = "anthropic"


def _redact(key: str) -> str:
    """A recognizable but safe stand-in for an API key in error messages."""
    if key.startswith("sha256:"):
        return key[:15] + "..."
    return "..." + key[-4:] if len(key) >= 12 else "<redacted>"


def _split_provider(value: str) -> tuple[str, str]:
    """``anthropic/claude-haiku-5-5`` -> ("anthropic", "claude-haiku-5-5").

    No prefix defaults to the Anthropic provider (the single-provider default).
    """
    if "/" in value:
        provider, model = value.split("/", 1)
        return provider.strip(), model.strip()
    return DEFAULT_PROVIDER, value.strip()


@dataclass
class RouteConfig:
    """A model alias the client sends as ``model``, mapped to a (cheap, full) pair.

    Each tier carries its provider, so a route may mix providers (G2
    cross-provider routing), e.g. cheap=anthropic/claude-haiku-5-5 and
    full=openai/gpt-....
    """

    name: str
    cheap_model: str
    full_model: str
    verifier: str = "heuristic"
    cheap_provider: str = DEFAULT_PROVIDER
    full_provider: str = DEFAULT_PROVIDER
    # Pass provider prompt-caching through (Anthropic cache_control; OpenAI caches
    # automatically regardless). Helps traffic with a large repeated prefix (fixed
    # system / RAG context); adds a small cache-write premium on non-repeated
    # prompts, so it is opt-in (default off).
    cache: bool = False
    # Shadow-mode quality measurement: judge cheap-vs-full agreement. "heuristic"
    # (free, conservative) by default; "llm" (metered, accurate); "off".
    agreement: str = "heuristic"
    # Model for the "llm" agreement judge. Defaults to the cheap model; set it to
    # the full model for a stronger (more trustworthy) quality signal at higher
    # cost. Must be one of this route's own models (so it's mapped + priced).
    agreement_model: str | None = None


@dataclass
class KeyConfig:
    """Per-API-key routing + budget policy."""

    key: str
    route: str
    mode: str = "active"  # "active" | "shadow"
    monthly_cap_usd: float | None = None
    on_cap: str = "fail_open"  # "fail_open" | "reject"
    stream_passthrough: bool = False  # streamed calls skip routing -> straight to full
    # Active-mode quality floor (Phase B): minimum cheap-vs-full agreement to hold.
    # When set, the gateway monitors a sample of active traffic and auto-tightens
    # routing (more full) if agreement drops below it. None = no floor.
    min_agreement: float | None = None
    monitor_sample: float = 0.1  # fraction of active requests sampled to measure agreement
    rpm: int = 0  # requests/minute rate limit (0 = unlimited)


@dataclass
class GatewayConfig:
    routes: dict[str, RouteConfig]
    keys: dict[str, KeyConfig]
    prices: dict[str, ModelPrice] = field(default_factory=dict)

    def lookup_key(self, bearer: str) -> tuple[str, KeyConfig] | None:
        """Resolve an incoming bearer to (key_id, KeyConfig).

        Matches a plaintext key directly, or a hashed key stored as
        ``"sha256:<hex>"`` (so the config need not hold plaintext keys at rest).
        Returns the config's key id (the stable id used for budget/events), not
        the raw bearer.
        """
        kc = self.keys.get(bearer)
        if kc is not None:
            return bearer, kc
        hashed = "sha256:" + hashlib.sha256(bearer.encode("utf-8")).hexdigest()
        kc = self.keys.get(hashed)
        if kc is not None:
            return hashed, kc
        return None

    def model_providers(self) -> dict[str, str]:
        """{model_id: provider_name} across all routes (for MultiProvider)."""
        out: dict[str, str] = {}
        for r in self.routes.values():
            out[r.cheap_model] = r.cheap_provider
            out[r.full_model] = r.full_provider
        return out

    def provider_names(self) -> set[str]:
        """Distinct provider names referenced by any route."""
        return set(self.model_providers().values())

    def models(self) -> set[str]:
        """All model ids referenced by any route."""
        return set(self.model_providers())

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
            agreement = r.get("agreement", "heuristic")
            if agreement not in AGREEMENT_MODES:
                raise ValueError(
                    f"route {name!r}: unknown agreement {agreement!r} "
                    f"(expected one of {sorted(AGREEMENT_MODES)})"
                )
            cheap_provider, cheap_model = _split_provider(r["cheap"])
            full_provider, full_model = _split_provider(r["full"])
            agreement_model = None
            if r.get("agreement_model"):
                _, agreement_model = _split_provider(r["agreement_model"])
                if agreement_model not in (cheap_model, full_model):
                    raise ValueError(
                        f"route {name!r}: agreement_model {agreement_model!r} must be this "
                        f"route's cheap or full model ({cheap_model!r} / {full_model!r})"
                    )
            routes[name] = RouteConfig(
                name=name,
                cheap_model=cheap_model,
                full_model=full_model,
                verifier=verifier,
                cheap_provider=cheap_provider,
                full_provider=full_provider,
                cache=bool(r.get("cache", False)),
                agreement=agreement,
                agreement_model=agreement_model,
            )

        prices: dict[str, ModelPrice] = {}
        for model, p in (data.get("prices") or {}).items():
            prices[model] = ModelPrice(
                input=float(p["input"]),
                cache_read=float(p.get("cache_read", p["input"])),
                cache_write=float(p.get("cache_write", p["input"])),
                output=float(p["output"]),
            )

        keys: dict[str, KeyConfig] = {}
        for key, k in (data.get("keys") or {}).items():
            route = k.get("route", "")
            if route not in routes:
                raise ValueError(
                    f"key {_redact(key)} references unknown route {route!r} "
                    f"(defined routes: {sorted(routes)})"
                )
            mode = k.get("mode", "active")
            if mode not in {"active", "shadow"}:
                raise ValueError(
                    f"key {_redact(key)}: mode must be 'active' or 'shadow', got {mode!r}"
                )
            on_cap = k.get("on_cap", "fail_open")
            if on_cap not in {"fail_open", "reject"}:
                raise ValueError(
                    f"key {_redact(key)}: on_cap must be 'fail_open' or 'reject', got {on_cap!r}"
                )
            min_agreement = k.get("min_agreement")
            if min_agreement is not None and not 0.0 <= float(min_agreement) <= 1.0:
                raise ValueError(f"key {_redact(key)}: min_agreement must be in [0, 1]")
            monitor_sample = float(k.get("monitor_sample", 0.1))
            if not 0.0 <= monitor_sample <= 1.0:
                raise ValueError(f"key {_redact(key)}: monitor_sample must be in [0, 1]")
            # A quality floor is useless unless its route measures agreement AND the
            # key samples some traffic — refuse the silent no-op.
            if min_agreement is not None:
                if mode != "active":
                    raise ValueError(
                        f"key {_redact(key)}: min_agreement only applies to active-mode keys "
                        "(a shadow key already measures agreement; there is nothing to "
                        "auto-tighten)"
                    )
                if routes[route].agreement == "off":
                    raise ValueError(
                        f"key {_redact(key)} sets min_agreement but route {route!r} has "
                        "agreement='off'; a floor needs an agreement judge (heuristic/llm)"
                    )
                if monitor_sample <= 0.0:
                    raise ValueError(
                        f"key {_redact(key)} sets min_agreement but monitor_sample is 0; "
                        "the floor can never observe agreement"
                    )
            keys[key] = KeyConfig(
                key=key,
                route=route,
                mode=mode,
                monthly_cap_usd=k.get("monthly_cap_usd"),
                on_cap=on_cap,
                stream_passthrough=bool(k.get("stream_passthrough", False)),
                min_agreement=float(min_agreement) if min_agreement is not None else None,
                monitor_sample=monitor_sample,
                rpm=int(k.get("rpm", 0)),
            )

        return cls(routes=routes, keys=keys, prices=prices)
