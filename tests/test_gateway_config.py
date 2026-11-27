"""G0 config: parse routes + keys, resolve a key's route, strip provider prefix."""

from __future__ import annotations

import pytest

from agentfold.gateway.config import GatewayConfig

_RAW = {
    "routes": {
        "agentfold-auto": {
            "cheap": "anthropic/claude-haiku-5-5",
            "full": "anthropic/claude-sonnet-5-5",
            "verifier": "binary",
        },
    },
    "keys": {
        "sk-agentfold-TEAM": {
            "mode": "shadow",
            "route": "agentfold-auto",
            "monthly_cap_usd": 500,
            "on_cap": "fail_open",
        },
    },
}


def test_from_dict_parses_routes_and_keys() -> None:
    cfg = GatewayConfig.from_dict(_RAW)
    route = cfg.routes["agentfold-auto"]
    # provider prefix is stripped for the single-provider G0 (model id only).
    assert route.cheap_model == "claude-haiku-5-5"
    assert route.full_model == "claude-sonnet-5-5"
    assert route.verifier == "binary"

    key = cfg.keys["sk-agentfold-TEAM"]
    assert key.mode == "shadow"
    assert key.route == "agentfold-auto"
    assert key.monthly_cap_usd == 500
    assert key.on_cap == "fail_open"


def test_defaults_applied() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
            "keys": {"k": {"route": "r"}},
        }
    )
    assert cfg.routes["r"].verifier == "heuristic"  # default
    assert cfg.keys["k"].mode == "active"  # default
    assert cfg.keys["k"].monthly_cap_usd is None
    assert cfg.keys["k"].on_cap == "fail_open"


def test_cross_provider_route_parsing_and_prices() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "mix": {
                    "cheap": "anthropic/claude-haiku-5-5",
                    "full": "openai/gpt-x",
                    "verifier": "heuristic",
                }
            },
            "keys": {"k": {"route": "mix"}},
            "prices": {"gpt-x": {"input": 1.0, "output": 2.0}},
        }
    )
    route = cfg.routes["mix"]
    assert (route.cheap_provider, route.cheap_model) == ("anthropic", "claude-haiku-5-5")
    assert (route.full_provider, route.full_model) == ("openai", "gpt-x")
    assert cfg.provider_names() == {"anthropic", "openai"}
    assert cfg.model_providers()["gpt-x"] == "openai"
    # prices parsed; cache_* default to input when omitted.
    assert cfg.prices["gpt-x"].input == 1.0
    assert cfg.prices["gpt-x"].cache_read == 1.0


def test_agreement_mode_parsed_and_validated() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5", "agreement": "llm"}
            },
            "keys": {"k": {"route": "r"}},
        }
    )
    assert cfg.routes["r"].agreement == "llm"
    # default is heuristic
    cfg2 = GatewayConfig.from_dict(
        {
            "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
            "keys": {"k": {"route": "r"}},
        }
    )
    assert cfg2.routes["r"].agreement == "heuristic"
    with pytest.raises(ValueError, match="unknown agreement"):
        GatewayConfig.from_dict(
            {
                "routes": {
                    "r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5",
                          "agreement": "bogus"}
                },
                "keys": {"k": {"route": "r"}},
            }
        )


def test_quality_floor_config_parsed_and_validated() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
            "keys": {"k": {"route": "r", "min_agreement": 0.9, "monitor_sample": 0.2}},
        }
    )
    assert cfg.keys["k"].min_agreement == 0.9
    assert cfg.keys["k"].monitor_sample == 0.2
    # default monitor_sample when unset
    cfg2 = GatewayConfig.from_dict(
        {
            "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
            "keys": {"k": {"route": "r", "min_agreement": 0.8}},
        }
    )
    assert cfg2.keys["k"].monitor_sample == 0.1
    with pytest.raises(ValueError, match="min_agreement"):
        GatewayConfig.from_dict(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "r", "min_agreement": 1.5}},
            }
        )


def test_floor_requires_agreement_judge_on() -> None:
    # B2: a floor with agreement='off' is a silent no-op -> must be rejected.
    with pytest.raises(ValueError, match="agreement"):
        GatewayConfig.from_dict(
            {
                "routes": {
                    "r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5",
                          "agreement": "off"}
                },
                "keys": {"k": {"route": "r", "min_agreement": 0.9}},
            }
        )


def test_floor_rejected_on_shadow_key() -> None:
    # B4: min_agreement on a shadow key is a silent no-op -> rejected.
    with pytest.raises(ValueError, match="active-mode"):
        GatewayConfig.from_dict(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "r", "mode": "shadow", "min_agreement": 0.9}},
            }
        )


def test_floor_requires_nonzero_monitor_sample() -> None:
    with pytest.raises(ValueError, match="monitor_sample is 0"):
        GatewayConfig.from_dict(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "r", "min_agreement": 0.9, "monitor_sample": 0.0}},
            }
        )


def test_monitor_sample_range_validated() -> None:
    # B3
    with pytest.raises(ValueError, match="monitor_sample must be in"):
        GatewayConfig.from_dict(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "r", "monitor_sample": 1.5}},
            }
        )


def test_gemini_provider_route_parses() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "mix": {"cheap": "gemini/gemini-2.5-flash", "full": "anthropic/claude-sonnet-5-5"}
            },
            "keys": {"k": {"route": "mix"}},
            "prices": {"gemini-2.5-flash": {"input": 0.0, "output": 0.0}},  # free tier -> $0
        }
    )
    route = cfg.routes["mix"]
    assert (route.cheap_provider, route.cheap_model) == ("gemini", "gemini-2.5-flash")
    assert "gemini" in cfg.provider_names()
    assert cfg.model_providers()["gemini-2.5-flash"] == "gemini"


def test_agreement_model_defaults_and_validates() -> None:
    cfg = GatewayConfig.from_dict(
        {
            "routes": {
                "r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5",
                      "agreement": "llm", "agreement_model": "claude-sonnet-5-5"}
            },
            "keys": {"k": {"route": "r"}},
        }
    )
    assert cfg.routes["r"].agreement_model == "claude-sonnet-5-5"
    # must be one of the route's own models
    with pytest.raises(ValueError, match="agreement_model"):
        GatewayConfig.from_dict(
            {
                "routes": {
                    "r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5",
                          "agreement_model": "gpt-4o"}
                },
                "keys": {"k": {"route": "r"}},
            }
        )


def test_unknown_route_on_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown route"):
        GatewayConfig.from_dict(
            {
                "routes": {"r": {"cheap": "claude-haiku-5-5", "full": "claude-sonnet-5-5"}},
                "keys": {"k": {"route": "does-not-exist"}},
            }
        )
