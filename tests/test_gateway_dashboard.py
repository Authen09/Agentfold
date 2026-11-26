"""G3 dashboard: aggregate gateway event rows into a savings summary."""

from __future__ import annotations

from agentfold.gateway.dashboard import (
    format_html,
    format_text,
    load_events,
    summarize,
)

_ROWS = [
    {"mode": "active", "tier": "cheap", "cost_usd": 0.001},
    {"mode": "active", "tier": "cheap", "cost_usd": 0.001},
    {"mode": "active", "tier": "full", "cost_usd": 0.010},  # escalated
    {"mode": "shadow", "tier": "full", "cost_usd": 0.013,
     "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
    {"mode": "shadow", "tier": "full", "cost_usd": 0.013,
     "would_be_tier": "full", "would_be_cost_usd": 0.011, "would_be_saving_usd": -0.001},
]


def test_summarize_counts_and_saving() -> None:
    s = summarize(_ROWS)
    assert s.n == 5
    assert (s.n_active, s.n_shadow) == (3, 2)
    assert (s.cheap_count, s.full_count) == (2, 3)
    # 1 of 3 active requests served by full.
    assert abs(s.active_escalation_rate - 1 / 3) < 1e-9
    # shadow saving = 0.009 + (-0.001) = 0.008; always-full = 0.010 + 0.010 = 0.020.
    assert abs(s.shadow_saving_usd - 0.008) < 1e-9
    assert abs(s.shadow_always_full_usd - 0.020) < 1e-9
    assert abs(s.shadow_saving_pct - 40.0) < 1e-6
    assert abs(s.actual_spend_usd - (0.001 + 0.001 + 0.010 + 0.013 + 0.013)) < 1e-9


def test_summarize_empty() -> None:
    s = summarize([])
    assert s.n == 0 and s.shadow_saving_pct == 0.0 and s.actual_spend_usd == 0.0


def test_format_text_and_html_smoke() -> None:
    s = summarize(_ROWS)
    text = format_text(s)
    assert "savings dashboard" in text and "SAVING" in text
    html = format_html(s)
    assert html.startswith("<!doctype html>") and "agentfold gateway" in html


def test_load_events_roundtrip(tmp_path) -> None:
    import json

    p = tmp_path / "events.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n", encoding="utf-8")
    assert summarize(load_events(p)).n == 5
