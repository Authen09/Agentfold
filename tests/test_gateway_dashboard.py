"""G3 dashboard: aggregate gateway event rows into a savings summary."""

from __future__ import annotations

from agentfold.gateway.dashboard import (
    filter_events,
    format_html,
    format_text,
    load_events,
    summarize,
    summarize_by_key,
)

_ROWS = [
    {"mode": "active", "tier": "cheap", "cost_usd": 0.001, "verifier": "binary"},
    {"mode": "active", "tier": "cheap", "cost_usd": 0.001, "verifier": "binary"},
    {"mode": "active", "tier": "full", "cost_usd": 0.010, "verifier": "binary"},  # escalated
    {"mode": "shadow", "tier": "full", "cost_usd": 0.013, "verifier": "binary",
     "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
    {"mode": "shadow", "tier": "full", "cost_usd": 0.013, "verifier": "binary",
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


def test_quality_checked_requires_binary_or_scored() -> None:
    # all shadow rows used binary -> quality-gated.
    s = summarize(_ROWS)
    assert s.saving_quality_checked is True
    assert s.shadow_verifiers == {"binary": 2}
    assert "NOT quality-checked" not in format_text(s)


def test_heuristic_saving_flagged_not_quality_checked() -> None:
    rows = [
        {"mode": "shadow", "tier": "full", "cost_usd": 0.01, "verifier": "heuristic",
         "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
    ]
    s = summarize(rows)
    assert s.saving_quality_checked is False
    text = format_text(s)
    assert "NOT quality-checked" in text
    assert "⚠ not quality-checked" in format_html(s)


def test_agreement_rate_and_headline() -> None:
    rows = [
        {"mode": "shadow", "tier": "full", "cost_usd": 0.01, "verifier": "binary",
         "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009,
         "would_be_agree": True},
        {"mode": "shadow", "tier": "full", "cost_usd": 0.01, "verifier": "binary",
         "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009,
         "would_be_agree": False},
    ]
    s = summarize(rows)
    assert s.agreement_judged == 2 and s.agreement_count == 1
    assert abs(s.agreement_rate - 0.5) < 1e-9
    text = format_text(s)
    assert "QUALITY" in text and "agreement" in text
    assert "agreement" in format_html(s).lower()


def test_active_monitoring_and_floor_in_dashboard() -> None:
    rows = [
        {"mode": "active", "tier": "cheap", "cost_usd": 0.001, "verifier": "binary",
         "monitored_agree": True},
        {"mode": "active", "tier": "cheap", "cost_usd": 0.001, "verifier": "binary",
         "monitored_agree": False},
        {"mode": "active", "tier": "full", "cost_usd": 0.01, "verifier": "binary",
         "reason": "quality-floor"},
    ]
    s = summarize(rows)
    assert s.active_monitored == 2
    assert abs(s.active_agreement_rate - 0.5) < 1e-9
    assert s.floor_forced == 1
    text = format_text(s)
    assert "live agreement" in text and "quality-floor" in text


def test_agreement_absent_reports_not_measured() -> None:
    rows = [
        {"mode": "shadow", "tier": "full", "cost_usd": 0.01, "verifier": "binary",
         "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
    ]
    s = summarize(rows)
    assert s.agreement_judged == 0
    assert "not measured" in format_text(s)


def test_missing_verifier_treated_as_unchecked() -> None:
    rows = [
        {"mode": "shadow", "tier": "full", "cost_usd": 0.01,
         "would_be_tier": "cheap", "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
    ]
    assert summarize(rows).saving_quality_checked is False


def test_format_text_and_html_smoke() -> None:
    s = summarize(_ROWS)
    text = format_text(s)
    assert "savings dashboard" in text and "SAVING" in text
    html = format_html(s)
    assert html.startswith("<!doctype html>") and "agentfold gateway" in html


_MULTI = [
    {"ts": "2026-11-27T10:00:00+00:00", "key": "…aaaa", "route": "r1",
     "mode": "active", "tier": "cheap", "cost_usd": 0.001, "status": 200},
    {"ts": "2026-11-27T12:00:00+00:00", "key": "…bbbb", "route": "r2",
     "mode": "active", "tier": "full", "cost_usd": 0.01, "status": 200},
    {"ts": "2026-11-28T09:00:00+00:00", "key": "…aaaa", "route": "r1",
     "mode": "error", "tier": "error", "status": 401},
]


def test_filter_by_time_window() -> None:
    out = filter_events(
        _MULTI, since="2026-11-27T11:00:00+00:00", until="2026-11-28T00:00:00+00:00"
    )
    assert len(out) == 1 and out[0]["key"] == "…bbbb"


def test_filter_by_route_and_key() -> None:
    assert len(filter_events(_MULTI, route="r1")) == 2
    assert len(filter_events(_MULTI, key="aaaa")) == 2


def test_summarize_by_key() -> None:
    by = summarize_by_key(_MULTI)
    assert set(by) == {"…aaaa", "…bbbb"}
    assert by["…aaaa"].n_errors == 1  # the 401 belongs to aaaa
    assert by["…bbbb"].full_count == 1


def test_load_events_roundtrip(tmp_path) -> None:
    import json

    p = tmp_path / "events.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n", encoding="utf-8")
    assert summarize(load_events(p)).n == 5
