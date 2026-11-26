"""Savings dashboard: aggregate the gateway's per-request event log (design §7 G3).

Turns the JSONL the running gateway writes (one ``event_row`` per request) into a
summary: tier split, escalation rate, actual spend, and — for shadow-mode traffic
— the measured would-be route saving. This is what converts "proven on a
benchmark" into "here is what routing does on YOUR real traffic": run a key in
shadow mode for a while, then point this at the log.

``summarize`` is a pure function over rows (tested offline); ``main`` is the CLI.

Note on active-mode saving: active requests only run the tier they used, so the
log has no always-full counterfactual for cheap-accepted requests — a real saving
number needs **shadow** mode (which does compute it). For active traffic the
dashboard reports utilization (tier split + actual spend) honestly, not a saving.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Verifiers that actually check the cheap answer's quality before accepting it.
# A saving measured with any OTHER verifier is cost-only (quality unguarded).
_QUALITY_VERIFIERS = {"binary", "scored"}


@dataclass
class DashboardSummary:
    n: int
    n_active: int
    n_shadow: int
    cheap_count: int
    full_count: int
    active_escalation_rate: float  # among active requests, fraction served by full
    actual_spend_usd: float
    # Shadow-only measured saving (the validation number):
    shadow_always_full_usd: float
    shadow_would_be_usd: float
    shadow_saving_usd: float
    shadow_saving_pct: float
    # Verifier modes seen among shadow rows, and whether the saving is quality-gated.
    shadow_verifiers: dict[str, int] = field(default_factory=dict)
    saving_quality_checked: bool = False
    # Measured quality: cheap-vs-full agreement on shadow traffic.
    agreement_judged: int = 0  # shadow rows that were judged
    agreement_count: int = 0  # of those, how many agreed
    agreement_rate: float = 0.0  # agree / judged (0 if none judged)
    # Active-mode quality floor (Phase B): live monitored agreement + tighten count.
    active_monitored: int = 0  # active requests sampled for agreement
    active_agreement_rate: float = 0.0  # agree / monitored (live quality in active)
    floor_forced: int = 0  # requests sent to full by the quality-floor controller
    n_errors: int = 0  # failed/rejected requests (4xx/5xx) logged as error events

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in (
            "actual_spend_usd", "shadow_always_full_usd",
            "shadow_would_be_usd", "shadow_saving_usd",
        ):
            d[k] = round(d[k], 8)
        d["active_escalation_rate"] = round(d["active_escalation_rate"], 4)
        d["shadow_saving_pct"] = round(d["shadow_saving_pct"], 2)
        return d


def load_events(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def filter_events(
    rows: list[dict[str, Any]],
    *,
    since: str | None = None,
    until: str | None = None,
    route: str | None = None,
    key: str | None = None,
) -> list[dict[str, Any]]:
    """Filter event rows by ISO-timestamp window, route, and/or key suffix.

    ``since``/``until`` are ISO-8601 strings compared lexically (valid for UTC
    ISO timestamps). ``key`` matches the redacted key's trailing chars.
    """
    def keep(r: dict[str, Any]) -> bool:
        ts = str(r.get("ts", ""))
        if since and ts < since:
            return False
        if until and ts > until:
            return False
        if route is not None and r.get("route") != route:
            return False
        if key is not None and not str(r.get("key", "")).endswith(key):
            return False
        return True

    return [r for r in rows if keep(r)]


def summarize_by_key(rows: list[dict[str, Any]]) -> dict[str, DashboardSummary]:
    """One summary per API key (tenant), for a multi-tenant breakdown."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(str(r.get("key", "?")), []).append(r)
    return {k: summarize(v) for k, v in sorted(by.items())}


def summarize(rows: list[dict[str, Any]]) -> DashboardSummary:
    n_active = n_shadow = cheap = full = active_full = 0
    spend = 0.0
    s_full = s_would = s_saving = 0.0
    shadow_verifiers: dict[str, int] = {}
    agree_judged = agree_count = 0
    act_mon = act_agree = floor_forced = n_errors = 0
    for r in rows:
        mode = r.get("mode")
        tier = r.get("tier")
        if mode == "error" or (isinstance(r.get("status"), int) and r["status"] >= 400):
            n_errors += 1
            continue  # errors don't count toward tier/spend/saving aggregates
        spend += float(r.get("cost_usd", 0.0) or 0.0)
        if tier == "cheap":
            cheap += 1
        elif tier == "full":
            full += 1
        if r.get("reason") == "quality-floor":
            floor_forced += 1
        if mode == "active":
            n_active += 1
            if tier == "full":
                active_full += 1
            if r.get("monitored_agree") is not None:
                act_mon += 1
                if r["monitored_agree"]:
                    act_agree += 1
        elif mode == "shadow":
            n_shadow += 1
            would = float(r.get("would_be_cost_usd", 0.0) or 0.0)
            saving = float(r.get("would_be_saving_usd", 0.0) or 0.0)
            s_would += would
            s_saving += saving
            s_full += would + saving
            v = str(r.get("verifier", "unknown"))
            shadow_verifiers[v] = shadow_verifiers.get(v, 0) + 1
            if "would_be_agree" in r and r["would_be_agree"] is not None:
                agree_judged += 1
                if r["would_be_agree"]:
                    agree_count += 1
    # The saving is quality-gated only if EVERY shadow request used a verifier
    # that actually checks the cheap answer (binary/scored). A heuristic/off/
    # unknown verifier makes the saving cost-only.
    quality_checked = n_shadow > 0 and all(
        v in _QUALITY_VERIFIERS for v in shadow_verifiers
    )
    return DashboardSummary(
        n=len(rows),
        n_active=n_active,
        n_shadow=n_shadow,
        cheap_count=cheap,
        full_count=full,
        active_escalation_rate=(active_full / n_active) if n_active else 0.0,
        actual_spend_usd=spend,
        shadow_always_full_usd=s_full,
        shadow_would_be_usd=s_would,
        shadow_saving_usd=s_saving,
        shadow_saving_pct=(s_saving / s_full * 100.0) if s_full else 0.0,
        shadow_verifiers=shadow_verifiers,
        saving_quality_checked=quality_checked,
        agreement_judged=agree_judged,
        agreement_count=agree_count,
        agreement_rate=(agree_count / agree_judged) if agree_judged else 0.0,
        active_monitored=act_mon,
        active_agreement_rate=(act_agree / act_mon) if act_mon else 0.0,
        floor_forced=floor_forced,
        n_errors=n_errors,
    )


def format_text(s: DashboardSummary) -> str:
    out = [
        "\n=== agentfold gateway — savings dashboard ===",
        f"requests:        {s.n}  (active {s.n_active}, shadow {s.n_shadow}, errors {s.n_errors})",
        f"tier split:      cheap {s.cheap_count} / full {s.full_count}",
        f"actual spend:    ${s.actual_spend_usd:.6f}",
    ]
    if s.n_active:
        out.append(f"active escalation: {s.active_escalation_rate * 100:.1f}% served by full")
        if s.active_monitored:
            out.append(
                f"active quality:    {s.active_agreement_rate * 100:.1f}% live agreement "
                f"(monitored {s.active_monitored})"
            )
        if s.floor_forced:
            out.append(
                f"quality-floor:     forced full on {s.floor_forced} request(s) to hold quality"
            )
    if s.n_shadow:
        verifiers = ", ".join(f"{k}×{v}" for k, v in sorted(s.shadow_verifiers.items()))
        out += [
            "--- shadow-measured saving ---",
            f"verifier:        {verifiers}",
            f"always-full:     ${s.shadow_always_full_usd:.6f}",
            f"routed would-be: ${s.shadow_would_be_usd:.6f}",
            f"SAVING:          ${s.shadow_saving_usd:.6f}  ({s.shadow_saving_pct:.1f}%)",
        ]
        if s.agreement_judged:
            out.append(
                f"QUALITY:         {s.agreement_rate * 100:.1f}% cheap-vs-full agreement "
                f"(judged {s.agreement_judged}/{s.n_shadow})"
            )
            out.append(
                f"  -> headline: {s.shadow_saving_pct:.0f}% cheaper at "
                f"{s.agreement_rate * 100:.0f}% agreement with the full model, on this traffic."
            )
        else:
            out.append("QUALITY:         not measured (agreement judge off)")
        if not s.saving_quality_checked:
            out.append(
                "⚠ NOT quality-checked: this saving used a verifier that does not "
                "check the cheap answer (heuristic/off/unknown). It is a COST figure "
                "only — re-run with verifier=binary or scored to gate quality before "
                "trusting it."
            )
    else:
        out.append("(no shadow traffic -> no saving number; run a key in shadow mode to measure)")
    return "\n".join(out) + "\n"


def format_html(s: DashboardSummary) -> str:
    if s.n_shadow:
        warn = (
            ""
            if s.saving_quality_checked
            else " <span style='color:#b00'>⚠ not quality-checked "
            "(heuristic/off verifier — cost only)</span>"
        )
        quality_row = (
            f"<tr><td>Quality (cheap-vs-full agreement)</td><td><b>"
            f"{s.agreement_rate * 100:.1f}%</b> "
            f"(judged {s.agreement_judged}/{s.n_shadow})</td></tr>"
            if s.agreement_judged
            else "<tr><td>Quality</td><td>not measured (agreement judge off)</td></tr>"
        )
        saving_block = (
            f"<tr><td>Would-be saving (shadow)</td><td><b>${s.shadow_saving_usd:.4f} "
            f"({s.shadow_saving_pct:.1f}%)</b>{warn}</td></tr>\n{quality_row}"
        )
    else:
        saving_block = "<tr><td>Saving</td><td>run shadow mode to measure</td></tr>"
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>agentfold gateway — savings</title>
<style>body{{font:14px system-ui,sans-serif;margin:2rem;color:#111}}
table{{border-collapse:collapse}}td{{padding:.3rem .8rem;border-bottom:1px solid #eee}}
h1{{font-size:1.2rem}}</style></head><body>
<h1>agentfold gateway — savings</h1>
<table>
<tr><td>Requests</td><td>{s.n} (active {s.n_active}, shadow {s.n_shadow})</td></tr>
<tr><td>Tier split</td><td>cheap {s.cheap_count} / full {s.full_count}</td></tr>
<tr><td>Actual spend</td><td>${s.actual_spend_usd:.4f}</td></tr>
<tr><td>Active escalation</td><td>{s.active_escalation_rate * 100:.1f}%</td></tr>
{saving_block}
</table>
<p style="color:#666">Saving is measured on observed traffic; not a guarantee for future.</p>
</body></html>"""


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Aggregate the gateway event log.")
    ap.add_argument("events", help="path to the gateway events JSONL")
    ap.add_argument("--html", default="", help="also write an HTML dashboard here")
    ap.add_argument("--since", default=None, help="only events at/after this ISO timestamp")
    ap.add_argument("--until", default=None, help="only events at/before this ISO timestamp")
    ap.add_argument("--route", default=None, help="only this route")
    ap.add_argument("--key", default=None, help="only this key (match trailing chars)")
    ap.add_argument("--by-key", action="store_true", help="per-key (tenant) breakdown")
    args = ap.parse_args(argv)

    rows = filter_events(
        load_events(args.events),
        since=args.since, until=args.until, route=args.route, key=args.key,
    )
    if args.by_key:
        for k, s in summarize_by_key(rows).items():
            print(f"\n### key {k}")
            print(format_text(s))
    else:
        summary = summarize(rows)
        print(format_text(summary))
        if args.html:
            Path(args.html).write_text(format_html(summary), encoding="utf-8")
            print(f"HTML dashboard written to {args.html}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
