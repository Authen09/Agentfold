"""Phase 1 — oracle + baselines measurement (offline, deterministic).

Scripted RouteItems with known correctness/cost exercise every strategy; a final
test locks the real committed survey artifact's aggregates.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentfold.bench import route_baselines as rb


def _items() -> list[rb.RouteItem]:
    # A: cheap right / full right     C: cheap right / full wrong
    # B: cheap wrong / full right     D: cheap wrong / full wrong
    # Costs: cheap $1, full $10 for all. Questions differ in length for the heuristic.
    long_q = "a much longer question body here..."  # 35 chars, > the len-20 threshold
    return [
        rb.RouteItem("A", "s", "mc", "short q", "x", True, True, 1.0, 10.0),
        rb.RouteItem("B", "s", "mc", long_q, "x", False, True, 1.0, 10.0),
        rb.RouteItem("C", "s", "mc", "short q", "x", True, False, 1.0, 10.0),
        rb.RouteItem("D", "s", "mc", long_q, "x", False, False, 1.0, 10.0),
    ]


def test_load_route_items(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    rec = {
        "id": "gsm8k:0", "source": "gsm8k", "kind": "numeric",
        "question": "q?", "answer": "100",
        "cheap_correct": True, "full_correct": False,
        "cheap_usd": 1.5e-05, "full_usd": 2.3e-04,
    }
    p.write_text(json.dumps(rec) + "\n")
    items = rb.load_route_items(p)
    assert len(items) == 1
    it = items[0]
    assert it.id == "gsm8k:0" and it.source == "gsm8k" and it.kind == "numeric"
    assert it.cheap_correct is True and it.full_correct is False
    assert it.cheap_usd == 1.5e-05 and it.full_usd == 2.3e-04
    assert it.solvable is True  # cheap is right


def test_solvable() -> None:
    items = _items()
    assert [it.solvable for it in items] == [True, True, True, False]


def test_always_cheap() -> None:
    s = rb.always_cheap(_items())
    assert s.name == "always-CHEAP"
    assert s.n == 4 and s.n_full == 0
    assert s.n_correct == 2  # A, C
    assert s.quality == 0.5
    assert s.cost_usd == 4.0  # 4 * $1


def test_always_full() -> None:
    s = rb.always_full(_items())
    assert s.n_full == 4
    assert s.n_correct == 2  # A, B
    assert s.quality == 0.5
    assert s.cost_usd == 40.0  # 4 * $10


def test_oracle_dominates_full() -> None:
    items = _items()
    o = rb.oracle(items)
    full = rb.always_full(items)
    # Oracle serves cheap whenever cheap is right (A, C), escalates otherwise (B, D).
    assert o.n_full == 2
    assert o.n_correct == 3  # solvable: A, B, C
    assert o.quality == 0.75
    # cost: A cheap 1, B full 10, C cheap 1, D full 10 = 22
    assert o.cost_usd == 22.0
    # the ceiling: at least full quality, strictly cheaper
    assert o.quality >= full.quality
    assert o.cost_usd < full.cost_usd


def test_evaluate_custom_decider() -> None:
    items = _items()
    # route only item B and D to full (by id)
    s = rb.evaluate(items, lambda it: it.id in {"B", "D"}, "custom")
    assert s.n_full == 2
    # A cheap(right), B full(right), C cheap(right), D full(wrong) -> 3 correct
    assert s.n_correct == 3
    assert s.cost_usd == 22.0


def test_by_length_decider() -> None:
    items = _items()
    # threshold 20 chars: B (len 32) and D (len 31) are "long" -> full; A,C short -> cheap
    s = rb.evaluate(items, rb.by_length(20), "len20")
    assert s.n_full == 2
    assert {it.id for it in items if rb.by_length(20)(it)} == {"B", "D"}
    # same routing as the custom decider above
    assert s.n_correct == 3 and s.cost_usd == 22.0


def test_by_keyword_decider() -> None:
    items = [
        rb.RouteItem("K", "s", "t", "please CALCULATE the total", "x", False, True, 1.0, 10.0),
        rb.RouteItem("L", "s", "t", "what color is the sky", "x", True, True, 1.0, 10.0),
    ]
    dec = rb.by_keyword(["calculate"])
    assert dec(items[0]) is True   # keyword present (case-insensitive)
    assert dec(items[1]) is False
    s = rb.evaluate(items, dec, "kw")
    assert s.n_full == 1 and s.n_correct == 2  # K->full(right), L->cheap(right)


def test_random_frontier_closed_form() -> None:
    items = _items()
    # f=0 == always cheap; f=1 == always full
    q0, c0 = rb.random_point(items, 0.0)
    assert q0 == 0.5 and c0 == 4.0
    q1, c1 = rb.random_point(items, 1.0)
    assert q1 == 0.5 and c1 == 40.0
    # f=0.5: expected quality 0.5, expected cost 22 (midpoint)
    qh, ch = rb.random_point(items, 0.5)
    assert abs(qh - 0.5) < 1e-9
    assert abs(ch - 22.0) < 1e-9


def test_random_is_linear_between_baselines() -> None:
    items = _items()
    cheap, full = rb.always_cheap(items), rb.always_full(items)
    for f in (0.2, 0.37, 0.6, 0.8):
        q, c = rb.random_point(items, f)
        assert abs(q - ((1 - f) * cheap.quality + f * full.quality)) < 1e-9
        assert abs(c - ((1 - f) * cheap.cost_usd + f * full.cost_usd)) < 1e-9


def test_savings_fraction() -> None:
    items = _items()
    full = rb.always_full(items)
    o = rb.oracle(items)
    # oracle 22 vs full 40 -> 45% saved
    assert abs(rb.savings(o, full) - (1 - 22.0 / 40.0)) < 1e-9
    assert rb.savings(full, full) == 0.0


def test_sweep_and_min_cost_at_quality() -> None:
    items = _items()
    strategies = rb.sweep_length(items, [0, 10, 20, 100])
    assert all(isinstance(s, rb.Strategy) for s in strategies)
    # threshold 0 routes everything to full; threshold 100 routes nothing
    by_t = {s.name: s for s in strategies}
    assert by_t["len>=0"].n_full == 4
    assert by_t["len>=100"].n_full == 0
    # cheapest strategy reaching quality >= 0.75 among the sweep
    best = rb.min_cost_at_quality(strategies, 0.75)
    # only threshold 20 (route B,D to full) reaches 0.75 here at cost 22
    assert best is not None and best.quality >= 0.75
    assert best.cost_usd == 22.0
    # an impossible bar returns None
    assert rb.min_cost_at_quality(strategies, 0.99) is None


def test_strategy_as_dict_and_props() -> None:
    s = rb.oracle(_items())
    d = s.as_dict()
    assert d["name"] == "oracle" and d["n"] == 4 and d["n_correct"] == 3
    assert abs(s.cost_per_query - 22.0 / 4) < 1e-9
    assert abs(s.full_rate - 0.5) < 1e-9


def test_oracle_cheap_on_futile_is_cost_floor() -> None:
    items = _items()
    o = rb.oracle(items)
    o_floor = rb.oracle(items, escalate_futile=False)
    # same quality (futile items are wrong either way), but strictly cheaper:
    # item D (both wrong) is served cheap ($1) instead of full ($10).
    assert o_floor.n_correct == o.n_correct == 3
    assert o_floor.cost_usd < o.cost_usd
    assert o_floor.cost_usd == 1.0 + 10.0 + 1.0 + 1.0  # A,C,D cheap; B full
    assert o_floor.n_full == 1  # only B (the genuine needs_full item)


def test_by_word_count_decider() -> None:
    items = [
        rb.RouteItem("A", "s", "t", "one two three four five", "x", False, True, 1.0, 10.0),
        rb.RouteItem("B", "s", "t", "short", "x", True, True, 1.0, 10.0),
    ]
    dec = rb.by_word_count(3)
    assert dec(items[0]) is True and dec(items[1]) is False


def test_any_of_combinator() -> None:
    items = _items()
    # length OR keyword: B/D are long (len decider), none has the keyword here
    combined = rb.any_of(rb.by_length(20), rb.by_keyword(["nonexistent-token"]))
    assert {it.id for it in items if combined(it)} == {"B", "D"}
    # with a keyword that matches A ("short q" has no kw; use "short"):
    combined2 = rb.any_of(rb.by_length(1000), rb.by_keyword(["short"]))
    assert {it.id for it in items if combined2(it)} == {"A", "C"}


def test_bootstrap_ci_is_deterministic_and_ordered() -> None:
    items = rb.load_route_items(_ARTIFACT)
    stat = lambda s: rb.savings(rb.oracle(s), rb.always_full(s))  # noqa: E731
    lo1, hi1 = rb.bootstrap_ci(items, stat, n_boot=500, seed=7)
    lo2, hi2 = rb.bootstrap_ci(items, stat, n_boot=500, seed=7)
    assert (lo1, hi1) == (lo2, hi2)  # same seed -> identical
    assert lo1 <= hi1
    point = rb.savings(rb.oracle(items), rb.always_full(items))
    assert lo1 <= point <= hi1  # the CI brackets the point estimate
    # a different seed gives a (slightly) different interval
    assert rb.bootstrap_ci(items, stat, n_boot=500, seed=8) != (lo1, hi1)


def test_bootstrap_ci_collapses_when_no_variance() -> None:
    # every item identical -> every resample identical -> zero-width CI at the value
    items = [rb.RouteItem(str(i), "s", "t", "q", "x", True, True, 1.0, 10.0) for i in range(10)]
    lo, hi = rb.bootstrap_ci(items, lambda s: rb.always_cheap(s).quality, n_boot=50, seed=1)
    assert lo == hi == 1.0


def test_percentile_linear_interpolation() -> None:
    vals = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert rb._percentile(vals, 50) == 2.0
    assert rb._percentile(vals, 25) == 1.0
    assert rb._percentile(vals, 0) == 0.0
    assert rb._percentile(vals, 100) == 4.0
    assert rb._percentile([], 50) == 0.0
    assert rb._percentile([7.0], 33) == 7.0


# --- regression lock on the real committed survey artifact (offline) ----------

_ARTIFACT = Path(__file__).resolve().parent.parent / "docs" / "route_survey_mixed.jsonl"


def test_real_artifact_aggregates_match_phase0_doc() -> None:
    items = rb.load_route_items(_ARTIFACT)
    assert len(items) == 119
    cheap = rb.always_cheap(items)
    full = rb.always_full(items)
    oracle = rb.oracle(items)
    # locks the hardened Phase-0 numbers the artifact was built from
    assert cheap.n_correct == 76 and full.n_correct == 106
    assert sum(it.solvable for it in items) == 108  # oracle ceiling (cheap-or-full-right)
    assert oracle.n_correct == 108
    assert abs(cheap.cost_usd - 0.004896) < 1e-6
    assert abs(full.cost_usd - 0.10834) < 1e-5
