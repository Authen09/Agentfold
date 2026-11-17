"""Phase 5 benchmark derivations + quality gate + measurement wiring (offline)."""
from __future__ import annotations

from pathlib import Path

from agentfold.bench import route_bench as rb
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.route.verifier import Verdict


def _items() -> list[rb.BenchItem]:
    # cheap=$1, full=$10, verify=$0.5; features.word_count drives the naive decider.
    return [
        # A: cheap right, full right, verifier confident, short
        rb.BenchItem("A", True, True, 1.0, 10.0, True, 0.5, features={"word_count": 1}),
        # B: cheap wrong, full right, verifier NOT confident (genuine escalation), short
        rb.BenchItem("B", False, True, 1.0, 10.0, False, 0.5, features={"word_count": 1}),
        # C: both wrong, verifier NOT confident, long
        rb.BenchItem("C", False, False, 1.0, 10.0, False, 0.5, features={"word_count": 20}),
        # D: cheap right, full right, verifier NOT confident (over-escalates a good cheap), long
        rb.BenchItem("D", True, True, 1.0, 10.0, False, 0.5, features={"word_count": 20}),
    ]


def test_always_cheap_and_full() -> None:
    items = _items()
    ac, af = rb.always_cheap(items), rb.always_full(items)
    assert ac.quality == 0.5 and ac.cost_usd == 4.0 and ac.n_full == 0
    assert af.quality == 0.75 and af.cost_usd == 40.0 and af.full_rate == 1.0


def test_oracle_serves_cheapest_correct() -> None:
    o = rb.oracle(_items())
    assert o.n_correct == 3  # A,B,D solvable; C unsolvable
    assert o.cost_usd == 13.0  # A:1 + B:10 + C:1(cheapest, wrong) + D:1
    assert o.n_full == 1  # only B needed full


def test_cascade_escalates_on_low_confidence_and_counts_overhead() -> None:
    c = rb.cascade(_items())
    # every item pays cheap+verify (1.5); B,C,D escalate (+10 each)
    assert c.cost_usd == 1.5 * 4 + 10.0 * 3
    assert c.n_correct == 3  # A(cheap right), B(full right), D(full right); C wrong
    assert c.n_full == 3


def test_naive_heuristic_by_word_count() -> None:
    n = rb.naive_heuristic(_items(), rb.by_word_count(5))
    # A,B -> cheap ; C,D -> full
    assert n.n_full == 2
    assert n.cost_usd == 1.0 + 1.0 + 10.0 + 10.0
    assert n.n_correct == 2  # A cheap-right, D full-right


def test_quality_gate_pass_and_fail() -> None:
    full = rb.StrategyResult("always_full", 100, 90, 40.0)  # quality 0.90
    naive = rb.StrategyResult("naive_heuristic", 100, 70, 25.0)  # 0.70
    good = rb.StrategyResult("cascade", 100, 88, 20.0)  # 0.88 >= 0.873, cheaper, beats naive
    assert rb.quality_gate(good, full, naive)["passed"] is True
    weak = rb.StrategyResult("cascade", 100, 80, 20.0)  # 0.80 < 0.873 -> fails quality
    assert rb.quality_gate(weak, full, naive)["holds_quality"] is False
    pricey = rb.StrategyResult("cascade", 100, 90, 41.0)  # not cheaper than full
    assert rb.quality_gate(pricey, full, naive)["cheaper_than_full"] is False


def test_measure_bench_items_wiring(tmp_path: Path) -> None:
    dataset = [
        {"id": "t1", "question": "2+2?", "answer": "4", "kind": "numeric",
         "source": "x", "choices": []},
        {"id": "t2", "question": "capital of France?", "answer": "paris", "kind": "text",
         "source": "x", "choices": []},
    ]

    def make_client() -> BudgetedClient:
        return BudgetedClient(FakeLLM(), max_usd=10.0, log_path=tmp_path / "r.jsonl")

    def stub_verifier(client: object, model: str):  # type: ignore[no-untyped-def]
        return lambda q, a: Verdict(confident=True, reason="stub", cost_usd=0.0)

    items = rb.measure_bench_items(
        dataset, make_client=make_client,
        cheap_model="claude-haiku-5-5", full_model="claude-sonnet-5-5",
        verifier_factory=stub_verifier,
    )
    assert [i.id for i in items] == ["t1", "t2"]
    assert all(i.cheap_usd > 0 and i.full_usd > 0 for i in items)
    assert all(i.verify_confident is True for i in items)
    assert all(i.cheap_answer and i.full_answer for i in items)  # raw answers stored
    assert all("word_count" in i.features for i in items)
