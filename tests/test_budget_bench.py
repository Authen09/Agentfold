"""Acc@B runner: survey/summary accounting + flat solver (offline, scripted provider)."""

from __future__ import annotations

from agentfold.bench import budget_bench as bb
from agentfold.budget.gaia import GaiaTask
from agentfold.llm.types import LLMResponse, Usage


def _tasks() -> list[GaiaTask]:
    return [GaiaTask("easy", "2+2?", "4", 1), GaiaTask("hard", "capital of France?", "paris", 1)]


def _stub_solver(task: GaiaTask, budget: float) -> bb.AnswerResult:
    """Headroom simulator: more budget -> more correct answers, more cost."""
    if budget < 0.05:
        return bb.AnswerResult(answer="", cost_usd=budget, error="budget_exceeded")
    if budget < 0.10:
        ans = "4" if task.task_id == "easy" else "wrong"  # only easy solved
        return bb.AnswerResult(answer=ans, cost_usd=0.03)
    ans = "4" if task.task_id == "easy" else "Paris"  # both solved
    return bb.AnswerResult(answer=ans, cost_usd=0.06)


def test_run_and_summarize_accuracy_rises_with_budget() -> None:
    tasks = _tasks()
    budgets = [0.02, 0.05, 0.10]
    runs = bb.run_budget_survey(tasks, budgets, _stub_solver)
    assert len(runs) == 6  # 2 tasks x 3 budgets
    rows = bb.summarize(runs)
    assert [r.budget_usd for r in rows] == [0.02, 0.05, 0.10]  # ascending

    low, mid, high = rows
    assert low.accuracy == 0.0 and low.n_over_budget == 2  # nothing finished
    assert mid.accuracy == 0.5 and mid.n_correct == 1  # easy only
    assert high.accuracy == 1.0 and high.n_correct == 2  # both ("Paris" ~ "paris")


def test_accatbudget_cost_and_utilization() -> None:
    row = bb.AccAtBudget(budget_usd=0.10, n=2, n_correct=1,
                         total_cost_usd=0.06, n_over_budget=0)
    assert row.accuracy == 0.5
    assert row.mean_cost_usd == 0.03
    assert abs(row.budget_utilization - 0.3) < 1e-9  # 0.03 / 0.10
    d = row.as_dict()
    assert d["accuracy"] == 0.5 and d["budget_utilization"] == 0.3


class _Script:
    def __init__(self, text: str, usage: Usage) -> None:
        self.text, self.usage = text, usage

    def complete(self, *, model: str, system: str | None, messages: object,
                 cache: bool = False) -> LLMResponse:
        return LLMResponse(text=self.text, model=model, usage=self.usage)


def test_flat_solver_answers_within_budget() -> None:
    provider = _Script("4", Usage(input_tokens=50, output_tokens=2))
    solver = bb.make_flat_solver(lambda: provider, "claude-haiku-5-5")
    res = solver(GaiaTask("t", "2+2?", "4", 1), 1.0)
    assert res.answer == "4" and res.error == "" and res.cost_usd > 0


def test_flat_solver_budget_exceeded_returns_partial_not_raise() -> None:
    # a huge-usage response under a tiny cap trips the post-call budget check
    provider = _Script("4", Usage(input_tokens=5_000_000, output_tokens=1_000_000))
    solver = bb.make_flat_solver(lambda: provider, "claude-haiku-5-5")
    res = solver(GaiaTask("t", "2+2?", "4", 1), 0.001)
    assert res.error == "budget_exceeded"
    assert res.answer == ""
    assert res.cost_usd > 0  # the call happened and was charged
