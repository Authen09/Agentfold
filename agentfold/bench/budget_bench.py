"""Acc@B headroom runner (BUDGET_PROJECT.md Phase 0).

Runs each GAIA task under a per-query budget B and records whether it was answered
correctly and what it actually cost. Comparing a flat single-pass solver against a
tool-using ReAct agent across a budget grid answers the Phase-0 headroom question:
does accuracy rise as B grows, and is the budget under-utilized (cost plateauing
below B)? That gap is the headroom a budget-aware orchestrator could exploit.

Every result is **Acc@B** — accuracy with the cost that bought it (hard rule #9). The
budget is enforced per query by ``BudgetedClient(max_usd=B)``; a solver that trips it
returns its partial answer rather than raising, so one over-budget task never aborts the
survey. The accounting/summary is pure and tested offline with a stub solver; the live
solvers (flat, ReAct-over-smolagents) are injected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agentfold.budget.gaia import GaiaTask
from agentfold.llm.types import BudgetExceeded

# GAIA grades a quasi-exact match, so the solver must emit only the answer.
GAIA_ANSWER_HINT = (
    "\n\nFinish by giving ONLY the final answer — a number, a word, or a short "
    "comma-separated list — with no units, labels, or extra words."
)


@dataclass
class AnswerResult:
    """What a solver returns for one task: its answer, what it cost, any error."""

    answer: str
    cost_usd: float
    error: str = ""


# A Solver answers one task under a budget and must NOT raise on budget exhaustion.
Solver = Callable[[GaiaTask, float], AnswerResult]


@dataclass(frozen=True)
class TaskRun:
    task_id: str
    budget_usd: float
    correct: bool
    cost_usd: float
    answer: str
    error: str = ""


@dataclass(frozen=True)
class AccAtBudget:
    budget_usd: float
    n: int
    n_correct: int
    total_cost_usd: float
    n_over_budget: int

    @property
    def accuracy(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def mean_cost_usd(self) -> float:
        return self.total_cost_usd / self.n if self.n else 0.0

    @property
    def budget_utilization(self) -> float:
        """Mean actual spend as a fraction of B (low => budget left on the table)."""
        return self.mean_cost_usd / self.budget_usd if self.budget_usd else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "budget_usd": round(self.budget_usd, 6),
            "n": self.n,
            "n_correct": self.n_correct,
            "accuracy": round(self.accuracy, 4),
            "mean_cost_usd": round(self.mean_cost_usd, 6),
            "budget_utilization": round(self.budget_utilization, 4),
            "n_over_budget": self.n_over_budget,
        }


def run_budget_survey(
    tasks: Sequence[GaiaTask],
    budgets: Sequence[float],
    solver: Solver,
) -> list[TaskRun]:
    """Run every task at every budget; grade each with the official GAIA scorer."""
    runs: list[TaskRun] = []
    for b in budgets:
        for t in tasks:
            res = solver(t, b)
            runs.append(
                TaskRun(
                    task_id=t.task_id,
                    budget_usd=b,
                    correct=t.score(res.answer),
                    cost_usd=res.cost_usd,
                    answer=res.answer,
                    error=res.error,
                )
            )
    return runs


def summarize(runs: Sequence[TaskRun]) -> list[AccAtBudget]:
    """Aggregate runs into one Acc@B row per budget (ascending)."""
    budgets = sorted({r.budget_usd for r in runs})
    out: list[AccAtBudget] = []
    for b in budgets:
        rs = [r for r in runs if r.budget_usd == b]
        out.append(
            AccAtBudget(
                budget_usd=b,
                n=len(rs),
                n_correct=sum(1 for r in rs if r.correct),
                total_cost_usd=sum(r.cost_usd for r in rs),
                n_over_budget=sum(1 for r in rs if r.error == "budget_exceeded"),
            )
        )
    return out


# --- live solvers (injected; smolagents imported lazily) ----------------------


def make_flat_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    system: str = "You are a careful assistant.",
) -> Solver:
    """A one-shot, no-tools solver: ask the model directly under budget B."""
    from agentfold.llm.client import BudgetedClient

    def solve(task: GaiaTask, budget_usd: float) -> AnswerResult:
        client = BudgetedClient(provider_factory(), max_usd=budget_usd)
        try:
            resp = client.call(
                model=model_id,
                system=system,
                messages=[{"role": "user", "content": task.question + GAIA_ANSWER_HINT}],
                label="budget:flat",
            )
            return AnswerResult(answer=resp.text.strip(), cost_usd=client.spent_usd)
        except BudgetExceeded:
            return AnswerResult(answer="", cost_usd=client.spent_usd, error="budget_exceeded")

    return solve


def make_react_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    tools_factory: Callable[[], list[Any]] | None = None,
    max_steps: int = 8,
    prompt_fn: Callable[[GaiaTask, float], str] | None = None,
    label: str = "budget:react",
) -> Solver:
    """A tool-using ReAct solver: a smolagents CodeAgent metered through BudgetedClient.

    ``prompt_fn(task, budget)`` builds the agent's task prompt; the default is the raw
    question plus the GAIA answer-format hint. Overriding it drives the Budget-Aware
    Prompt baseline (tell the agent its budget) without duplicating the agent plumbing.
    smolagents is imported lazily, so importing this module never requires it.
    """
    from agentfold.budget.smol_model import make_budgeted_model
    from agentfold.llm.client import BudgetedClient

    def _default_tools() -> list[Any]:
        from smolagents import DuckDuckGoSearchTool  # lazy

        return [DuckDuckGoSearchTool()]

    def _default_prompt(task: GaiaTask, budget_usd: float) -> str:
        return task.question + GAIA_ANSWER_HINT

    build = prompt_fn or _default_prompt

    def solve(task: GaiaTask, budget_usd: float) -> AnswerResult:
        from smolagents import CodeAgent  # lazy

        client = BudgetedClient(provider_factory(), max_usd=budget_usd)
        model = make_budgeted_model(client, model_id, label=label)
        tools = (tools_factory or _default_tools)()
        agent = CodeAgent(tools=tools, model=model, verbosity_level=0, max_steps=max_steps)
        try:
            result = agent.run(build(task, budget_usd))
            return AnswerResult(answer=str(result).strip(), cost_usd=client.spent_usd)
        except BudgetExceeded:
            return AnswerResult(answer="", cost_usd=client.spent_usd, error="budget_exceeded")

    return solve
