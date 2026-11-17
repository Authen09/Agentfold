"""Phase 1 baselines — the bar the dual-level planner must beat (BUDGET_PROJECT.md §B3).

Each baseline is a ``Solver`` (GaiaTask, budget_usd) -> AnswerResult that spends within B
(per-query ``BudgetedClient(max_usd=...)`` backstop) and is graded by the official GAIA
scorer, so every result is Acc@B. The strategies:

  * fixed-workflow      — one web search, then one answer call (non-adaptive pipeline)
  * ReAct               — adaptive tool loop (``budget_bench.make_react_solver``)
  * ReAct + Best-of-N   — N independent ReAct samples at B/N each, majority vote
  * ReAct + Verify      — ReAct, then a verifier call that may revise the answer
  * Budget-Aware Prompt — ReAct told its budget B in the prompt (the key cheap baseline)

The pure parts (vote, prompt, workflow wiring) are offline-tested with injected search /
providers / sub-solvers; the smolagents internals are reused from make_react_solver.
"""
from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from typing import Any

from agentfold.bench.budget_bench import GAIA_ANSWER_HINT, AnswerResult, Solver
from agentfold.budget.gaia import GaiaTask, normalize_str
from agentfold.llm.types import BudgetExceeded


def extract_final_answer(text: str) -> str:
    """Last non-empty line of a chatty completion.

    A plain (non-agent) LLM call often reasons in prose and puts the answer on the
    final line, even with the GAIA answer-format hint. The ReAct solver avoids this
    because it returns ``final_answer(...)``, but the fixed-workflow and verifier calls
    are direct completions, so we take the last line to match the quasi-exact scorer.
    """
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def majority_vote(answers: list[str]) -> str:
    """Most common answer by GAIA normalization; ties keep the first-seen spelling."""
    answers = [a for a in answers if a and a.strip()]
    if not answers:
        return ""
    counts: Counter[str] = Counter(normalize_str(a) for a in answers)
    winner, _ = max(counts.items(), key=lambda kv: kv[1])
    for a in answers:  # return the first original spelling in the winning group
        if normalize_str(a) == winner:
            return a
    return answers[0]


def budget_aware_prompt(task: GaiaTask, budget_usd: float) -> str:
    """Prompt that tells the agent its budget — the Budget-Aware Prompt baseline."""
    return (
        f"You have a total budget of ${budget_usd:.2f} to answer this question. Spend it "
        "wisely: use web search and extra reasoning for hard questions, but answer directly "
        f"when you are already confident.\n\n{task.question}{GAIA_ANSWER_HINT}"
    )


def make_budget_aware_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    tools_factory: Callable[[], list[Any]] | None = None,
    max_steps: int = 8,
) -> Solver:
    """ReAct whose prompt states the remaining budget (the one-line baseline to beat)."""
    from agentfold.bench.budget_bench import make_react_solver

    return make_react_solver(
        provider_factory, model_id, tools_factory=tools_factory, max_steps=max_steps,
        prompt_fn=budget_aware_prompt, label="budget:aware",
    )


def make_fixed_workflow_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    search: Callable[[str], list[dict[str, str]]] | None = None,
    max_results: int = 5,
    system: str = "You are a careful assistant.",
) -> Solver:
    """Non-adaptive: one web search on the question, then one answer call with the results."""
    from agentfold.budget.search import format_results, tavily_search
    from agentfold.llm.client import BudgetedClient

    def _default_search(q: str) -> list[dict[str, str]]:
        return tavily_search(q, api_key=os.environ["TAVILY_API_KEY"], max_results=max_results)

    do_search = search or _default_search

    def solve(task: GaiaTask, budget_usd: float) -> AnswerResult:
        client = BudgetedClient(provider_factory(), max_usd=budget_usd)
        try:
            ctx = format_results(do_search(task.question))
            resp = client.call(
                model=model_id, system=system,
                messages=[{"role": "user", "content":
                           f"Question: {task.question}\n\nSearch results:\n{ctx}"
                           + GAIA_ANSWER_HINT}],
                label="budget:fixed",
            )
            return AnswerResult(extract_final_answer(resp.text), client.spent_usd)
        except BudgetExceeded:
            return AnswerResult("", client.spent_usd, error="budget_exceeded")

    return solve


def make_best_of_n_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    n: int = 3,
    tools_factory: Callable[[], list[Any]] | None = None,
    max_steps: int = 8,
    _react: Solver | None = None,
) -> Solver:
    """Run N independent ReAct samples at B/N each and majority-vote the answers."""
    from agentfold.bench.budget_bench import make_react_solver

    react = _react or make_react_solver(
        provider_factory, model_id, tools_factory=tools_factory, max_steps=max_steps,
        label="budget:bon",
    )

    def solve(task: GaiaTask, budget_usd: float) -> AnswerResult:
        per = budget_usd / n
        answers: list[str] = []
        cost = 0.0
        for _ in range(n):
            r = react(task, per)
            cost += r.cost_usd
            if r.answer:
                answers.append(r.answer)
        if not answers:
            return AnswerResult("", cost, error="budget_exceeded")
        return AnswerResult(majority_vote(answers), cost)

    return solve


def make_verification_solver(
    provider_factory: Callable[[], Any],
    model_id: str,
    *,
    tools_factory: Callable[[], list[Any]] | None = None,
    max_steps: int = 8,
    react_frac: float = 0.6,
    _react: Solver | None = None,
    _verify: Callable[[GaiaTask, str, float], AnswerResult] | None = None,
) -> Solver:
    """ReAct for a first answer, then a verifier call that may revise it.

    Budget is split: ``react_frac`` of B for the initial ReAct, the rest for the verifier.
    The verifier sees the question and the candidate and returns a confirmed-or-revised
    final answer. Both calls are charged; total stays within B.
    """
    from agentfold.bench.budget_bench import make_react_solver
    from agentfold.llm.client import BudgetedClient

    react = _react or make_react_solver(
        provider_factory, model_id, tools_factory=tools_factory, max_steps=max_steps,
        label="budget:verify.react",
    )

    def _default_verify(task: GaiaTask, candidate: str, budget_usd: float) -> AnswerResult:
        client = BudgetedClient(provider_factory(), max_usd=budget_usd)
        try:
            resp = client.call(
                model=model_id,
                system="You verify answers. If the candidate is correct, repeat it exactly; "
                       "otherwise give the corrected answer.",
                messages=[{"role": "user", "content":
                           f"Question: {task.question}\nCandidate answer: {candidate}\n"
                           "Reply with the single best final answer only." + GAIA_ANSWER_HINT}],
                label="budget:verify.check",
            )
            return AnswerResult(extract_final_answer(resp.text), client.spent_usd)
        except BudgetExceeded:
            return AnswerResult(candidate, client.spent_usd, error="budget_exceeded")

    verify = _verify or _default_verify

    def solve(task: GaiaTask, budget_usd: float) -> AnswerResult:
        first = react(task, budget_usd * react_frac)
        if not first.answer:
            return AnswerResult("", first.cost_usd, error=first.error or "budget_exceeded")
        checked = verify(task, first.answer, budget_usd * (1.0 - react_frac))
        final = checked.answer or first.answer
        return AnswerResult(final, first.cost_usd + checked.cost_usd)

    return solve
