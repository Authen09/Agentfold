"""Phase 1 baselines: pure voting/prompt logic + solver orchestration (offline).

The agent-driven internals (smolagents) are injected so these run without smolagents
or network; the live behaviour is exercised by the Phase 1 survey, not here.
"""
from __future__ import annotations

from agentfold.bench.budget_bench import AnswerResult
from agentfold.budget import baselines as bl
from agentfold.budget.gaia import GaiaTask
from agentfold.llm.types import LLMResponse, Usage


def _task() -> GaiaTask:
    return GaiaTask("t", "2+2?", "4", 1)


# --- pure helpers -------------------------------------------------------------


def test_majority_vote_normalizes_and_picks_mode() -> None:
    assert bl.majority_vote(["Paris", "paris", "London"]) == "Paris"  # paris x2 wins
    assert bl.majority_vote(["4", "4.0", "4"]) == "4"
    assert bl.majority_vote([]) == ""


def test_majority_vote_tie_keeps_first_seen() -> None:
    assert bl.majority_vote(["a", "b"]) == "a"


def test_extract_final_answer_takes_last_line() -> None:
    assert bl.extract_final_answer("lots of reasoning...\nand then\n3") == "3"
    assert bl.extract_final_answer("  4  ") == "4"
    assert bl.extract_final_answer("") == ""
    assert bl.extract_final_answer("\n\n") == ""


def test_budget_aware_prompt_states_budget_and_question() -> None:
    p = bl.budget_aware_prompt(_task(), 0.25)
    assert "$0.25" in p
    assert "2+2?" in p
    assert "final answer" in p.lower()  # keeps the GAIA answer-format hint


# --- fixed workflow (search -> answer), injected search + scripted provider ----


class _Script:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, *, model: str, system: str | None, messages: object,
                 cache: bool = False, stop_sequences: object = None) -> LLMResponse:
        return LLMResponse(text=self.text, model=model,
                           usage=Usage(input_tokens=50, output_tokens=2))


def test_fixed_workflow_searches_then_answers() -> None:
    seen = {}

    def fake_search(q: str) -> list[dict[str, str]]:
        seen["q"] = q
        return [{"title": "T", "url": "U", "content": "2 plus 2 is 4"}]

    solver = bl.make_fixed_workflow_solver(lambda: _Script("4"), "claude-haiku-5-5",
                                           search=fake_search)
    res = solver(_task(), 1.0)
    assert res.answer == "4" and res.error == "" and res.cost_usd > 0
    assert seen["q"] == "2+2?"  # it searched the raw question


# --- best-of-N (inject the per-sample react solver) ---------------------------


def test_best_of_n_votes_and_splits_budget() -> None:
    answers = iter(["4", "5", "4"])
    seen_budgets: list[float] = []

    def fake_react(task: GaiaTask, budget: float) -> AnswerResult:
        seen_budgets.append(budget)
        return AnswerResult(next(answers), 0.01)

    solver = bl.make_best_of_n_solver(lambda: None, "m", n=3, _react=fake_react)
    res = solver(_task(), 0.30)
    assert res.answer == "4"  # 4 appears twice
    assert len(seen_budgets) == 3
    assert all(abs(b - 0.10) < 1e-9 for b in seen_budgets)  # B/n each
    assert abs(res.cost_usd - 0.03) < 1e-9


def test_best_of_n_all_empty_is_budget_exceeded() -> None:
    def empty(task: GaiaTask, budget: float) -> AnswerResult:
        return AnswerResult("", 0.0, error="budget_exceeded")

    solver = bl.make_best_of_n_solver(lambda: None, "m", n=2, _react=empty)
    res = solver(_task(), 0.20)
    assert res.answer == "" and res.error == "budget_exceeded"


# --- iterative verification (inject react + verify) ---------------------------


def test_verification_uses_revision_when_offered() -> None:
    def react(task: GaiaTask, budget: float) -> AnswerResult:
        return AnswerResult("4", 0.02)

    def verify(task: GaiaTask, candidate: str, budget: float) -> AnswerResult:
        return AnswerResult("5", 0.01)  # verifier overrides

    solver = bl.make_verification_solver(lambda: None, "m", _react=react, _verify=verify)
    res = solver(_task(), 0.20)
    assert res.answer == "5"
    assert abs(res.cost_usd - 0.03) < 1e-9  # both calls charged


def test_verification_keeps_candidate_when_confirmed() -> None:
    def react(task: GaiaTask, budget: float) -> AnswerResult:
        return AnswerResult("4", 0.02)

    def verify(task: GaiaTask, candidate: str, budget: float) -> AnswerResult:
        return AnswerResult(candidate, 0.01)  # confirms

    solver = bl.make_verification_solver(lambda: None, "m", _react=react, _verify=verify)
    res = solver(_task(), 0.20)
    assert res.answer == "4"
