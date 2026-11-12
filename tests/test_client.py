"""BudgetedClient: logging and the hard spend cap."""

from __future__ import annotations

import json

import pytest

from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM
from agentfold.llm.types import BudgetExceeded


def _msgs(*c: str) -> list[dict]:
    return [{"role": "user", "content": x} for x in c]


def test_logs_one_jsonl_line_per_call(tmp_path) -> None:
    log = tmp_path / "run.jsonl"
    client = BudgetedClient(FakeLLM(), max_usd=100.0, log_path=log)
    client.call(model="claude-haiku-5-5", messages=_msgs("a"), label="step1")
    client.call(model="claude-haiku-5-5", messages=_msgs("b"), label="step2")

    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["label"] == "step1"
    assert rec["model"] == "claude-haiku-5-5"
    assert "cost_usd" in rec and "cumulative_usd" in rec and "output_tokens" in rec


def test_log_never_contains_prompt_content(tmp_path) -> None:
    log = tmp_path / "run.jsonl"
    client = BudgetedClient(FakeLLM(), max_usd=100.0, log_path=log)
    secret = "TOP-SECRET-PROMPT-STRING"
    client.call(model="claude-haiku-5-5", messages=_msgs(secret), system=secret)
    assert secret not in log.read_text()


def test_spend_accumulates(tmp_path) -> None:
    client = BudgetedClient(
        FakeLLM(output_tokens=1000), max_usd=100.0, log_path=tmp_path / "r.jsonl"
    )
    client.call(model="claude-haiku-5-5", messages=_msgs("x" * 4000))
    after_one = client.spent_usd
    assert after_one > 0
    client.call(model="claude-haiku-5-5", messages=_msgs("y" * 4000))
    assert client.spent_usd > after_one
    assert client.n_calls == 2


def test_budget_exceeded_halts_run(tmp_path) -> None:
    # Tiny cap + large calls: the run must stop with BudgetExceeded.
    client = BudgetedClient(
        FakeLLM(output_tokens=100_000),
        max_usd=0.02,
        log_path=tmp_path / "r.jsonl",
    )
    with pytest.raises(BudgetExceeded) as ei:
        for _ in range(1000):
            client.call(model="claude-haiku-5-5", messages=_msgs("z" * 40_000))
    assert ei.value.spent_usd > 0
    assert ei.value.max_usd == 0.02


def test_pre_call_gate_blocks_before_provider_runs(tmp_path) -> None:
    fake = FakeLLM(output_tokens=100_000)
    client = BudgetedClient(fake, max_usd=0.02, log_path=tmp_path / "r.jsonl")
    # Drive spend over the cap.
    with pytest.raises(BudgetExceeded):
        for _ in range(1000):
            client.call(model="claude-haiku-5-5", messages=_msgs("z" * 40_000))
    calls_so_far = fake.calls
    # A further call must raise WITHOUT invoking the provider again.
    with pytest.raises(BudgetExceeded):
        client.call(model="claude-haiku-5-5", messages=_msgs("more"))
    assert fake.calls == calls_so_far


def test_max_usd_from_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTFOLD_MAX_USD", "3.50")
    client = BudgetedClient(FakeLLM(), log_path=tmp_path / "r.jsonl")
    assert client.max_usd == 3.50
