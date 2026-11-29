"""BudgetedClient — the single choke point for every LLM call (PROJECT.md #3).

Responsibilities:
  1. Enforce a hard USD spend cap (``AGENTFOLD_MAX_USD``, default 5.00). It
     refuses to start a call once spend has reached the cap, and raises
     ``BudgetExceeded`` the moment a completed call pushes spend over it. No LLM
     call anywhere in agentfold may bypass this client.
  2. Log every call's token usage, cost, cumulative spend, and latency to
     ``runs/*.jsonl`` (gitignored). Prompt *content* is never logged — only
     counts and an optional caller-supplied label — so logs can't leak secrets.

The client wraps any ``Provider`` (FakeLLM in tests, the Anthropic adapter
live), so the budget/logging logic is tested entirely offline.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .pricing import ModelPrice, cost_usd
from .types import BudgetExceeded, LLMResponse, Message, Provider, Usage

DEFAULT_MAX_USD = 5.00


def _default_log_path() -> Path:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / f"{ts}.jsonl"


class BudgetedClient:
    def __init__(
        self,
        provider: Provider,
        *,
        max_usd: float | None = None,
        log_path: str | Path | None = None,
        prices: dict[str, ModelPrice] | None = None,
    ) -> None:
        if max_usd is None:
            env = os.environ.get("AGENTFOLD_MAX_USD")
            max_usd = float(env) if env else DEFAULT_MAX_USD
        if max_usd <= 0:
            raise ValueError("max_usd must be positive")
        self.provider = provider
        self.max_usd = max_usd
        self.prices = prices
        self.spent_usd: float = 0.0
        self.n_calls: int = 0
        self.usage_total: Usage = Usage()  # token totals across all calls
        self._log_path = Path(log_path) if log_path is not None else _default_log_path()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_usd - self.spent_usd)

    @property
    def log_path(self) -> Path:
        return self._log_path

    def call(
        self,
        *,
        model: str,
        messages: list[Message],
        system: str | None = None,
        cache: bool = False,
        label: str = "",
        stop_sequences: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        # Pre-call gate: never START a call once we've hit the cap.
        if self.spent_usd >= self.max_usd:
            raise BudgetExceeded(self.spent_usd, self.max_usd, "cap reached before call")

        t0 = time.monotonic()
        # Forward optional params only when set, so providers that predate a
        # parameter (e.g. minimal test fakes) keep working on the default path.
        extra: dict[str, Any] = {}
        if stop_sequences is not None:
            extra["stop_sequences"] = stop_sequences
        if tools is not None:
            extra["tools"] = tools
        if tool_choice is not None:
            extra["tool_choice"] = tool_choice
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        if temperature is not None:
            extra["temperature"] = temperature
        if response_format is not None:
            extra["response_format"] = response_format
        resp = self.provider.complete(
            model=model, system=system, messages=messages, cache=cache, **extra
        )
        latency = time.monotonic() - t0
        if not resp.latency_s:
            resp.latency_s = latency

        call_cost = cost_usd(model, resp.usage, self.prices)
        self.spent_usd += call_cost
        self.n_calls += 1
        self.usage_total = self.usage_total + resp.usage
        self._log(model=model, label=label, resp=resp, call_cost=call_cost)

        # Post-call trip: a completed call that pushed us over the cap halts the run.
        if self.spent_usd > self.max_usd:
            raise BudgetExceeded(self.spent_usd, self.max_usd, "cap exceeded by last call")
        return resp

    def _log(self, *, model: str, label: str, resp: LLMResponse, call_cost: float) -> None:
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "model": model,
            "label": label,
            **resp.usage.as_dict(),
            "cost_usd": round(call_cost, 8),
            "cumulative_usd": round(self.spent_usd, 8),
            "latency_s": round(resp.latency_s, 4),
        }
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
