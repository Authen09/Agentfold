"""MultiProvider — dispatch each call to the provider that owns its model.

Implements the ``Provider`` protocol, so ``BudgetedClient(MultiProvider(...))``
keeps metering + logging + the budget backstop central while a route's cheap and
full tiers live on different providers (cross-provider routing, gateway G2). The
model id passed to ``complete`` is looked up in a ``{model: provider_name}`` map
built from the gateway config; the chosen sub-provider gets the bare model id.
"""

from __future__ import annotations

from typing import Any

from .types import LLMResponse, Message, Provider


class MultiProvider:
    def __init__(
        self,
        providers: dict[str, Provider],
        model_provider: dict[str, str],
        *,
        default: str | None = None,
    ) -> None:
        if not providers:
            raise ValueError("MultiProvider needs at least one provider")
        self._providers = providers
        self._map = model_provider
        self._default = default

    def _provider_for(self, model: str) -> Provider:
        name = self._map.get(model, self._default)
        if name is None:
            raise KeyError(
                f"no provider mapped for model {model!r} and no default provider set"
            )
        if name not in self._providers:
            raise KeyError(f"model {model!r} maps to unknown provider {name!r}")
        return self._providers[name]

    def complete(
        self,
        *,
        model: str,
        system: str | None,
        messages: list[Message],
        cache: bool = False,
        stop_sequences: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        optional: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": response_format,
        }
        return self._provider_for(model).complete(
            model=model, system=system, messages=messages, cache=cache,
            stop_sequences=stop_sequences, tools=tools, tool_choice=tool_choice,
            **{k: v for k, v in optional.items() if v is not None},
        )
