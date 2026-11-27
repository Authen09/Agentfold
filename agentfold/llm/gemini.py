"""Gemini provider — Google models via their OpenAI-compatible endpoint.

Gemini exposes an OpenAI-compatible API, so this reuses ``OpenAIProvider`` (same
message/tool/usage shapes) pointed at Google's compat base URL. No google-genai
dependency and no separate translation path — a Gemini model routes exactly like
an OpenAI one. Needs only the ``openai`` SDK (the ``openai`` extra).

Key: read from ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``). Get a free-tier key at
Google AI Studio; its free quota makes Gemini a cheap tier at ~$0.

Caveat: this goes through Google's OpenAI-compat layer, which covers chat + tool
calls + usage; a few bleeding-edge fields may differ from the native Gemini API.
"""

from __future__ import annotations

import os

from .openai import OpenAIProvider

# Google's OpenAI-compatible base URL for the Gemini models.
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _resolve_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


class GeminiProvider(OpenAIProvider):
    def __init__(
        self,
        *,
        max_tokens: int = 512,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: object = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            base_url=None if client is not None else GEMINI_OPENAI_BASE,
            api_key=api_key or (None if client is not None else _resolve_key()),
        )
