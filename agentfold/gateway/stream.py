"""Server-Sent Events rendering for streamed chat completions.

Routing needs the whole cheap answer before it can decide (design §6), so the
gateway cannot token-stream from the provider while still routing. Instead it
runs the cascade, buffers the chosen answer, then re-emits it as a valid OpenAI
``chat.completion.chunk`` SSE stream. First-token latency therefore equals the
cascade latency — documented, and the tradeoff a ``stream_passthrough`` key can
opt out of. These functions are pure (text already in hand), so no I/O blocks the
event loop.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Iterator
from typing import Any


def _event(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def _content_pieces(text: str, max_len: int = 48) -> list[str]:
    """Split text into a few delta pieces so the response is a real chunk stream.

    Breaks after whitespace into chunks of about ``max_len`` characters. Every
    character is kept, so joining the pieces yields the original text exactly.
    """
    pieces: list[str] = []
    buf = ""
    for token in re.findall(r"\s*\S+\s*|\s+", text):
        if buf and len(buf) + len(token) > max_len:
            pieces.append(buf)
            buf = token
        else:
            buf += token
    if buf:
        pieces.append(buf)
    return pieces


def sse_stream(
    text: str,
    *,
    model: str,
    request_id: str | None = None,
    created: int | None = None,
    finish_reason: str = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
) -> Iterator[str]:
    """Yield OpenAI ``chat.completion.chunk`` SSE events for a buffered answer.

    Emits a role delta, then either tool-call deltas or content deltas, then a
    terminal delta carrying ``finish_reason``; if ``usage`` is given (the client
    asked via ``stream_options.include_usage``) a final usage-only chunk follows,
    then ``[DONE]``.
    """
    rid = request_id or f"chatcmpl-{uuid.uuid4().hex}"
    ts = created if created is not None else int(time.time())
    base = {"id": rid, "object": "chat.completion.chunk", "created": ts, "model": model}

    def delta(d: dict[str, Any], finish: str | None = None) -> str:
        return _event({**base, "choices": [{"index": 0, "delta": d, "finish_reason": finish}]})

    # 1. role delta
    yield delta({"role": "assistant"})

    # 2a. tool calls (single delta carrying the full call) ...
    if tool_calls:
        deltas = [
            {
                "index": i,
                "id": tc.get("id", ""),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {}),
            }
            for i, tc in enumerate(tool_calls)
        ]
        yield delta({"tool_calls": deltas})
    else:
        # 2b. ... or content pieces
        for piece in _content_pieces(text):
            yield delta({"content": piece})

    # 3. terminal delta
    yield delta({}, finish_reason)

    # 4. optional usage-only chunk (OpenAI stream_options.include_usage)
    if usage is not None:
        yield _event({**base, "choices": [], "usage": usage})

    # 5. DONE sentinel
    yield "data: [DONE]\n\n"
