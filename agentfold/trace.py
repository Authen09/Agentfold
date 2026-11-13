"""Runtime tracing of real LangGraph runs.

Some conditional edges cannot be resolved by static inspection — the router was
registered without a path map, so the graph itself does not record which nodes
it can reach. For those, the only honest way to learn the possible targets is to
*run the graph* and observe which node actually executes after the router.

This module runs a compiled LangGraph app on caller-supplied inputs using
``stream_mode="updates"`` (which yields one ``{node_name: update}`` chunk per
executed node) and reconstructs the path of node names. Observed targets are
exactly that — observed, possibly incomplete — and are reported as such so the
importer can flag them ``"traced"`` rather than ``"static"``.

No LLMs are called here beyond whatever the user's own graph calls; tracing a
pure-Python graph is free. We never fabricate inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# LangGraph sentinel node names that are not real nodes.
_START = "__start__"
_END = "__end__"


@dataclass
class TraceResult:
    """What a batch of traced runs observed.

    - ``paths``: one list of executed node names per input, in order.
    - ``observed_targets``: for each source node, the set of node names seen
      executing immediately after it across all runs (its observed successors).
    - ``target_counts``: the same observations with *counts* — ``{src: {dst:
      n}}`` — so a consumer can judge coverage (was a target hit once, or is it
      the only target ever seen?) rather than trusting a bare set.
    - ``n_inputs``: how many inputs were submitted (``n_ok`` is how many ran
      without error) — together they say how thoroughly the graph was exercised.
    - ``errors``: inputs that raised, as ``(index, repr(exc))`` — tracing never
      crashes the whole batch on one bad input.
    """

    paths: list[list[str]] = field(default_factory=list)
    observed_targets: dict[str, set[str]] = field(default_factory=dict)
    target_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    n_inputs: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)

    @property
    def n_ok(self) -> int:
        """Number of inputs that ran without error."""
        return len(self.paths)

    def successors(self, src: str) -> list[str]:
        """Sorted observed successors of ``src`` (empty if never seen)."""
        return sorted(self.observed_targets.get(src, set()))

    def coverage(self, src: str) -> dict[str, int]:
        """Observed ``{target: times_seen}`` for ``src`` (empty if never seen)."""
        return dict(self.target_counts.get(src, {}))


def _stream_path(app: Any, payload: Any, config: dict | None) -> list[str]:
    """Run one input and return the ordered list of executed node names."""
    seq: list[str] = []
    kwargs: dict[str, Any] = {"stream_mode": "updates"}
    if config is not None:
        kwargs["config"] = config
    for chunk in app.stream(payload, **kwargs):
        if not isinstance(chunk, dict):
            continue
        for node_name in chunk:
            if node_name in (_START, _END):
                continue
            seq.append(node_name)
    return seq


def trace_runs(
    app: Any,
    inputs: list[Any],
    *,
    config: dict | None = None,
) -> TraceResult:
    """Run ``app`` on each input and record the node paths and successors.

    ``app`` is a compiled LangGraph app (anything with ``.stream``). ``inputs``
    is the caller's own data — we do not invent inputs. An input that raises is
    recorded in ``errors`` and skipped; the rest still run.
    """
    if not hasattr(app, "stream"):
        raise TypeError(
            "trace_runs needs a compiled LangGraph app (with .stream); "
            f"got {type(app).__name__}"
        )

    result = TraceResult(n_inputs=len(inputs))
    for i, payload in enumerate(inputs):
        try:
            seq = _stream_path(app, payload, config)
        except Exception as exc:  # noqa: BLE001 - tracing must not crash the batch
            result.errors.append((i, repr(exc)))
            continue
        result.paths.append(seq)
        for a, b in zip(seq, seq[1:], strict=False):
            result.observed_targets.setdefault(a, set()).add(b)
            counts = result.target_counts.setdefault(a, {})
            counts[b] = counts.get(b, 0) + 1
    return result
