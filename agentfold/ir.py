"""agentfold intermediate representation (IR).

This is the contract described in PROJECT.md section 5. The dataclass *fields*
are frozen by that contract and must not change without asking — importers,
analyzer, and compiler all read these exact shapes.

Anything an importer needs to carry that is not part of the contract (the live
LangGraph runnables, where a router's targets came from, the original source
kind) lives in ``Workflow.meta`` rather than as new dataclass fields, so the IR
stays stable.

Conventions for conditional edges (``Edge`` with ``router`` set):
  - ``dst is None`` always (the destination is chosen at runtime).
  - ``targets`` lists the *possible* destinations. It is only ever filled from
    evidence: static inspection of the graph, or observed runs. It is **never
    guessed**. When the possible targets cannot be established, ``targets`` is
    left empty and the edge is flagged in ``Workflow.meta["router_provenance"]``
    as ``"unknown"`` so downstream code refuses rather than assumes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class UnsupportedGraph(Exception):
    """Raised when a source graph uses a construct the IR cannot represent.

    v0.1 non-goals (PROJECT.md section 2) surface here: parallel fan-out,
    multi-source fan-in, nested subgraph nodes, a missing or ambiguous entry.
    The message must name the offending construct and node(s) — we refuse
    loudly and never silently drop structure.
    """


# --- The contract (PROJECT.md section 5) ------------------------------------
# Do not change these fields without asking.


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    deterministic: bool | None = None  # None = unknown


@dataclass
class AgentNode:
    id: str
    model: str  # base LLM id
    system_prompt: str
    tools: list[ToolSpec] = field(default_factory=list)
    temperature: float | None = None


@dataclass
class Edge:
    src: str
    dst: str | None  # None when routing is dynamic
    router: Callable[[Any], str] | None = None  # conditional edge
    targets: list[str] = field(default_factory=list)  # possible dst of router


@dataclass
class Workflow:
    nodes: dict[str, AgentNode]
    edges: list[Edge]
    entry: str
    finish: list[str]
    meta: dict = field(default_factory=dict)

    # --- read-only convenience helpers (no new contract fields) -------------

    def edges_from(self, src: str) -> list[Edge]:
        """All edges whose source is ``src`` (static and conditional)."""
        return [e for e in self.edges if e.src == src]

    @property
    def conditional_edges(self) -> list[Edge]:
        """Edges whose destination is chosen by a router at runtime."""
        return [e for e in self.edges if e.router is not None]

    @property
    def static_edges(self) -> list[Edge]:
        """Edges with a single, statically known destination."""
        return [e for e in self.edges if e.router is None and e.dst is not None]

    def router_provenance(self, src: str) -> str:
        """How this conditional edge's ``targets`` were established.

        One of ``"static"`` (read off the graph), ``"traced"`` (observed from
        real runs; possibly incomplete), or ``"unknown"`` (could not be
        established — targets left empty, not guessed).
        """
        prov = self.meta.get("router_provenance", {})
        return prov.get(src, "unknown")

    def validate(self) -> None:
        """Cheap structural checks. Raises ``UnsupportedGraph`` on violation."""
        if self.entry not in self.nodes:
            raise UnsupportedGraph(f"entry node {self.entry!r} is not a defined node")
        for f in self.finish:
            if f not in self.nodes:
                raise UnsupportedGraph(f"finish node {f!r} is not a defined node")
        for e in self.edges:
            if e.src not in self.nodes:
                raise UnsupportedGraph(f"edge source {e.src!r} is not a defined node")
            if e.dst is not None and e.dst not in self.nodes:
                raise UnsupportedGraph(
                    f"edge {e.src!r}->{e.dst!r} points at an undefined node"
                )
            for t in e.targets:
                if t not in self.nodes:
                    raise UnsupportedGraph(
                        f"router at {e.src!r} lists target {t!r} which is not a defined node"
                    )
