"""agentfold as an MCP server: thin tool wrappers over the existing library.

Run it inside the project whose graphs you want to analyse, so your code and
LangGraph are importable::

    agentfold-mcp --project-root .        # stdio (what MCP clients launch)

Tools (JSON results, same labels and wording as the CLI):

* ``analyze_workflow``  verdict + Proposition-1 findings + fallback nodes
* ``bench_workflow``    separate vs compiled, quality next to cost
* ``route_report``      compile-saving and route-saving on one QA set
* ``gateway_savings``   read-only summary of a gateway event log
* ``list_examples``     the bundled example graphs and their expected verdicts

and one resource, ``agentfold://results/phase1``: the measured Phase 1 table.

Safety. Tool arguments can come from a prompt-injected model, so they are
untrusted:

* A ``module:attr`` spec is only loaded when its file lives under the project root
  (optionally narrowed with ``--allow``) or is one of the bundled examples. The
  named attribute is never *called*; it has to already be a graph object.
* Your own graphs are loaded in a short-lived worker subprocess with a timeout, so
  a module that crashes, calls ``sys.exit`` or hangs costs one call, not the
  server, and every call sees your latest code.
* ``trace_inputs`` runs your graph's own node functions, so it is refused unless
  the server was started with ``--allow-trace``.
* File arguments must sit under the project root.
* The default provider is the offline ``fake``. A paid provider needs an explicit
  ``max_usd``: one spend pool shared by every client in the run, further capped
  by ``AGENTFOLD_MAX_USD``. API keys come from the environment only.

This module imports without the ``mcp`` extra; ``build_server`` raises a clear
install hint when the SDK is missing.
"""

# No `from __future__ import annotations`: the tool signatures use Annotated aliases
# local to build_server(), which the SDK must evaluate at definition time.
import argparse
import importlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from typing import Annotated, Any

import agentfold
from agentfold._report import (
    _PROP_LABEL,
    _VERDICT_LABEL,
    _render_bench,
    _render_route,
    _render_text,
    _report_to_dict,
    _resolve_model,
    _usage_from,
)
from agentfold.llm.client import BudgetedClient
from agentfold.llm.pricing import PRICES
from agentfold.llm.types import BudgetExceeded

PHASE1_URI = "agentfold://results/phase1"
INSTALL_HINT = 'agentfold-mcp needs the MCP SDK: pip install "agentfold[mcp]"'
PROVIDERS = ("fake", "anthropic")
METRICS = ("exact", "contains", "none")
# FakeLLM spend is synthetic (no money moves), so it gets a roomy default cap.
FAKE_DEFAULT_USD = 1000.0

# (name, expected verdict, a finding code that explains it, why) — mirrors
# examples/README.md and tests/test_examples.py.
EXAMPLES: tuple[tuple[str, str, str | None, str], ...] = (
    ("linear", "compilable", None, "outline -> draft -> review; one model, linear"),
    ("rag_answer", "compilable", None, "retrieve -> answer; one model, linear"),
    ("plan_execute", "compilable", None,
     "plan -> step -> step -> synthesize; longest chain, biggest cache win"),
    ("branching", "partial", "model_unknown",
     "static path-map router, but node models are unknown"),
    ("dynamic_router", "partial", "router_targets_unknown",
     "router has no static path map (targets found by tracing)"),
    ("reflection_loop", "partial", "model_unknown",
     "a real cycle (draft -> critique -> revise); partial because node models are unknown"),
    ("multi_model", "not_compilable", "multi_model",
     "drafter on Haiku, critic on Sonnet (Prop 1: one model)"),
    ("tool_search", "not_compilable", "nondeterministic_tool",
     "a non-deterministic tool (Prop 1(i))"),
    ("fan_out", "not_compilable", "fan_out", "parallel fan-out (a v0.1 non-goal)"),
    ("human_review", "not_compilable", "human_in_loop", "a human-in-the-loop interrupt"),
)
_EXAMPLE_NAMES = {e[0] for e in EXAMPLES}
_BUNDLED_PREFIXES = ("examples.graphs.", "agentfold._examples.")

PHASE1_RESULTS_MD = """\
# agentfold — measured compile results (Phase 1)

Ten workflow patterns, run **separate** vs **compiled** on Haiku 5.5, quality
judged on identical captured outputs by an independent Sonnet 5.5 judge over 30
examples each. These are benchmark measurements, not a promise on your traffic.
Quote them as measured, losses included; do not extrapolate.

| Workflow | Input-cost saved | Compiled no-loss (judge) | Verdict |
|---|---|---|---|
| research_report | **+45%** | 83% | ✅ compile helps |
| self_correct_extraction | +15% | 70% | ✅ compile helps |
| reflection | +42% | 60% | ✅ compile helps |
| debate_resolve | +30% | 33% | ➖ mixed |
| rag_answer | +39% | 27% | ➖ leans worse |
| map_reduce_summarize | +21% | 27% | ➖ leans worse |
| code_review_fix | +34% | 13% | ❌ compile hurts |
| plan_execute | +47% | 7% | ❌ compile hurts |
| collaboration | +35% | 7% | ❌ compile hurts |
| router_solver | **−3%** | 0% | ❌ hurts (no cost win) |

These ten are separately measured workflow patterns. Some share a name with a bundled
example graph (e.g. plan_execute, rag_answer), but they are different graphs, and
"compilable" from `analyze` only means folding is allowed, not that quality holds.

Takeaway: compiling cut input-token cost in 9 of 10 workflows (~30% average), but
applying it unconditionally degrades quality on most. Compile selectively: only
where `analyze` expects equivalence to hold, and verify with `bench`.

Full method and caveats: docs/phase1_final_verdict.md
(https://github.com/Authen09/agentfold/blob/main/docs/phase1_final_verdict.md).
"""

_INSTRUCTIONS = (
    "agentfold checks whether a LangGraph multi-agent graph can be folded into one "
    "cached conversation (Proposition 1) and measures cost next to quality. Specs are "
    "'module.path:attr' naming a graph object under the server's project root, or a "
    "bundled example from list_examples. Quote measured numbers from "
    f"{PHASE1_URI}; never invent savings. The default provider is the offline 'fake'; "
    "a paid run needs provider='anthropic' and max_usd. API keys come from the server's "
    "environment only."
)

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


DEFAULT_TIMEOUT_S = 900.0


class SpecRefused(ValueError):
    """A tool argument was refused (outside the allowed roots, malformed, ...)."""


class WorkerFailure(RuntimeError):
    """The subprocess that loads a user's graph failed, crashed or timed out."""


class MissingExtra(ImportError):
    """The ``mcp`` extra is not installed."""


@dataclass
class ServerSettings:
    project_root: Path
    examples_only: bool = False
    # Optional module prefixes a project spec must match (e.g. "mypkg.graphs").
    allow: tuple[str, ...] = field(default_factory=tuple)
    # trace_inputs runs the graph's own node functions; off unless opted in.
    allow_trace: bool = False
    runs_dir: Path | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).expanduser().resolve()
        self.allow = tuple(self.allow)
        if self.runs_dir is not None:
            self.runs_dir = Path(self.runs_dir).expanduser().resolve()
        for prefix in self.allow:
            if not all(_IDENT.match(p) for p in prefix.split(".")):
                raise ValueError(f"--allow expects a dotted module prefix, got {prefix!r}")

    @property
    def log_dir(self) -> Path:
        if self.runs_dir is not None:
            return self.runs_dir
        if self.examples_only:
            return Path(tempfile.gettempdir()) / "agentfold-mcp-runs"
        return self.project_root / "runs"

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root), "examples_only": self.examples_only,
            "allow": list(self.allow), "allow_trace": self.allow_trace,
            "runs_dir": None if self.runs_dir is None else str(self.runs_dir),
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ServerSettings":
        return cls(
            project_root=Path(d["project_root"]), examples_only=bool(d["examples_only"]),
            allow=tuple(d.get("allow") or ()), allow_trace=bool(d.get("allow_trace")),
            runs_dir=None if d.get("runs_dir") is None else Path(d["runs_dir"]),
            timeout_s=float(d.get("timeout_s", DEFAULT_TIMEOUT_S)),
        )


# --- classifying and loading graphs safely --------------------------------------


def _parse_spec(spec: str) -> tuple[str, str]:
    module, sep, attr = spec.partition(":")
    parts = module.split(".")
    if not sep or not all(_IDENT.match(p) for p in parts) or not _IDENT.match(attr):
        raise SpecRefused(
            f"graph spec must be 'module.path:attr' (dotted Python identifiers), got {spec!r}"
        )
    return module, attr


def _bundled_dir() -> tuple[str, Path] | None:
    """Where the bundled example graphs live: in the wheel, or in a checkout."""
    pkg = Path(agentfold.__file__).resolve().parent
    wheel = pkg / "_examples"
    if (wheel / "__init__.py").is_file():
        return "agentfold._examples", wheel
    checkout = pkg.parent / "examples" / "graphs"
    if (checkout / "__init__.py").is_file():
        return "examples.graphs", checkout
    return None


def _bundled_name(module: str) -> str | None:
    for prefix in _BUNDLED_PREFIXES:
        if module.startswith(prefix) and module[len(prefix):] in _EXAMPLE_NAMES:
            return module[len(prefix):]
    return None


def _inside(path: str | os.PathLike[str], root: Path) -> bool:
    return Path(path).resolve().is_relative_to(root)


def _outside(module: str, root: Path) -> SpecRefused:
    return SpecRefused(
        f"module {module!r} is outside the project root {root}; agentfold-mcp only "
        "imports graphs from the project root (--project-root) or the bundled examples"
    )


def classify_spec(spec: str, settings: ServerSettings) -> tuple[str, str, str]:
    """Return ``("bundled" | "project", module, attr)`` WITHOUT importing anything.

    Refuses malformed specs, project modules in examples-only mode, modules outside
    an ``--allow`` list, and top-level modules that are not files under the project
    root. The worker repeats the full check before it imports.
    """
    module, attr = _parse_spec(spec)
    if _bundled_name(module) is not None:
        return "bundled", module, attr
    if settings.examples_only:
        raise SpecRefused(
            f"this server runs in examples-only mode and only loads the bundled examples "
            f"(see list_examples); refused {spec!r}"
        )
    if settings.allow and not any(
        module == p or module.startswith(p + ".") for p in settings.allow
    ):
        raise SpecRefused(
            f"module {module!r} is not in the server's --allow list {list(settings.allow)}"
        )
    root = settings.project_root
    top = module.split(".", 1)[0]
    found = PathFinder.find_spec(top, [str(root)])
    if found is None:
        try:
            elsewhere = importlib.util.find_spec(top)  # top-level: never executes code
        except (ImportError, ValueError):
            elsewhere = None
        if elsewhere is not None:
            raise _outside(module, root)
        raise SpecRefused(f"module {module!r} was not found under the project root {root}")
    if not all(_inside(p, root) for p in _spec_locations(found)):
        raise _outside(module, root)  # e.g. a symlink that points out of the root
    return "project", module, attr


def _load_bundled(name: str) -> Any:
    """Load a bundled example by its file path, under a private module name, so
    nothing on ``sys.path`` (e.g. a user's own ``examples`` package) can stand in."""
    loc = _bundled_dir()
    if loc is None:
        raise SpecRefused("the bundled example graphs are not available in this install")
    path = loc[1] / f"{name}.py"
    modname = f"_agentfold_example_{name}"
    mod = sys.modules.get(modname)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:  # pragma: no cover - file is ours
        raise SpecRefused(f"could not load bundled example {name!r}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(modname, None)
        raise
    return mod


def _spec_locations(spec: ModuleSpec) -> list[str]:
    if spec.has_location and spec.origin:
        return [spec.origin]
    return list(spec.submodule_search_locations or [])


def _module_locations(mod: Any) -> list[str]:
    if getattr(mod, "__file__", None):
        return [mod.__file__]
    return list(getattr(mod, "__path__", []) or [])


def _check_project_module(module: str, root: Path) -> None:
    """Resolve ``module`` WITHOUT importing it, the way the import system would
    with ``root`` first on ``sys.path``; refuse unless every package on the way,
    and the module file itself, lives under ``root``."""
    parts = module.split(".")
    for i in range(1, len(parts) + 1):
        loaded = sys.modules.get(".".join(parts[:i]))
        if loaded is not None:
            locs = _module_locations(loaded)
            if not locs or not all(_inside(p, root) for p in locs):
                raise _outside(module, root)
    # A top-level find_spec never executes module code (only dotted names import parents).
    spec = importlib.util.find_spec(parts[0])
    if spec is None:
        raise SpecRefused(f"module {module!r} was not found under the project root {root}")
    for part in parts[1:]:
        locs = _spec_locations(spec)
        if not locs or not all(_inside(p, root) for p in locs):
            raise _outside(module, root)
        search = spec.submodule_search_locations
        if not search:
            raise SpecRefused(f"{spec.name!r} is not a package, so {module!r} cannot exist")
        found = PathFinder.find_spec(part, list(search))
        if found is None:
            raise SpecRefused(f"module {module!r} was not found under the project root {root}")
        spec = found
    locs = _spec_locations(spec)
    if not locs or not all(_inside(p, root) for p in locs):
        raise _outside(module, root)
    if not (spec.origin or "").endswith(".py"):
        raise SpecRefused(f"module {module!r} must be a .py file under the project root")


def _is_graph(obj: Any) -> bool:
    return hasattr(obj, "builder") or all(
        hasattr(obj, a) for a in ("nodes", "branches", "edges")
    )


def resolve_graph(spec: str, settings: ServerSettings) -> Any:
    """Return the graph object ``spec`` names, or raise :class:`SpecRefused`.

    Never calls the attribute: unlike the CLI's ``load_graph``, a factory function
    is refused rather than run, because the spec may come from an untrusted model.
    Project modules are imported in-process here, so the server only calls this for
    them inside the worker subprocess.
    """
    kind, module, attr = classify_spec(spec, settings)
    if kind == "bundled":
        mod = _load_bundled(_bundled_name(module) or "")
    else:
        root = settings.project_root
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        _check_project_module(module, root)
        mod = importlib.import_module(module)
        if not all(_inside(p, root) for p in _module_locations(mod)):  # belt and braces
            raise SpecRefused(f"module {module!r} resolved outside the project root {root}")
    if not hasattr(mod, attr):
        raise SpecRefused(f"module {module!r} has no attribute {attr!r}")
    obj = getattr(mod, attr)
    if not _is_graph(obj):
        raise SpecRefused(
            f"{spec!r} is not a LangGraph graph (got {type(obj).__name__}). agentfold-mcp "
            "never calls functions: point the spec at the compiled graph or StateGraph "
            "object, e.g. 'mypkg.graph:graph'"
        )
    return obj


def resolve_path(path: str, settings: ServerSettings) -> Path:
    """Resolve a file argument; refuse anything outside the project root."""
    if settings.examples_only:
        raise SpecRefused(
            "this server runs in examples-only mode: file arguments are disabled"
        )
    root = settings.project_root
    p = Path(path).expanduser()
    resolved = (p if p.is_absolute() else root / p).resolve()
    if not resolved.is_relative_to(root):
        raise SpecRefused(f"{path!r} is outside the project root {root}")
    if not resolved.is_file():
        raise SpecRefused(f"{path!r} is not a file under the project root")
    return resolved


# --- spend: one pool per run -------------------------------------------------------


def run_cap(provider: str, max_usd: float | None) -> float:
    """The TOTAL spend cap for one tool run.

    For a paid provider ``max_usd`` is required and is further capped by
    ``AGENTFOLD_MAX_USD`` when that is set. FakeLLM spend is synthetic, so it gets
    a roomy default.
    """
    if provider not in PROVIDERS:
        raise SpecRefused(f"provider must be one of {list(PROVIDERS)}, got {provider!r}")
    if provider == "fake":
        return max_usd if max_usd is not None and max_usd > 0 else FAKE_DEFAULT_USD
    if max_usd is None or max_usd <= 0:
        raise SpecRefused(
            f"max_usd (> 0) is required for provider {provider!r}: it is the total "
            "spend cap for this run"
        )
    env = os.environ.get("AGENTFOLD_MAX_USD")
    return min(max_usd, float(env)) if env else max_usd


class SpendPool:
    """A spend cap shared by every budgeted client in one run.

    ``bench`` creates 2 clients and ``route`` creates 5, and their costs differ a lot
    (the full tier costs far more than the cheap one). Splitting a total cap evenly
    would stop the expensive client early while the rest of the budget sits unused,
    so the clients draw on one pool instead.
    """

    def __init__(self, total_usd: float) -> None:
        self.total_usd = total_usd
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += usd


class PooledClient(BudgetedClient):
    """A :class:`BudgetedClient` that also draws on a shared :class:`SpendPool`.

    Same semantics as the client's own cap: never START a call once the pool is
    spent, and raise ``BudgetExceeded`` the moment a completed call pushes it over.
    """

    def __init__(self, provider: Any, pool: SpendPool, **kwargs: Any) -> None:
        super().__init__(provider, max_usd=pool.total_usd, **kwargs)
        self.pool = pool

    def call(self, **kwargs: Any) -> Any:
        if self.pool.spent_usd >= self.pool.total_usd:
            raise BudgetExceeded(self.pool.spent_usd, self.pool.total_usd,
                                 "run budget reached before call")
        before = self.spent_usd
        try:
            resp = super().call(**kwargs)
        finally:
            self.pool.add(self.spent_usd - before)
        if self.pool.spent_usd > self.pool.total_usd:
            raise BudgetExceeded(self.pool.spent_usd, self.pool.total_usd,
                                 "run budget exceeded by last call")
        return resp


def _usd(x: float) -> str:
    """Dollars without rounding small caps away ($0.00001 stays $0.00001)."""
    text = f"{x:.10f}".rstrip("0").rstrip(".")
    return text if text not in ("", "0") else "0"


def budget_message(what: str, e: BudgetExceeded) -> str:
    """Say plainly that the run was stopped on purpose, and at which cap."""
    return (
        f"budget exceeded during {what}: stopped at the run's max_usd cap of "
        f"${_usd(e.max_usd)} after spending ${_usd(e.spent_usd)}. The run stops at the "
        "first model call that crosses the cap; raise max_usd to allow more."
    )


def _client_factory(
    provider: str, pool: SpendPool, settings: ServerSettings
) -> Callable[[], Any]:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = settings.log_dir / f"mcp-{ts}.jsonl"
    if provider == "fake":
        from agentfold.llm.fake import FakeLLM

        return lambda: PooledClient(FakeLLM(), pool, log_path=log_path)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SpecRefused(
            "ANTHROPIC_API_KEY is not set in the MCP server's environment. Keys are "
            "read from the environment only, never passed as tool arguments."
        )
    from agentfold.llm.anthropic import AnthropicProvider

    return lambda: PooledClient(AnthropicProvider(), pool, log_path=log_path)


# --- argument validation (cheap, never imports user code) ------------------------------


def _validate(
    tool: str, settings: ServerSettings, kind: str, kw: dict[str, Any]
) -> dict[str, Any]:
    """Check every non-spec argument; return resolved paths and the run cap."""
    out: dict[str, Any] = {}
    if tool == "analyze_workflow":
        if kw.get("trace_inputs") and kind == "project" and not settings.allow_trace:
            raise SpecRefused(
                "trace_inputs runs your graph's own node functions, so it is off by "
                "default; start agentfold-mcp with --allow-trace to enable it"
            )
        if kw.get("measurement_path"):
            out["measurement"] = resolve_path(kw["measurement_path"], settings)
        return out
    if settings.examples_only and kw.get("provider", "fake") != "fake":
        raise SpecRefused(
            "this server runs in examples-only mode, which is offline: provider must be 'fake'"
        )
    metric = kw.get("metric", "none")
    if metric not in METRICS:
        raise SpecRefused(f"metric must be one of {list(METRICS)}, got {metric!r}")
    out["cap"] = run_cap(kw.get("provider", "fake"), kw.get("max_usd"))
    if kw.get("dataset_path"):
        out["dataset"] = resolve_path(kw["dataset_path"], settings)
    elif tool == "route_report":
        raise SpecRefused("dataset_path is required")
    elif kind == "project":
        raise SpecRefused("dataset_path is required for your own graphs")
    return out


# --- tool implementations (plain functions; the MCP layer wraps them) ---------------


def _workflow(spec: str, settings: ServerSettings) -> Any:
    from agentfold.importers.langgraph import import_graph

    graph = resolve_graph(spec, settings)
    try:
        return import_graph(graph)
    except (ValueError, TypeError, AttributeError) as e:
        raise SpecRefused(f"could not load graph {spec!r}: {e}") from e


def _bundled_inputs(spec: str) -> list[dict[str, Any]]:
    name = _bundled_name(_parse_spec(spec)[0])
    if name is None:
        raise SpecRefused("dataset_path is required for your own graphs")
    mod = _load_bundled(name)
    raw = getattr(mod, "INPUTS", None) or getattr(mod, "TRACE_INPUTS", None) or [{}]
    return [{"input": x} for x in raw]


def analyze_impl(
    settings: ServerSettings,
    spec: str,
    trace_inputs: list[Any] | None = None,
    measurement_path: str | None = None,
) -> dict[str, Any]:
    from agentfold.analyze import analyze_graph, estimate_cost

    kind = classify_spec(spec, settings)[0]
    checked = _validate("analyze_workflow", settings, kind, {
        "trace_inputs": trace_inputs, "measurement_path": measurement_path,
    })
    graph = resolve_graph(spec, settings)
    report = analyze_graph(graph, trace_inputs=trace_inputs)
    if "measurement" in checked and report.workflow is not None:
        try:
            m = json.loads(checked["measurement"].read_text(encoding="utf-8"))
            model = m.get("model") or (sorted(
                {n.model for n in report.workflow.nodes.values() if n.model}
            ) or [""])[0]
            if not model:
                raise SpecRefused("measurement has no model and the graph's is unknown")
            report.cost = estimate_cost(
                model, _usage_from(m["separate"]), _usage_from(m["compiled"]), PRICES
            )
        except json.JSONDecodeError as e:
            raise SpecRefused(f"could not read measurement_path: {e}") from e
        except KeyError as e:
            raise SpecRefused(
                f"measurement is missing {e} (need 'separate' and 'compiled'), "
                "or the model has no entry in the price table"
            ) from e
    out = _report_to_dict(report)
    out["spec"] = spec
    out["verdict_label"] = _VERDICT_LABEL.get(report.verdict, report.verdict)
    for f in out["findings"]:
        f["label"] = _PROP_LABEL.get(f["proposition"], f["proposition"])
    out["text"] = _render_text(report, spec, PRICES)
    return out


def bench_impl(
    settings: ServerSettings,
    spec: str,
    dataset_path: str | None = None,
    provider: str = "fake",
    model: str | None = None,
    default_model: str = "",
    metric: str = "none",
    reference_key: str = "reference",
    trials: int = 1,
    max_quality_drop: float = 0.05,
    max_usd: float | None = None,
) -> dict[str, Any]:
    from agentfold.bench.eval import bench
    from agentfold.bench.metrics import BUILTINS, load_dataset

    kind = classify_spec(spec, settings)[0]
    checked = _validate("bench_workflow", settings, kind, {
        "metric": metric, "provider": provider, "max_usd": max_usd,
        "dataset_path": dataset_path,
    })
    workflow = _workflow(spec, settings)
    if "dataset" in checked:
        dataset = load_dataset(checked["dataset"])
    else:
        dataset = _bundled_inputs(spec)
    resolved = _resolve_model(workflow, model, default_model)
    if not resolved:
        raise SpecRefused("could not determine the model; pass model or default_model")
    pool = SpendPool(checked["cap"])
    result = bench(
        workflow, dataset,
        make_client=_client_factory(provider, pool, settings),
        model=resolved, metric=BUILTINS[metric](reference_key), trials=trials,
        max_quality_drop=max_quality_drop, default_model=default_model, prices=PRICES,
    )
    out = result.as_dict()
    out.update({
        "spec": spec, "model": resolved, "provider": provider,
        "max_usd_total": pool.total_usd, "spent_usd": round(pool.spent_usd, 8),
        "text": _render_bench(result, spec, resolved),
    })
    return out


def route_impl(
    settings: ServerSettings,
    spec: str,
    dataset_path: str,
    provider: str = "fake",
    cheap_model: str = "claude-haiku-5-5",
    full_model: str = "claude-sonnet-5-5",
    compile_model: str | None = None,
    metric: str = "none",
    reference_key: str = "reference",
    max_usd: float | None = None,
) -> dict[str, Any]:
    from agentfold.bench.metrics import BUILTINS, load_dataset
    from agentfold.route.run import route_report

    kind = classify_spec(spec, settings)[0]
    checked = _validate("route_report", settings, kind, {
        "metric": metric, "provider": provider, "max_usd": max_usd,
        "dataset_path": dataset_path,
    })
    workflow = _workflow(spec, settings)
    examples = load_dataset(checked["dataset"])
    missing = [i for i, ex in enumerate(examples) if "question" not in ex]
    if missing:
        raise SpecRefused(
            f"examples at {missing[:5]} have no 'question' key "
            '(each needs {"question", "answer", "kind"})'
        )
    compile_m = compile_model or full_model
    pool = SpendPool(checked["cap"])
    rep = route_report(
        workflow, examples, make_client=_client_factory(provider, pool, settings),
        cheap_model=cheap_model, full_model=full_model, compile_model=compile_m,
        metric=BUILTINS[metric](reference_key), default_model=compile_m, prices=PRICES,
    )
    rep.update({
        "spec": spec, "provider": provider, "max_usd_total": pool.total_usd,
        "spent_usd": round(pool.spent_usd, 8), "text": _render_route(rep, spec),
    })
    return rep


def gateway_savings_impl(
    settings: ServerSettings,
    events_log_path: str,
    by_key: bool = False,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    from agentfold.gateway.dashboard import (
        filter_events,
        format_text,
        load_events,
        summarize,
        summarize_by_key,
    )

    rows = load_events(resolve_path(events_log_path, settings))
    rows = filter_events(rows, since=since, until=until)
    summary = summarize(rows)
    out: dict[str, Any] = {"summary": summary.as_dict(), "text": format_text(summary)}
    if by_key:
        out["by_key"] = {k: s.as_dict() for k, s in summarize_by_key(rows).items()}
    return out


def list_examples_impl(settings: ServerSettings) -> dict[str, Any]:
    loc = _bundled_dir()
    if loc is None:
        return {"available": False, "examples": [],
                "note": "the bundled example graphs are not available in this install"}
    pkg = loc[0]
    return {
        "available": True,
        "note": "Analysing a bundled example needs LangGraph: pip install \"agentfold[langgraph]\"",
        "examples": [
            {"name": n, "spec": f"{pkg}.{n}:graph", "expected_verdict": v,
             "reason": r, "why": why}
            for n, v, r, why in EXAMPLES
        ],
    }


# Tools that load a graph; project graphs run in the worker subprocess.
GRAPH_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "analyze_workflow": analyze_impl,
    "bench_workflow": bench_impl,
    "route_report": route_impl,
}


# --- the worker subprocess ------------------------------------------------------------


def run_request(request: dict[str, Any]) -> dict[str, Any]:
    """Run one graph tool call and describe the outcome as JSON (the worker's job).

    Never raises: even ``SystemExit`` from a user's module becomes an error reply.
    """
    tool = request.get("tool", "")
    try:
        settings = ServerSettings.from_dict(request["settings"])
        result = GRAPH_TOOLS[tool](settings, **request["kwargs"])
        return {"ok": True, "result": result}
    except SpecRefused as e:
        return {"ok": False, "message": str(e)}
    except BudgetExceeded as e:
        return {"ok": False, "message": budget_message(tool, e)}
    except SystemExit as e:
        return {"ok": False, "message": (
            f"your code called sys.exit({e.code!r}) while {tool} was loading or running "
            "the graph; the server is unaffected"
        )}
    except BaseException as e:  # noqa: BLE001 - the worker must always reply
        return {"ok": False, "message": f"{tool} failed: {type(e).__name__}: {e}"}


# Module-level so tests can exercise the non-POSIX branch on any OS.
_POSIX = os.name == "posix"


def _kill(proc: Any) -> None:
    """Stop the worker AND anything it started (``proc`` needs ``.pid``/``.kill()``).

    POSIX: the worker leads its own session, so killing the process group takes its
    children with it. Windows: ``taskkill /T`` kills the process tree; if taskkill
    is unavailable we still kill the worker itself.
    """
    if _POSIX:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # pragma: no cover - already gone
            pass
        return
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        proc.kill()
    except (OSError, ProcessLookupError):  # pragma: no cover - already gone
        pass


def _worker_launch(
    tool: str, settings: ServerSettings, kwargs: dict[str, Any]
) -> tuple[list[str], dict[str, str], bytes]:
    """The worker's command line, environment and request bytes.

    ``-P`` keeps the working directory off ``sys.path`` (the worker adds the project
    root itself, after its checks).
    """
    pkg_parent = str(Path(agentfold.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"]
                                      if env.get("PYTHONPATH") else "")
    request = json.dumps({"tool": tool, "settings": settings.to_dict(), "kwargs": kwargs})
    return [sys.executable, "-P", "-m", "agentfold._mcp_worker"], env, request.encode("utf-8")


def _worker_result(tool: str, returncode: int | None, out: bytes, err: bytes) -> dict[str, Any]:
    """Turn the worker's reply (or its absence) into a result or a WorkerFailure."""
    if out.strip():
        try:
            reply = json.loads(out)
        except json.JSONDecodeError:
            reply = None
        if isinstance(reply, dict):
            if reply.get("ok"):
                return dict(reply["result"])
            raise WorkerFailure(str(reply.get("message", f"{tool} failed")))
    last = next((ln for ln in reversed(err.decode("utf-8", "replace").splitlines())
                 if ln.strip()), "")
    raise WorkerFailure(
        f"the process running your graph exited with code {returncode} before "
        f"{tool} returned a result" + (f" (last output: {last[:300]})" if last else "")
    )


async def run_in_worker(
    tool: str, settings: ServerSettings, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Run a graph tool in a fresh subprocess with ``settings.timeout_s``.

    A crash, ``sys.exit``, ``os._exit`` or hang in the user's code costs this one
    call. The call is async, so when the client cancels it, times out, or closes
    the session, the worker and everything it started are killed at once instead
    of running on (and spending) until it finishes. The worker sends its reply on
    a private copy of stdout, so prints from user code cannot corrupt it.
    """
    import anyio

    cmd, env, request = _worker_launch(tool, settings, kwargs)
    proc = await anyio.open_process(
        cmd, cwd=str(settings.project_root), env=env, start_new_session=_POSIX,
    )
    out, err = bytearray(), bytearray()

    async def drain(stream: Any, buf: bytearray) -> None:
        async for chunk in stream:
            buf.extend(chunk)

    try:
        with anyio.fail_after(settings.timeout_s):
            async with anyio.create_task_group() as tg:
                tg.start_soon(drain, proc.stdout, out)
                tg.start_soon(drain, proc.stderr, err)
                try:
                    assert proc.stdin is not None
                    await proc.stdin.send(request)
                    await proc.stdin.aclose()
                except (anyio.BrokenResourceError, anyio.ClosedResourceError, OSError):
                    pass  # the worker died early; its exit code tells the story
            await proc.wait()
    except TimeoutError:
        raise WorkerFailure(
            f"{tool} timed out after {settings.timeout_s:g}s and was stopped; start "
            "agentfold-mcp with a larger --timeout for long runs"
        ) from None
    finally:
        # Runs on success, timeout, error AND cancellation: never leave a worker behind.
        with anyio.CancelScope(shield=True):
            if proc.returncode is None:
                _kill(proc)
            with anyio.move_on_after(5):
                await proc.aclose()
    return _worker_result(tool, proc.returncode, bytes(out), bytes(err))


async def dispatch(tool: str, settings: ServerSettings, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Validate cheaply in-process, then run bundled examples in a thread here and
    project graphs in the worker subprocess."""
    import functools

    import anyio

    kind = classify_spec(kwargs["spec"], settings)[0]
    _validate(tool, settings, kind, kwargs)
    if kind == "bundled":
        return await anyio.to_thread.run_sync(
            functools.partial(GRAPH_TOOLS[tool], settings, **kwargs)
        )
    return await run_in_worker(tool, settings, kwargs)


# --- the MCP server -----------------------------------------------------------


def build_server(
    project_root: str | os.PathLike[str] = ".",
    *,
    examples_only: bool = False,
    allow: tuple[str, ...] | list[str] = (),
    allow_trace: bool = False,
    runs_dir: str | os.PathLike[str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Any:
    """Build the MCP server. Raises :class:`MissingExtra` without the ``mcp`` extra."""
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
        from pydantic import Field
    except ImportError as e:
        raise MissingExtra(INSTALL_HINT) from e

    settings = ServerSettings(
        Path(project_root), examples_only=examples_only, allow=tuple(allow),
        allow_trace=allow_trace, runs_dir=None if runs_dir is None else Path(runs_dir),
        timeout_s=timeout_s,
    )
    instructions = _INSTRUCTIONS
    if examples_only:
        instructions += (
            " This server is examples-only: it serves the bundled example graphs with the "
            "offline 'fake' provider and refuses any other module, file or provider."
        )
    server = MCPServer("agentfold", instructions=instructions, version=agentfold.__version__)

    def tool_error(e: BaseException, what: str) -> Exception:
        if isinstance(e, (SpecRefused, WorkerFailure)):
            return ToolError(str(e))
        if isinstance(e, BudgetExceeded):
            return ToolError(budget_message(what, e))
        if isinstance(e, SystemExit):
            return ToolError(f"{what} failed: sys.exit({e.code!r}) was called")
        return ToolError(f"{what} failed: {type(e).__name__}: {e}")

    def guard(fn: Callable[[], dict[str, Any]], what: str) -> dict[str, Any]:
        try:
            return fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001 - always tell the client why
            raise tool_error(e, what) from e

    async def graph_tool(tool: str, **kwargs: Any) -> dict[str, Any]:
        # Cancellation (a BaseException) is deliberately NOT caught: it must reach
        # run_in_worker so the worker is killed.
        try:
            return await dispatch(tool, settings, kwargs)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - always tell the client why
            raise tool_error(e, tool) from e

    # Loading a graph imports (and, with trace_inputs, runs) the user's code, so the
    # graph tools are NOT read-only, whatever the analysis itself does.
    runs_code = ToolAnnotations(read_only_hint=False, open_world_hint=True)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    Spec = Annotated[str, Field(
        description="Graph to load, as 'module.path:attr' naming a compiled LangGraph graph "
        "or StateGraph object under the project root, or a bundled example spec from "
        "list_examples. Functions are never called."
    )]
    Provider = Annotated[str, Field(
        description="'fake' (offline FakeLLM, default, no spend) or 'anthropic' (real "
        "calls; needs max_usd and ANTHROPIC_API_KEY in the server's environment)."
    )]
    MaxUsd = Annotated[float | None, Field(
        description="Total spend cap in USD for this run, shared by all its model calls. "
        "Required when provider is not 'fake'; also capped by AGENTFOLD_MAX_USD."
    )]
    Metric = Annotated[str, Field(description="Quality metric: 'exact', 'contains' or 'none'.")]

    @server.tool(annotations=runs_code)
    async def analyze_workflow(
        spec: Spec,
        trace_inputs: Annotated[list[Any] | None, Field(
            description="Optional inputs to trace, to resolve dynamic router targets. "
            "Tracing runs your graph's own node functions, so for your own graphs it "
            "needs the server flag --allow-trace."
        )] = None,
        measurement_path: Annotated[str | None, Field(
            description="Optional JSON file under the project root with measured "
            "{model, separate, compiled} usage. Cost is only shown from a measurement."
        )] = None,
    ) -> dict[str, Any]:
        """Will this LangGraph graph compile into one cached conversation?

        Returns the verdict (compilable / partial / not_compilable), findings mapped to
        Proposition 1, the nodes that must fall back to separate calls, the models, and a
        cost estimate only when a measurement is supplied (savings are never estimated
        without data). Loading the graph imports its module.
        """
        return await graph_tool("analyze_workflow", spec=spec, trace_inputs=trace_inputs,
                          measurement_path=measurement_path)

    @server.tool(annotations=runs_code)
    async def bench_workflow(
        spec: Spec,
        dataset_path: Annotated[str | None, Field(
            description="Golden set JSONL under the project root, one {\"input\": ..., "
            "\"reference\": ...} per line. Optional for bundled examples (uses their inputs)."
        )] = None,
        provider: Provider = "fake",
        model: Annotated[str | None, Field(
            description="Model id (else inferred from the graph)")] = None,
        default_model: Annotated[str, Field(
            description="Model for nodes that declare none")] = "",
        metric: Metric = "none",
        reference_key: Annotated[str, Field(
            description="Dataset field holding the reference answer")] = "reference",
        trials: Annotated[int, Field(ge=1, le=20)] = 1,
        max_quality_drop: float = 0.05,
        max_usd: MaxUsd = None,
    ) -> dict[str, Any]:
        """Benchmark separate (one call per node) vs compiled (one cached conversation).

        Reports quality next to tokens, USD and latency for each mode, the input-cost and
        total-cost saving, and a regression gate that fails if quality drops by more than
        max_quality_drop. With provider 'fake' the numbers exercise the pipeline only.
        """
        return await graph_tool(
            "bench_workflow", spec=spec, dataset_path=dataset_path, provider=provider,
            model=model, default_model=default_model, metric=metric,
            reference_key=reference_key, trials=trials, max_quality_drop=max_quality_drop,
            max_usd=max_usd,
        )

    @server.tool(annotations=read_only)
    def list_examples() -> dict[str, Any]:
        """List the example graphs bundled with agentfold and their expected verdicts.

        Each spec can be passed to analyze_workflow or bench_workflow as is.
        """
        return guard(lambda: list_examples_impl(settings), "list_examples")

    @server.resource(PHASE1_URI, name="phase1_results", mime_type="text/markdown",
                     description="Measured Phase 1 compile results, losses included.")
    def phase1_results() -> str:
        return PHASE1_RESULTS_MD

    if examples_only:  # route_report and gateway_savings only work on files
        return server


    @server.tool(annotations=runs_code)
    async def route_report(
        spec: Spec,
        dataset_path: Annotated[str, Field(
            description="QA set JSONL under the project root, one {\"question\", "
            "\"answer\", \"kind\"} per line (kind: mc | numeric | text)."
        )],
        provider: Provider = "fake",
        cheap_model: str = "claude-haiku-5-5",
        full_model: str = "claude-sonnet-5-5",
        compile_model: Annotated[str | None, Field(
            description="Model for the compile bench (else full_model)")] = None,
        metric: Metric = "none",
        reference_key: Annotated[str, Field(
            description="Dataset field holding the reference answer")] = "reference",
        max_usd: MaxUsd = None,
    ) -> dict[str, Any]:
        """Report compile-saving AND route-saving on one QA set (the `agentfold route` view).

        Route: always-cheap, a naive length heuristic, the cheap->verify->escalate cascade,
        always-full and the oracle, each with quality and cost, plus the route quality
        gate. Compile: separate vs compiled. The stacked saving is illustrative.
        """
        return await graph_tool(
            "route_report", spec=spec, dataset_path=dataset_path, provider=provider,
            cheap_model=cheap_model, full_model=full_model, compile_model=compile_model,
            metric=metric, reference_key=reference_key, max_usd=max_usd,
        )

    @server.tool(annotations=read_only)
    def gateway_savings(
        events_log_path: Annotated[str, Field(
            description="The gateway's JSONL event log, under the project root")],
        by_key: Annotated[bool, Field(
            description="Also break the summary down per gateway API key (tenant)")] = False,
        since: Annotated[str | None, Field(description="ISO-8601 start (UTC)")] = None,
        until: Annotated[str | None, Field(description="ISO-8601 end (UTC)")] = None,
    ) -> dict[str, Any]:
        """Summarise a routing gateway's event log (read-only).

        Tier split, escalation rate, actual spend, and the shadow-mode would-be saving
        with its measured cheap-vs-full agreement. Active traffic has no always-full
        counterfactual, so the saving number comes from shadow traffic only.
        """
        return guard(lambda: gateway_savings_impl(
            settings, events_log_path, by_key, since, until), "gateway_savings")

    return server


CONFIG_CLIENTS = ("claude-code", "claude-desktop", "cursor", "vscode", "devin", "generic")

_CONFIG_WHERE = {
    "claude-code": "Run this from your project folder (add --scope project to share it).",
    "claude-desktop": "Merge into claude_desktop_config.json (Claude menu > Settings... > "
                      "Developer > Edit Config), then quit and restart Claude Desktop.",
    "cursor": "Save as .cursor/mcp.json in your project (or ~/.cursor/mcp.json).",
    "vscode": "Save as .mcp.json at the workspace root, then run 'MCP: List Servers'.",
    "devin": "Save as .devin/mcp_config.json in your project "
             "(or ~/.config/devin/mcp_config.json).",
    "generic": "Use this command and these args in your client's stdio server config.",
}


def _server_command() -> list[str]:
    """How to start THIS environment's server: its agentfold-mcp script if present,
    else ``python -m agentfold.mcp_server`` with this interpreter. sys.executable is
    used as-is (not resolved), so a venv's python stays the venv's python."""
    bindir = Path(sys.executable).parent
    for name in ("agentfold-mcp", "agentfold-mcp.exe"):
        script = bindir / name
        if script.is_file():
            return [str(script)]
    return [sys.executable, "-m", "agentfold.mcp_server"]


def print_config(client: str, root: Path, args: argparse.Namespace) -> int:
    """Print a ready-to-paste stdio config with this environment's absolute paths.

    The config goes to stdout (pipe it straight into a file); hints and warnings go
    to stderr. It never includes an API key.
    """
    import shlex

    cmd = _server_command()
    server_args = cmd[1:] + ["--project-root", str(root.resolve())]
    for prefix in args.allow:
        server_args += ["--allow", prefix]
    if args.allow_trace:
        server_args.append("--allow-trace")
    if args.timeout != DEFAULT_TIMEOUT_S:
        server_args += ["--timeout", f"{args.timeout:g}"]
    if args.runs_dir:
        server_args += ["--runs-dir", str(Path(args.runs_dir).expanduser().resolve())]

    if client == "claude-code":
        words = ["claude", "mcp", "add", "--transport", "stdio", "agentfold", "--",
                 cmd[0], *server_args]
        print(shlex.join(words) if _POSIX else subprocess.list2cmdline(words))
    else:
        entry: dict[str, Any] = {"command": cmd[0], "args": server_args}
        if client == "vscode":
            entry = {"type": "stdio", **entry}
        print(json.dumps({"mcpServers": {"agentfold": entry}}, indent=2))

    def note(msg: str) -> None:
        print(f"agentfold-mcp: {msg}", file=sys.stderr)

    note(_CONFIG_WHERE[client])
    note("for paid runs, give the server ANTHROPIC_API_KEY through the client's env "
         "setting for it; never put a key in a file you commit")
    for module, extra in (("mcp", "mcp"), ("langgraph", "langgraph")):
        if importlib.util.find_spec(module) is None:
            note(f"warning: {module!r} is not installed in this environment "
                 f"({sys.executable}); run: pip install \"agentfold[{extra}]\"")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentfold-mcp",
        description="Serve agentfold's tools over MCP. stdio (default) is for your own "
        "graphs: run it inside your project's environment. streamable-http is for demo "
        "hosting and serves the bundled example graphs only.",
    )
    p.add_argument("--version", action="version", version=f"agentfold {agentfold.__version__}")
    p.add_argument(
        "--transport", choices=["stdio", "streamable-http"], default="stdio",
        help="stdio (default) or streamable-http (examples-only, offline)",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="streamable-http bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000,
                   help="streamable-http port (default 8000); the endpoint is /mcp")
    p.add_argument(
        "--print-config", choices=CONFIG_CLIENTS, default=None, metavar="CLIENT",
        help="print a ready-to-paste stdio config for this environment and project, then "
        f"exit; CLIENT is one of: {', '.join(CONFIG_CLIENTS)}",
    )
    p.add_argument(
        "--project-root", default=None,
        help="stdio only: graphs and files must live under this directory (default: cwd)",
    )
    p.add_argument(
        "--allow", action="append", default=[], metavar="MODULE_PREFIX",
        help="stdio only: load project graphs only from these module prefixes "
        "(repeatable), e.g. --allow myapp.graphs",
    )
    p.add_argument(
        "--allow-trace", action="store_true",
        help="stdio only: let analyze_workflow's trace_inputs run your graph's own node "
        "functions",
    )
    p.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="SECONDS",
        help=f"stop a tool call on your own graph after this long (default {DEFAULT_TIMEOUT_S:g})",
    )
    p.add_argument(
        "--runs-dir", default=None,
        help="where run logs go (default: <project-root>/runs; a temp dir for streamable-http)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    http = args.transport == "streamable-http"
    if http and (args.project_root is not None or args.allow or args.allow_trace):
        parser.error(
            "--project-root, --allow and --allow-trace apply to stdio only; "
            "--transport streamable-http serves the bundled examples only"
        )
    root = Path(args.project_root or ".").expanduser()
    if not root.is_dir():
        print(f"agentfold-mcp: error: --project-root {root} is not a directory",
              file=sys.stderr)
        return 2
    if args.print_config:
        if http:
            parser.error("--print-config writes configs for the stdio transport; for the "
                         "examples-only HTTP demo, see the README")
        return print_config(args.print_config, root, args)
    try:
        server = build_server(
            root, examples_only=http, allow=args.allow, allow_trace=args.allow_trace,
            runs_dir=args.runs_dir, timeout_s=args.timeout,
        )
    except MissingExtra:
        print(f"agentfold-mcp: error: {INSTALL_HINT}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"agentfold-mcp: error: {e}", file=sys.stderr)
        return 2
    if http:
        # The SDK turns on DNS-rebinding protection for localhost binds by itself.
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
