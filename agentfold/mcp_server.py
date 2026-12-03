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
untrusted. A ``module:attr`` spec is only imported when its file lives under the
project root or is one of the bundled examples, and the named attribute is never
*called*: it has to already be a graph object. File arguments must sit under the
project root. The default provider is the offline ``fake``; a paid provider needs
an explicit ``max_usd`` (further capped by ``AGENTFOLD_MAX_USD``). API keys come
from the server's environment only and are never tool arguments.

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
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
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
from agentfold.llm.pricing import PRICES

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
     "a real cycle (draft -> critique -> revise -> ...)"),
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


class SpecRefused(ValueError):
    """A tool argument was refused (outside the allowed roots, malformed, ...)."""


class MissingExtra(ImportError):
    """The ``mcp`` extra is not installed."""


@dataclass
class ServerSettings:
    project_root: Path
    examples_only: bool = False

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).expanduser().resolve()

    @property
    def log_dir(self) -> Path:
        if self.examples_only:
            return Path(tempfile.gettempdir()) / "agentfold-mcp-runs"
        return self.project_root / "runs"


# --- loading graphs safely ----------------------------------------------------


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


def _inside(path: str | os.PathLike[str], root: Path) -> bool:
    return Path(path).resolve().is_relative_to(root)


def _spec_locations(spec: ModuleSpec) -> list[str]:
    if spec.has_location and spec.origin:
        return [spec.origin]
    return list(spec.submodule_search_locations or [])


def _module_locations(mod: Any) -> list[str]:
    if getattr(mod, "__file__", None):
        return [mod.__file__]
    return list(getattr(mod, "__path__", []) or [])


def _check_project_module(module: str, root: Path) -> None:
    """Resolve ``module`` WITHOUT importing it; refuse unless every package on the
    way, and the module file itself, lives under ``root``."""
    outside = SpecRefused(
        f"module {module!r} is outside the project root {root}; agentfold-mcp only "
        "imports graphs from the project root (--project-root) or the bundled examples"
    )
    parts = module.split(".")
    for i in range(1, len(parts) + 1):
        loaded = sys.modules.get(".".join(parts[:i]))
        if loaded is not None:
            locs = _module_locations(loaded)
            if not locs or not all(_inside(p, root) for p in locs):
                raise outside
    # A top-level find_spec never executes module code (only dotted names import parents).
    spec = importlib.util.find_spec(parts[0])
    if spec is None:
        raise SpecRefused(f"module {module!r} was not found under the project root {root}")
    for part in parts[1:]:
        locs = _spec_locations(spec)
        if not locs or not all(_inside(p, root) for p in locs):
            raise outside
        search = spec.submodule_search_locations
        if not search:
            raise SpecRefused(f"{spec.name!r} is not a package, so {module!r} cannot exist")
        found = PathFinder.find_spec(part, list(search))
        if found is None:
            raise SpecRefused(f"module {module!r} was not found under the project root {root}")
        spec = found
    locs = _spec_locations(spec)
    if not locs or not all(_inside(p, root) for p in locs):
        raise outside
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
    """
    module, attr = _parse_spec(spec)
    name = _bundled_name(module)
    if name is not None:
        mod = _load_bundled(name)
    elif settings.examples_only:
        raise SpecRefused(
            f"this server runs in examples-only mode and only loads the bundled examples "
            f"(see list_examples); refused {spec!r}"
        )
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


# --- spend ------------------------------------------------------------------


def per_client_cap(provider: str, max_usd: float | None, *, n_clients: int) -> float:
    """Split a TOTAL spend cap across the budgeted clients a run creates.

    ``bench`` makes 2 clients (separate, compiled) and ``route`` makes 5; the CLI's
    ``--max-usd`` applies to each one. Here ``max_usd`` is the total for the run,
    and for a paid provider it is also capped by ``AGENTFOLD_MAX_USD`` when set.
    """
    if provider not in PROVIDERS:
        raise SpecRefused(f"provider must be one of {list(PROVIDERS)}, got {provider!r}")
    if provider == "fake":
        total = max_usd if max_usd is not None and max_usd > 0 else FAKE_DEFAULT_USD
    else:
        if max_usd is None or max_usd <= 0:
            raise SpecRefused(
                f"max_usd (> 0) is required for provider {provider!r}: it is the total "
                "spend cap for this run"
            )
        total = max_usd
        env = os.environ.get("AGENTFOLD_MAX_USD")
        if env:
            total = min(total, float(env))
    return total / n_clients


def _client_factory(provider: str, cap: float, settings: ServerSettings) -> Callable[[], Any]:
    from agentfold.llm.client import BudgetedClient

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = settings.log_dir / f"mcp-{ts}.jsonl"
    if provider == "fake":
        from agentfold.llm.fake import FakeLLM

        return lambda: BudgetedClient(FakeLLM(), max_usd=cap, log_path=log_path)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SpecRefused(
            "ANTHROPIC_API_KEY is not set in the MCP server's environment. Keys are "
            "read from the environment only, never passed as tool arguments."
        )
    from agentfold.llm.anthropic import AnthropicProvider

    return lambda: BudgetedClient(AnthropicProvider(), max_usd=cap, log_path=log_path)


# --- tool implementations (plain functions; the MCP layer wraps them) ---------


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

    graph = resolve_graph(spec, settings)
    report = analyze_graph(graph, trace_inputs=trace_inputs)
    if measurement_path and report.workflow is not None:
        try:
            m = json.loads(resolve_path(measurement_path, settings).read_text(encoding="utf-8"))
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

    if metric not in METRICS:
        raise SpecRefused(f"metric must be one of {list(METRICS)}, got {metric!r}")
    cap = per_client_cap(provider, max_usd, n_clients=2)
    workflow = _workflow(spec, settings)
    if dataset_path:
        dataset = load_dataset(resolve_path(dataset_path, settings))
    else:
        dataset = _bundled_inputs(spec)
    resolved = _resolve_model(workflow, model, default_model)
    if not resolved:
        raise SpecRefused("could not determine the model; pass model or default_model")
    result = bench(
        workflow, dataset,
        make_client=_client_factory(provider, cap, settings),
        model=resolved, metric=BUILTINS[metric](reference_key), trials=trials,
        max_quality_drop=max_quality_drop, default_model=default_model, prices=PRICES,
    )
    out = result.as_dict()
    out.update({
        "spec": spec, "model": resolved, "provider": provider,
        "max_usd_total": cap * 2,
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

    if metric not in METRICS:
        raise SpecRefused(f"metric must be one of {list(METRICS)}, got {metric!r}")
    cap = per_client_cap(provider, max_usd, n_clients=5)
    workflow = _workflow(spec, settings)
    examples = load_dataset(resolve_path(dataset_path, settings))
    missing = [i for i, ex in enumerate(examples) if "question" not in ex]
    if missing:
        raise SpecRefused(
            f"examples at {missing[:5]} have no 'question' key "
            '(each needs {"question", "answer", "kind"})'
        )
    compile_m = compile_model or full_model
    rep = route_report(
        workflow, examples, make_client=_client_factory(provider, cap, settings),
        cheap_model=cheap_model, full_model=full_model, compile_model=compile_m,
        metric=BUILTINS[metric](reference_key), default_model=compile_m, prices=PRICES,
    )
    rep.update({
        "spec": spec, "provider": provider, "max_usd_total": cap * 5,
        "text": _render_route(rep, spec),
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


# --- the MCP server -----------------------------------------------------------


def build_server(project_root: str | os.PathLike[str] = ".", *, examples_only: bool = False) -> Any:
    """Build the MCP server. Raises :class:`MissingExtra` without the ``mcp`` extra."""
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
        from pydantic import Field
    except ImportError as e:
        raise MissingExtra(INSTALL_HINT) from e

    from agentfold.llm.types import BudgetExceeded

    settings = ServerSettings(Path(project_root), examples_only=examples_only)
    server = MCPServer(
        "agentfold", instructions=_INSTRUCTIONS, version=agentfold.__version__,
    )

    def guard(fn: Callable[[], dict[str, Any]], what: str) -> dict[str, Any]:
        try:
            return fn()
        except SpecRefused as e:
            raise ToolError(str(e)) from e
        except BudgetExceeded as e:
            raise ToolError(f"budget exceeded during {what}: {e}") from e
        except (OSError, ValueError, KeyError, TypeError, ImportError) as e:
            raise ToolError(f"{what} failed: {type(e).__name__}: {e}") from e

    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    runs = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)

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
        description="Total spend cap in USD for this run. Required when provider is not "
        "'fake'; also capped by AGENTFOLD_MAX_USD when that is set."
    )]
    Metric = Annotated[str, Field(description="Quality metric: 'exact', 'contains' or 'none'.")]

    @server.tool(annotations=read_only)
    def analyze_workflow(
        spec: Spec,
        trace_inputs: Annotated[list[Any] | None, Field(
            description="Optional inputs to trace, to resolve dynamic router targets. "
            "Tracing runs your graph's own node functions."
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
        without data).
        """
        return guard(lambda: analyze_impl(settings, spec, trace_inputs, measurement_path),
                     "analyze")

    @server.tool(annotations=runs)
    def bench_workflow(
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
        return guard(lambda: bench_impl(
            settings, spec, dataset_path, provider, model, default_model, metric,
            reference_key, trials, max_quality_drop, max_usd,
        ), "bench")

    @server.tool(annotations=runs)
    def route_report(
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
        return guard(lambda: route_impl(
            settings, spec, dataset_path, provider, cheap_model, full_model,
            compile_model, metric, reference_key, max_usd,
        ), "route")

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

    return server


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentfold-mcp",
        description="Serve agentfold's tools over MCP (stdio). Run it inside the project "
        "whose graphs you want to analyse.",
    )
    p.add_argument("--version", action="version", version=f"agentfold {agentfold.__version__}")
    p.add_argument(
        "--project-root", default=".",
        help="only graphs and files under this directory can be loaded (default: cwd)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.project_root).expanduser()
    if not root.is_dir():
        print(f"agentfold-mcp: error: --project-root {root} is not a directory",
              file=sys.stderr)
        return 2
    try:
        server = build_server(root)
    except MissingExtra:
        print(f"agentfold-mcp: error: {INSTALL_HINT}", file=sys.stderr)
        return 1
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
