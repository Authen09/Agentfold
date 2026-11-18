"""agentfold command-line interface.

v0.1 ships one command, ``analyze`` (PROJECT.md Phase 3):

    agentfold analyze examples.graphs.linear:graph

It imports the LangGraph graph named by ``module:attr``, prints a
compilable / partial / not-compilable verdict with reasons mapped to the paper's
Proposition 1, and a cost section backed by the configurable price table. Cost
*savings* are only shown from a supplied measurement — never fabricated.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any

from agentfold.analyze import (
    COMPILABLE,
    NOT_COMPILABLE,
    PARTIAL,
    AnalysisReport,
    estimate_cost,
)
from agentfold.ir import Workflow
from agentfold.llm.pricing import PRICES, ModelPrice
from agentfold.llm.types import Usage

_VERDICT_LABEL = {
    COMPILABLE: "COMPILABLE",
    PARTIAL: "PARTIAL (compile safe regions, fall back elsewhere)",
    NOT_COMPILABLE: "NOT COMPILABLE",
}
_PROP_LABEL = {
    "same_model": "Prop 1: single shared model",
    "i_tools": "Prop 1(i): deterministic tools",
    "ii_routing": "Prop 1(ii): routing on visible state",
    "iii_decoding": "Prop 1(iii): deterministic decoding",
    "structure": "structural (v0.1 non-goal)",
}


def _load_prices(path: str | None) -> dict[str, ModelPrice]:
    if not path:
        return PRICES
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {m: ModelPrice(**vals) for m, vals in raw.items()}


def _usage_from(d: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(d.get("input_tokens", 0)),
        cache_read_tokens=int(d.get("cache_read_tokens", 0)),
        cache_write_tokens=int(d.get("cache_write_tokens", 0)),
        output_tokens=int(d.get("output_tokens", 0)),
    )


def _models_in(wf: Workflow) -> list[str]:
    return sorted({n.model for n in wf.nodes.values() if n.model})


def _render_text(report: AnalysisReport, spec: str, prices: dict[str, ModelPrice]) -> str:
    out: list[str] = [f"agentfold analyze: {spec}", ""]
    out.append(f"Verdict: {_VERDICT_LABEL.get(report.verdict, report.verdict)}")

    wf = report.workflow
    if wf is not None:
        n_cond = len(wf.conditional_edges)
        out.append(
            f"Nodes: {len(wf.nodes)}  Static edges: {len(wf.static_edges)}  "
            f"Conditional: {n_cond}  Entry: {wf.entry}  Finish: {wf.finish}"
        )
        models = _models_in(wf)
        out.append(f"Models: {models or '[unknown]'}")
    out.append("")

    if report.blockers:
        out.append("Blockers (must fall back / cannot compile):")
        for f in report.blockers:
            out.append(f"  [{_PROP_LABEL.get(f.proposition, f.proposition)}] {f.message}")
    if report.risks:
        out.append("Risks (unverified — would need fallback or evidence):")
        for f in report.risks:
            out.append(f"  [{_PROP_LABEL.get(f.proposition, f.proposition)}] {f.message}")
    if not report.findings:
        out.append("No blockers or risks found — all checkable conditions hold.")
    if report.fallback_nodes:
        out.append(f"Nodes to execute separately (fall back): {report.fallback_nodes}")
    out.append("")

    out.append("Cost (configurable price table, USD per 1M tokens):")
    shown = _models_in(wf) if wf is not None else []
    for m in shown:
        p = prices.get(m)
        if p is None:
            out.append(f"  {m}: no price in table")
        else:
            out.append(
                f"  {m}: input ${p.input}  cache-read ${p.cache_read}  "
                f"cache-write ${p.cache_write}  output ${p.output}"
            )
    if report.cost is not None:
        c = report.cost
        out.append(
            f"  Measured: separate ${c.separate_usd:.6f} -> compiled "
            f"${c.compiled_usd:.6f}  (total saved {c.saved_pct:.1f}%, "
            f"input-cost saved {c.input_saved_pct:.1f}%)"
        )
    else:
        out.append(
            "  No measurement supplied; savings are not estimated without data. "
            "Run `agentfold bench` (Phase 5) or pass --measurement FILE."
        )
    return "\n".join(out)


def _report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    wf = report.workflow
    return {
        "verdict": report.verdict,
        "fallback_nodes": report.fallback_nodes,
        "findings": [asdict(f) for f in report.findings],
        "workflow": None
        if wf is None
        else {
            "nodes": sorted(wf.nodes),
            "entry": wf.entry,
            "finish": wf.finish,
            "models": _models_in(wf),
            "conditional_edges": [e.src for e in wf.conditional_edges],
        },
        "cost": None if report.cost is None else report.cost.as_dict(),
    }


# Exit codes: 0 compilable/partial, 1 not_compilable, 2 usage/input error.
_USAGE_ERROR = 2


def _fail(message: str) -> int:
    print(f"agentfold: error: {message}", file=sys.stderr)
    return _USAGE_ERROR


def _render_routing_headroom(sr: Any) -> str:
    return "\n".join([
        "",
        "Routing headroom (CHEAP vs FULL on your dataset):",
        f"  CHEAP matches FULL on {sr.headroom * 100:.0f}% of {sr.n} queries "
        f"(genuinely need FULL: {sr.needs_full * 100:.0f}%)",
        f"  Quality: CHEAP {sr.cheap_quality:.3f}  FULL {sr.full_quality:.3f}   "
        f"FULL costs {sr.cost_ratio:.1f}x CHEAP",
        "  => a per-query router can serve the easy majority cheap; run "
        "`agentfold route` for the full cascade benchmark + quality gate.",
    ])


def _run_route_survey(args: argparse.Namespace, prices: dict[str, ModelPrice]) -> Any:
    """Optional routing-headroom survey for the audit (CHEAP vs FULL on a dataset)."""
    from agentfold.bench.metrics import load_dataset
    from agentfold.bench.route_survey import run_survey
    from agentfold.bench.tasksets import grade_example

    dataset = load_dataset(args.route_dataset)
    factory = _make_client_factory(args.provider, args.max_usd, prices)
    return run_survey(
        dataset, make_client=factory,
        cheap_model=args.cheap_model, full_model=args.full_model,
        example_grader=grade_example, prices=prices,
    )


def _cmd_analyze(args: argparse.Namespace) -> int:
    # Imported lazily so `--help` works without langgraph installed.
    from agentfold.analyze import analyze_graph

    try:
        trace_inputs = json.loads(args.trace_inputs) if args.trace_inputs else None
    except json.JSONDecodeError as e:
        return _fail(f"--trace-inputs is not valid JSON: {e}")

    try:
        prices = _load_prices(args.prices)
    except (OSError, json.JSONDecodeError, TypeError) as e:
        return _fail(f"could not load --prices table: {e}")

    try:
        report = analyze_graph(args.spec, trace_inputs=trace_inputs)
    except (ModuleNotFoundError, ImportError, AttributeError, ValueError, TypeError) as e:
        return _fail(f"could not load graph {args.spec!r}: {e}")

    if args.measurement and report.workflow is not None:
        try:
            with open(args.measurement, encoding="utf-8") as fh:
                m = json.load(fh)
            model = m.get("model") or (_models_in(report.workflow) or [""])[0]
            if not model:
                return _fail("measurement has no model and the graph's is unknown")
            report.cost = estimate_cost(
                model, _usage_from(m["separate"]), _usage_from(m["compiled"]), prices
            )
        except (OSError, json.JSONDecodeError) as e:
            return _fail(f"could not read --measurement file: {e}")
        except KeyError as e:
            return _fail(
                f"measurement is missing {e} (need 'separate' and 'compiled'), "
                "or the model has no entry in the price table"
            )

    survey = None
    if getattr(args, "route_dataset", None):
        from agentfold.llm.types import BudgetExceeded
        try:
            survey = _run_route_survey(args, prices)
        except (OSError, ValueError) as e:
            return _fail(f"could not run --route-dataset survey: {e}")
        except BudgetExceeded as e:
            return _fail(f"budget exceeded during routing survey: {e}")

    if args.json:
        out = _report_to_dict(report)
        if survey is not None:
            out["routing"] = survey.as_dict()
        print(json.dumps(out, indent=2))
    else:
        text = _render_text(report, args.spec, prices)
        if survey is not None:
            text += "\n" + _render_routing_headroom(survey)
        print(text)

    # Exit code mirrors the verdict so the command is CI-usable.
    return {COMPILABLE: 0, PARTIAL: 0, NOT_COMPILABLE: 1}.get(report.verdict, 1)


def _make_client_factory(provider: str, max_usd: float, prices):
    """Return a zero-arg factory producing a fresh budgeted client per mode."""
    from agentfold.llm.client import BudgetedClient

    if provider == "fake":
        from agentfold.llm.fake import FakeLLM

        def factory():
            return BudgetedClient(FakeLLM(), max_usd=max_usd, prices=prices)

    elif provider == "anthropic":
        from agentfold.llm.anthropic import AnthropicProvider

        def factory():
            return BudgetedClient(AnthropicProvider(), max_usd=max_usd, prices=prices)

    else:  # pragma: no cover - argparse choices guard this
        raise ValueError(f"unknown provider {provider!r}")

    return factory


def _resolve_model(workflow, requested: str | None, default_model: str) -> str | None:
    if requested:
        return requested
    models = sorted({n.model for n in workflow.nodes.values() if n.model})
    if len(models) == 1:
        return models[0]
    if default_model:
        return default_model
    return None  # ambiguous or unknown


def _cmd_bench(args: argparse.Namespace) -> int:
    from agentfold.bench.eval import bench
    from agentfold.bench.metrics import BUILTINS, load_dataset
    from agentfold.importers.langgraph import import_graph, load_graph
    from agentfold.llm.types import BudgetExceeded

    try:
        prices = _load_prices(args.prices)
    except (OSError, json.JSONDecodeError, TypeError) as e:
        return _fail(f"could not load --prices table: {e}")

    try:
        workflow = import_graph(load_graph(args.spec))
    except (ModuleNotFoundError, ImportError, AttributeError, ValueError, TypeError) as e:
        return _fail(f"could not load graph {args.spec!r}: {e}")

    try:
        dataset = load_dataset(args.dataset)
    except (OSError, ValueError) as e:
        return _fail(f"could not load --dataset: {e}")

    model = _resolve_model(workflow, args.model, args.default_model)
    if not model:
        return _fail("could not determine the model; pass --model or --default-model")

    metric = BUILTINS[args.metric](args.reference_key)
    factory = _make_client_factory(args.provider, args.max_usd, prices)

    try:
        result = bench(
            workflow,
            dataset,
            make_client=factory,
            model=model,
            metric=metric,
            trials=args.trials,
            max_quality_drop=args.max_quality_drop,
            default_model=args.default_model,
            prices=prices,
        )
    except BudgetExceeded as e:
        return _fail(f"budget exceeded during bench: {e}")
    except (ValueError, KeyError) as e:
        return _fail(f"bench failed: {e}")

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(_render_bench(result, args.spec, model))

    # Exit non-zero if the regression gate failed (CI-usable).
    return 0 if result.gate_passed else 1


def _render_bench(result, spec: str, model: str) -> str:
    sep, comp = result.separate, result.compiled
    lines = [
        f"agentfold bench: {spec}  (model {model})",
        "",
        f"{'mode':<10} {'quality':>8} {'calls':>6} {'in $':>12} {'total $':>12} {'latency s':>10}",
    ]
    for s in (sep, comp):
        lines.append(
            f"{s.mode:<10} {s.metric_mean:>8.3f} {s.n_calls:>6} "
            f"{s.input_usd:>12.6f} {s.total_usd:>12.6f} {s.latency_s:>10.3f}"
        )
    lines += [
        "",
        f"Input-cost saved: {result.input_cost_saved_pct:.1f}%   "
        f"(total-cost saved: {result.total_cost_saved_pct:.1f}%)",
        f"Quality drop: {result.quality_drop:+.3f}  (allowed {result.max_quality_drop})",
        f"Regression gate: {'PASS' if result.gate_passed else 'FAIL'}",
    ]
    return "\n".join(lines)


def _render_route(rep: dict[str, Any], spec: str) -> str:
    r = rep["route"]
    lines = [
        f"agentfold route: {spec}  (n={rep['n']} queries)",
        "",
        f"{'strategy':<16} {'quality':>8} {'cost $':>10} {'full-rate':>9}",
    ]
    for name in ("always_cheap", "naive_heuristic", "cascade", "always_full", "oracle"):
        s = r[name]
        lines.append(f"{name:<16} {s['quality']:>8.3f} {s['cost_usd']:>10.6f} "
                     f"{s['full_rate']:>9.2f}")
    g = rep["route_gate"]
    lines += [
        "",
        "Two levers stacked:",
        f"  Compile-saving (separate -> compiled, input cost): {rep['compile_saved_pct']:.1f}%",
        f"  Route-saving   (always-FULL -> cascade):           {rep['route_saved_pct']:.1f}%",
        f"  Stacked (illustrative):                            {rep['stacked_saved_pct']:.1f}%",
        "",
        f"Route quality gate (>= {g['frac']:.2f} x FULL quality, cheaper, beats naive): "
        f"{'PASS' if g['passed'] else 'FAIL'}",
    ]
    return "\n".join(lines)


def _cmd_route(args: argparse.Namespace) -> int:
    from agentfold.bench.metrics import BUILTINS, load_dataset
    from agentfold.importers.langgraph import import_graph, load_graph
    from agentfold.llm.types import BudgetExceeded
    from agentfold.route.run import route_report

    try:
        prices = _load_prices(args.prices)
    except (OSError, json.JSONDecodeError, TypeError) as e:
        return _fail(f"could not load --prices table: {e}")
    try:
        workflow = import_graph(load_graph(args.spec))
    except (ModuleNotFoundError, ImportError, AttributeError, ValueError, TypeError) as e:
        return _fail(f"could not load graph {args.spec!r}: {e}")
    try:
        examples = load_dataset(args.dataset)
    except (OSError, ValueError) as e:
        return _fail(f"could not load --dataset: {e}")
    missing = [i for i, ex in enumerate(examples) if "question" not in ex]
    if missing:
        return _fail(f"examples at {missing[:5]} have no 'question' key "
                     '(each needs {"question", "answer", "kind"})')

    factory = _make_client_factory(args.provider, args.max_usd, prices)
    metric = BUILTINS[args.metric](args.reference_key)
    try:
        rep = route_report(
            workflow, examples, make_client=factory,
            cheap_model=args.cheap_model, full_model=args.full_model,
            compile_model=args.compile_model or args.full_model,
            metric=metric, default_model=args.compile_model or args.full_model, prices=prices,
        )
    except BudgetExceeded as e:
        return _fail(f"budget exceeded during route: {e}")
    except (ValueError, KeyError) as e:
        return _fail(f"route failed: {e}")

    print(json.dumps(rep, indent=2) if args.json else _render_route(rep, args.spec))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from agentfold import __version__

    parser = argparse.ArgumentParser(prog="agentfold", description=__doc__)
    parser.add_argument("--version", action="version", version=f"agentfold {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="analyze a LangGraph graph for compilability + cost")
    a.add_argument("spec", help="graph to analyze, as 'module.path:attr'")
    a.add_argument(
        "--trace-inputs",
        help="JSON list of inputs to trace, to resolve dynamic router targets",
    )
    a.add_argument(
        "--measurement",
        help="JSON file with measured {model, separate, compiled} usage for cost",
    )
    a.add_argument("--prices", help="JSON file overriding the price table")
    a.add_argument(
        "--route-dataset",
        help="JSONL of {question, answer, kind} — also audit routing headroom (CHEAP vs FULL)",
    )
    a.add_argument("--provider", choices=["fake", "anthropic"], default="fake",
                   help="provider for the optional routing survey")
    a.add_argument("--cheap-model", default="claude-haiku-5-5")
    a.add_argument("--full-model", default="claude-sonnet-5-5")
    a.add_argument("--max-usd", type=float, default=5.0, help="per-tier cap for the routing survey")
    a.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    a.set_defaults(func=_cmd_analyze)

    b = sub.add_parser("bench", help="benchmark separate vs compiled on a golden set")
    b.add_argument("spec", help="graph to benchmark, as 'module.path:attr'")
    b.add_argument("--dataset", required=True, help="golden set JSONL ({input, reference})")
    b.add_argument("--provider", choices=["fake", "anthropic"], default="fake")
    b.add_argument("--model", help="model id (else inferred from the graph)")
    b.add_argument("--default-model", default="", help="model for nodes that declare none")
    b.add_argument("--metric", choices=["exact", "contains", "none"], default="none")
    b.add_argument("--reference-key", default="reference", help="example key holding the reference")
    b.add_argument("--trials", type=int, default=1)
    b.add_argument("--max-quality-drop", type=float, default=0.05)
    b.add_argument("--max-usd", type=float, default=5.0, help="per-mode spend cap")
    b.add_argument("--prices", help="JSON file overriding the price table")
    b.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    b.set_defaults(func=_cmd_bench)

    r = sub.add_parser("route", help="report compile-saving AND route-saving on a QA set")
    r.add_argument("spec", help="graph to compile-bench, as 'module.path:attr'")
    r.add_argument("--dataset", required=True,
                   help="JSONL of {question, answer, kind} (kind: mc|numeric|text)")
    r.add_argument("--provider", choices=["fake", "anthropic"], default="fake")
    r.add_argument("--cheap-model", default="claude-haiku-5-5")
    r.add_argument("--full-model", default="claude-sonnet-5-5")
    r.add_argument("--compile-model", default="", help="model for the compile bench (else full)")
    r.add_argument("--metric", choices=["exact", "contains", "none"], default="none")
    r.add_argument("--reference-key", default="reference")
    r.add_argument("--max-usd", type=float, default=5.0, help="per-role spend cap")
    r.add_argument("--prices", help="JSON file overriding the price table")
    r.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    r.set_defaults(func=_cmd_route)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
