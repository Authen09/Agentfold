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
from typing import Any

from agentfold._report import (
    _models_in,
    _render_bench,
    _render_route,
    _render_text,
    _report_to_dict,
    _resolve_model,
    _usage_from,
)
from agentfold.analyze import (
    COMPILABLE,
    NOT_COMPILABLE,
    PARTIAL,
    estimate_cost,
)
from agentfold.llm.pricing import PRICES, ModelPrice


def _load_prices(path: str | None) -> dict[str, ModelPrice]:
    if not path:
        return PRICES
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {m: ModelPrice(**vals) for m, vals in raw.items()}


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
