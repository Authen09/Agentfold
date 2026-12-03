"""LIVE: paid runs through the real MCP server over stdio (costs a few cents).

Skipped unless ``pytest --live`` AND ANTHROPIC_API_KEY is available (loaded from
.env, never printed). Each test starts ``python -m agentfold.mcp_server`` as a
subprocess, the way an MCP client would, and passes the key in the server's
``env`` (MCP stdio clients only forward a few "safe" variables by default).

What these check, against real Anthropic calls:
* a paid bench on a bundled example (in-process in the server),
* a paid bench on a project graph (inside the worker subprocess),
* a paid route_report, whose 5 clients share one spend pool,
* a tiny max_usd stops the run, overshooting by at most one call,
* the reported spent_usd matches the run log the budgeted client wrote.

Total spend is a few cents; AGENTFOLD_MAX_USD=0.50 is a backstop on top of each
test's own max_usd.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
pytest.importorskip("anthropic")
pytest.importorskip("langgraph")

from agentfold.gateway._env import load_dotenv  # noqa: E402

load_dotenv()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"),
                       reason="ANTHROPIC_API_KEY not set"),
]

_GRAPH = '''
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class S(TypedDict, total=False):
    topic: str
    out: str


def step(state):
    return {"out": "x"}


def build():
    g = StateGraph(S)
    g.add_node("outline", step, metadata={"model": "claude-haiku-5-5",
                                          "system_prompt": "Outline it in 3 bullets."})
    g.add_node("draft", step, metadata={"model": "claude-haiku-5-5",
                                        "system_prompt": "Write two sentences."})
    g.add_edge(START, "outline")
    g.add_edge("outline", "draft")
    g.add_edge("draft", END)
    return g.compile()


graph = build()
'''


def _logged_spend(runs: Path) -> tuple[float, int]:
    total, rows = 0.0, 0
    for f in runs.glob("mcp-*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                total += float(json.loads(line)["cost_usd"])
                rows += 1
    return total, rows


def _call(project: Path, runs: Path, tool: str, args: dict[str, Any]) -> Any:
    from mcp import Client, StdioServerParameters

    env = {k: v for k, v in os.environ.items()}
    env["AGENTFOLD_MAX_USD"] = "0.50"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentfold.mcp_server", "--project-root", str(project),
              "--runs-dir", str(runs), "--timeout", "300"],
        cwd=str(project), env=env,
    )

    async def go() -> Any:
        async with Client(params) as client:
            return await client.call_tool(tool, args)

    return asyncio.run(go())


def _text(res: Any) -> str:
    return " ".join(getattr(b, "text", "") for b in res.content)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "livegraph.py").write_text(_GRAPH)
    (tmp_path / "golden.jsonl").write_text("\n".join(
        json.dumps({"input": {"topic": t}, "reference": ""}) for t in ("otters", "tides")
    ))
    (tmp_path / "qa.jsonl").write_text("\n".join(json.dumps(r) for r in (
        {"question": "What is the capital of France?", "answer": "Paris", "kind": "text"},
        {"question": "What is 12 * 12?", "answer": "144", "kind": "numeric"},
    )))
    return tmp_path


def test_live_bench_bundled_example(project: Path, tmp_path_factory: Any) -> None:
    runs = tmp_path_factory.mktemp("runs")
    res = _call(project, runs, "bench_workflow", {
        "spec": "examples.graphs.linear:graph", "provider": "anthropic", "max_usd": 0.10,
    })
    assert not res.is_error, _text(res)
    out = res.structured_content
    logged, rows = _logged_spend(runs)
    print(f"\nbundled bench: spent ${out['spent_usd']:.6f} of ${out['max_usd_total']}, "
          f"{rows} calls logged (${logged:.6f}); input-cost saved "
          f"{out['input_cost_saved_pct']:.1f}%, quality drop {out['quality_drop']:+.3f}")
    assert out["provider"] == "anthropic" and out["max_usd_total"] == 0.10
    assert 0 < out["spent_usd"] <= 0.10
    assert rows == out["separate"]["n_calls"] + out["compiled"]["n_calls"]
    assert out["spent_usd"] == pytest.approx(logged, abs=1e-6)


def test_live_bench_project_graph_in_worker(project: Path, tmp_path_factory: Any) -> None:
    runs = tmp_path_factory.mktemp("runs")
    res = _call(project, runs, "bench_workflow", {
        "spec": "livegraph:graph", "dataset_path": "golden.jsonl",
        "provider": "anthropic", "max_usd": 0.10,
    })
    assert not res.is_error, _text(res)
    out = res.structured_content
    logged, rows = _logged_spend(runs)
    print(f"\nworker bench: spent ${out['spent_usd']:.6f}, {rows} calls logged "
          f"(${logged:.6f}); input-cost saved {out['input_cost_saved_pct']:.1f}%")
    assert 0 < out["spent_usd"] <= 0.10
    assert out["spent_usd"] == pytest.approx(logged, abs=1e-6)


def test_live_route_report_shares_one_pool(project: Path, tmp_path_factory: Any) -> None:
    runs = tmp_path_factory.mktemp("runs")
    res = _call(project, runs, "route_report", {
        "spec": "livegraph:graph", "dataset_path": "qa.jsonl",
        "provider": "anthropic", "max_usd": 0.15,
    })
    assert not res.is_error, _text(res)
    out = res.structured_content
    logged, rows = _logged_spend(runs)
    print(f"\nroute: spent ${out['spent_usd']:.6f} of ${out['max_usd_total']}, "
          f"{rows} calls logged (${logged:.6f}); route-saving {out['route_saved_pct']}%, "
          f"compile-saving {out['compile_saved_pct']}%")
    assert 0 < out["spent_usd"] <= 0.15
    assert out["spent_usd"] == pytest.approx(logged, abs=1e-6)


def test_live_tiny_cap_stops_the_run(project: Path, tmp_path_factory: Any) -> None:
    runs = tmp_path_factory.mktemp("runs")
    cap = 0.00001
    res = _call(project, runs, "bench_workflow", {
        "spec": "examples.graphs.plan_execute:graph", "provider": "anthropic", "max_usd": cap,
    })
    logged, rows = _logged_spend(runs)
    print(f"\ntiny cap: error={res.is_error}; {rows} call(s) logged, ${logged:.6f}; "
          f"message: {_text(res)[:160]}")
    assert res.is_error and "budget exceeded" in _text(res)
    # The pool stops the run at the first call that crosses it: at most one call.
    assert rows == 1
    assert logged > cap
