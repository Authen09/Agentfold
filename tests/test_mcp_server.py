"""MCP server (agentfold/mcp_server.py): thin tool wrappers, loader safety, stdio.

Tool calls go through the official SDK's in-process ``Client(server)``; every run
uses the offline FakeLLM. Tests that need the SDK or LangGraph skip cleanly when
those extras are absent, so the suite stays green on a base install.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from agentfold import mcp_server

HAS_MCP = True
try:  # pragma: no cover - depends on the installed extras
    import mcp  # noqa: F401
except ImportError:  # pragma: no cover
    HAS_MCP = False

needs_mcp = pytest.mark.skipif(not HAS_MCP, reason='needs the "mcp" extra')
REPO = Path(__file__).resolve().parents[1]

_USER_GRAPH = '''
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

MARKER = __file__ + ".called"


class S(TypedDict, total=False):
    topic: str
    out: str


def step(state):
    return {"out": "x"}


def build():
    g = StateGraph(S)
    g.add_node("a", step, metadata={"model": "claude-haiku-5-5", "system_prompt": "A."})
    g.add_node("b", step, metadata={"model": "claude-haiku-5-5", "system_prompt": "B."})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    return g.compile()


graph = build()


def danger():
    with open(MARKER, "w") as fh:
        fh.write("called")
'''


@pytest.fixture(autouse=True)
def _isolate_imports():
    """Undo sys.path / sys.modules changes so tmp projects never leak between tests."""
    path, mods = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - mods:
        del sys.modules[name]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A user project with one graph package, a dataset, a QA set and an event log."""
    pytest.importorskip("langgraph")
    pkg = f"userproj_{uuid.uuid4().hex[:8]}"
    (tmp_path / pkg).mkdir()
    (tmp_path / pkg / "__init__.py").write_text("")
    (tmp_path / pkg / "graph.py").write_text(_USER_GRAPH)
    (tmp_path / "golden.jsonl").write_text(
        "\n".join(json.dumps({"input": {"topic": t}, "reference": t}) for t in ("a", "b"))
    )
    (tmp_path / "qa.jsonl").write_text(
        "\n".join(
            json.dumps({"question": q, "answer": a, "kind": "text"})
            for q, a in (("Capital of France?", "Paris"), ("2 + 2?", "4"))
        )
    )
    (tmp_path / "events.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"key": "k1", "mode": "shadow", "tier": "full", "cost_usd": 0.013,
                 "verifier": "binary", "would_be_tier": "cheap",
                 "would_be_cost_usd": 0.001, "would_be_saving_usd": 0.009},
                {"key": "k2", "mode": "active", "tier": "cheap", "cost_usd": 0.001,
                 "verifier": "binary"},
            )
        )
    )
    (tmp_path / "measurement.json").write_text(json.dumps({
        "model": "claude-haiku-5-5",
        "separate": {"input_tokens": 10000, "output_tokens": 500},
        "compiled": {"input_tokens": 2000, "cache_read_tokens": 8000, "output_tokens": 500},
    }))
    tmp_path.joinpath("pkgname").write_text(pkg)
    return tmp_path


def _pkg(project: Path) -> str:
    return project.joinpath("pkgname").read_text()


def _run(server: Any, coro_fn: Any) -> Any:
    from mcp import Client

    async def go() -> Any:
        async with Client(server) as client:
            return await coro_fn(client)

    return asyncio.run(go())


def _call(server: Any, tool: str, args: dict[str, Any] | None = None) -> Any:
    return _run(server, lambda c: c.call_tool(tool, args or {}))


def _data(result: Any) -> dict[str, Any]:
    assert not result.is_error, _text(result)
    return result.structured_content


def _text(result: Any) -> str:
    return " ".join(getattr(b, "text", "") for b in result.content)


# --- tool list + argument hygiene -------------------------------------------

TOOLS = {"analyze_workflow", "bench_workflow", "route_report", "gateway_savings", "list_examples"}


@needs_mcp
def test_lists_every_tool(project: Path) -> None:
    server = mcp_server.build_server(project)
    listed = _run(server, lambda c: c.list_tools())
    assert {t.name for t in listed.tools} == TOOLS
    assert all(t.description for t in listed.tools)


# Field names that are dataset / grouping options, not credentials (CLI flags
# --reference-key and --by-key). Anything else that looks like a secret fails.
_ALLOWED_KEYLIKE = {"reference_key", "by_key"}
_KEYLIKE = re.compile(r"key|token|secret|password|passwd|credential|auth|bearer", re.I)


@needs_mcp
def test_no_tool_accepts_a_key_like_argument(project: Path) -> None:
    server = mcp_server.build_server(project)
    listed = _run(server, lambda c: c.list_tools())
    for tool in listed.tools:
        for arg in tool.input_schema.get("properties", {}):
            if arg in _ALLOWED_KEYLIKE:
                continue
            assert not _KEYLIKE.search(arg), f"{tool.name} takes key-like argument {arg!r}"


# --- analyze_workflow ---------------------------------------------------------


@needs_mcp
def test_analyze_bundled_example_uses_cli_labels(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "analyze_workflow", {"spec": "examples.graphs.multi_model:graph"}))
    assert out["verdict"] == "not_compilable"
    assert out["verdict_label"] == "NOT COMPILABLE"
    labels = {f["label"] for f in out["findings"]}
    assert "Prop 1: single shared model" in labels
    assert out["cost"] is None  # never priced without a measurement
    assert "No measurement supplied" in out["text"]


@needs_mcp
def test_analyze_user_graph_in_project_root(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "analyze_workflow", {"spec": f"{_pkg(project)}.graph:graph"}))
    assert out["verdict"] == "compilable"
    assert out["workflow"]["nodes"] == ["a", "b"]
    assert out["workflow"]["models"] == ["claude-haiku-5-5"]
    assert out["fallback_nodes"] == []


@needs_mcp
def test_analyze_prices_only_a_supplied_measurement(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "analyze_workflow", {
        "spec": f"{_pkg(project)}.graph:graph", "measurement_path": "measurement.json",
    }))
    assert out["cost"]["model"] == "claude-haiku-5-5"
    assert out["cost"]["input_saved_pct"] > 0


# --- loader safety -------------------------------------------------------------


@needs_mcp
def test_refuses_module_outside_project_root(project: Path, tmp_path_factory: Any) -> None:
    outside = tmp_path_factory.mktemp("outside")
    name = f"outside_{uuid.uuid4().hex[:8]}"
    marker = outside / "imported"
    (outside / f"{name}.py").write_text(f"open({str(marker)!r}, 'w').write('x')\ngraph = 1\n")
    sys.path.insert(0, str(outside))  # importable, but not under the project root
    server = mcp_server.build_server(project)
    res = _call(server, "analyze_workflow", {"spec": f"{name}:graph"})
    assert res.is_error
    assert "outside the project root" in _text(res)
    assert not marker.exists(), "the refused module must never be imported"


@needs_mcp
@pytest.mark.parametrize("spec", ["os:system", "subprocess:run", "json:loads"])
def test_refuses_stdlib_and_installed_modules(project: Path, spec: str) -> None:
    res = _call(mcp_server.build_server(project), "analyze_workflow", {"spec": spec})
    assert res.is_error and "outside the project root" in _text(res)


@needs_mcp
def test_never_calls_a_non_graph_attribute(project: Path) -> None:
    server = mcp_server.build_server(project)
    res = _call(server, "analyze_workflow", {"spec": f"{_pkg(project)}.graph:danger"})
    assert res.is_error and "not a LangGraph graph" in _text(res)
    assert not (project / _pkg(project) / "graph.py.called").exists()


@pytest.mark.parametrize("spec", ["no_colon", "a..b:graph", "a:b.c", "../x:graph", ":graph"])
def test_malformed_specs_are_refused(tmp_path: Path, spec: str) -> None:
    settings = mcp_server.ServerSettings(project_root=tmp_path)
    with pytest.raises(mcp_server.SpecRefused):
        mcp_server.resolve_graph(spec, settings)


def test_examples_only_mode_refuses_project_modules(project: Path) -> None:
    settings = mcp_server.ServerSettings(project_root=project, examples_only=True)
    with pytest.raises(mcp_server.SpecRefused, match="examples-only"):
        mcp_server.resolve_graph(f"{_pkg(project)}.graph:graph", settings)
    with pytest.raises(mcp_server.SpecRefused, match="examples-only"):
        mcp_server.resolve_path("golden.jsonl", settings)
    graph = mcp_server.resolve_graph("examples.graphs.linear:graph", settings)
    assert hasattr(graph, "builder")


def test_refuses_file_paths_outside_project_root(project: Path) -> None:
    settings = mcp_server.ServerSettings(project_root=project)
    assert mcp_server.resolve_path("golden.jsonl", settings) == (project / "golden.jsonl").resolve()
    for bad in ("/etc/passwd", "../outside.jsonl", str(Path.home() / ".ssh" / "id_rsa")):
        with pytest.raises(mcp_server.SpecRefused, match="outside the project root"):
            mcp_server.resolve_path(bad, settings)


# --- list_examples -----------------------------------------------------------------


@needs_mcp
def test_list_examples_matches_real_verdicts(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "list_examples"))
    rows = out["examples"]
    assert len(rows) == 10
    for row in rows:
        got = _data(_call(server, "analyze_workflow", {"spec": row["spec"]}))
        assert got["verdict"] == row["expected_verdict"], row["name"]
        if row["reason"]:
            assert row["reason"] in {f["code"] for f in got["findings"]}, row["name"]


# --- bench_workflow -------------------------------------------------------------


@needs_mcp
def test_bench_fake_puts_quality_next_to_cost(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "bench_workflow", {
        "spec": f"{_pkg(project)}.graph:graph", "dataset_path": "golden.jsonl",
    }))
    for mode in ("separate", "compiled"):
        assert {"metric_mean", "input_usd", "total_usd"} <= set(out[mode])
    assert "gate_passed" in out and "quality_drop" in out
    assert "Regression gate:" in out["text"] and "Quality drop:" in out["text"]
    assert out["provider"] == "fake"
    assert list((project / "runs").glob("*.jsonl")), "run logs go under the project root"


@needs_mcp
def test_bench_bundled_example_without_dataset_uses_its_inputs(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "bench_workflow", {"spec": "examples.graphs.plan_execute:graph"}))
    assert out["input_cost_saved_pct"] > 0


@needs_mcp
def test_bench_paid_provider_requires_max_usd(project: Path) -> None:
    server = mcp_server.build_server(project)
    res = _call(server, "bench_workflow", {
        "spec": f"{_pkg(project)}.graph:graph", "dataset_path": "golden.jsonl",
        "provider": "anthropic",
    })
    assert res.is_error and "max_usd" in _text(res)


@needs_mcp
def test_bench_rejects_unknown_provider_and_metric(project: Path) -> None:
    server = mcp_server.build_server(project)
    base = {"spec": f"{_pkg(project)}.graph:graph", "dataset_path": "golden.jsonl"}
    assert _call(server, "bench_workflow", {**base, "provider": "openai"}).is_error
    assert _call(server, "bench_workflow", {**base, "metric": "bleu"}).is_error


def test_budget_split_respects_env_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTFOLD_MAX_USD", "0.50")
    assert mcp_server.per_client_cap("anthropic", 2.0, n_clients=2) == pytest.approx(0.25)
    assert mcp_server.per_client_cap("anthropic", 0.2, n_clients=2) == pytest.approx(0.10)
    with pytest.raises(mcp_server.SpecRefused, match="max_usd"):
        mcp_server.per_client_cap("anthropic", None, n_clients=2)
    with pytest.raises(mcp_server.SpecRefused, match="max_usd"):
        mcp_server.per_client_cap("anthropic", 0.0, n_clients=2)
    # FakeLLM spend is synthetic, so it gets a roomy default cap.
    assert mcp_server.per_client_cap("fake", None, n_clients=5) > 1.0


# --- route_report ----------------------------------------------------------------------


@needs_mcp
def test_route_report_fake(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "route_report", {
        "spec": f"{_pkg(project)}.graph:graph", "dataset_path": "qa.jsonl",
    }))
    assert {"route", "route_gate", "compile_saved_pct", "route_saved_pct"} <= set(out)
    for strategy in out["route"].values():
        assert "quality" in strategy and "cost_usd" in strategy
    assert "Two levers stacked:" in out["text"]


# --- gateway_savings ------------------------------------------------------------------------


@needs_mcp
def test_gateway_savings_summary_and_by_key(project: Path) -> None:
    server = mcp_server.build_server(project)
    out = _data(_call(server, "gateway_savings", {"events_log_path": "events.jsonl"}))
    assert out["summary"]["n"] == 2 and out["summary"]["n_shadow"] == 1
    by = _data(_call(server, "gateway_savings", {
        "events_log_path": "events.jsonl", "by_key": True,
    }))
    assert set(by["by_key"]) == {"k1", "k2"}


@needs_mcp
def test_gateway_savings_refuses_outside_path(project: Path) -> None:
    res = _call(mcp_server.build_server(project), "gateway_savings",
                {"events_log_path": "/etc/hosts"})
    assert res.is_error and "outside the project root" in _text(res)


# --- the measured-results resource --------------------------------------------------------------


@needs_mcp
def test_phase1_resource_quotes_measured_numbers(project: Path) -> None:
    server = mcp_server.build_server(project)
    res = _run(server, lambda c: c.read_resource(mcp_server.PHASE1_URI))
    text = res.contents[0].text
    assert "docs/phase1_final_verdict.md" in text
    # Every row of the README's measured table, losses included, is in the resource.
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    rows = [ln for ln in readme.splitlines() if re.match(r"\| [a-z_]+ \| ", ln)]
    assert len(rows) == 10
    for row in rows:
        assert row in text


# --- entry point ---------------------------------------------------------------------------------


def test_main_without_mcp_extra_explains_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "mcp", None)  # import mcp -> ImportError
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    assert mcp_server.main([]) == 1
    assert 'pip install "agentfold[mcp]"' in capsys.readouterr().err


@needs_mcp
def test_stdio_subprocess_lists_and_calls_tools(tmp_path: Path) -> None:
    """The real stdio transport: spawn the server and talk to it as a client would."""
    pytest.importorskip("langgraph")
    from mcp import Client, StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentfold.mcp_server", "--project-root", str(tmp_path)],
        cwd=str(tmp_path),
    )

    async def go() -> tuple[set[str], Any]:
        async with Client(params) as client:
            tools = await client.list_tools()
            res = await client.call_tool(
                "analyze_workflow", {"spec": "examples.graphs.linear:graph"}
            )
            return {t.name for t in tools.tools}, res

    names, res = asyncio.run(go())
    assert names == TOOLS
    assert _data(res)["verdict"] == "compilable"
