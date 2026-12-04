"""MCP server (agentfold/mcp_server.py): thin tool wrappers, loader safety, stdio.

Tool calls go through the official SDK's in-process ``Client(server)``; every run
uses the offline FakeLLM. Tests that need the SDK or LangGraph skip cleanly when
those extras are absent, so the suite stays green on a base install.
"""

from __future__ import annotations

import asyncio
import importlib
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


def test_run_cap_respects_env_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTFOLD_MAX_USD", "0.50")
    assert mcp_server.run_cap("anthropic", 2.0) == pytest.approx(0.50)
    assert mcp_server.run_cap("anthropic", 0.2) == pytest.approx(0.20)
    with pytest.raises(mcp_server.SpecRefused, match="max_usd"):
        mcp_server.run_cap("anthropic", None)
    with pytest.raises(mcp_server.SpecRefused, match="max_usd"):
        mcp_server.run_cap("anthropic", 0.0)
    with pytest.raises(mcp_server.SpecRefused, match="provider"):
        mcp_server.run_cap("openai", 1.0)
    # FakeLLM spend is synthetic, so it gets a roomy default cap.
    assert mcp_server.run_cap("fake", None) > 1.0


def test_spend_pool_is_shared_across_clients(tmp_path: Path) -> None:
    """One run's clients draw on one cap: once client A spends it, client B may not
    start a call, even though B itself has spent nothing."""
    from agentfold.llm.fake import FakeLLM
    from agentfold.llm.types import BudgetExceeded

    pool = mcp_server.SpendPool(1e-9)
    a = mcp_server.PooledClient(FakeLLM(), pool, log_path=tmp_path / "a.jsonl")
    b = mcp_server.PooledClient(FakeLLM(), pool, log_path=tmp_path / "b.jsonl")
    msg = [{"role": "user", "content": "hello"}]
    with pytest.raises(BudgetExceeded):  # the first call completes, then trips the pool
        a.call(model="claude-haiku-5-5", messages=msg)
    assert pool.spent_usd > 0 and a.n_calls == 1
    with pytest.raises(BudgetExceeded):
        b.call(model="claude-haiku-5-5", messages=msg)
    assert b.n_calls == 0, "a spent pool must stop the next call before it starts"


def test_spend_pool_lets_one_client_use_the_whole_budget(tmp_path: Path) -> None:
    """The fix for the even split: an expensive client may use most of the total."""
    from agentfold.llm.fake import FakeLLM
    from agentfold.llm.types import BudgetExceeded

    total = 0.01
    pool = mcp_server.SpendPool(total)
    clients = [mcp_server.PooledClient(FakeLLM(), pool, log_path=tmp_path / f"{i}.jsonl")
               for i in range(5)]
    msg = [{"role": "user", "content": "x " * 2000}]
    with pytest.raises(BudgetExceeded):
        for _ in range(10_000):  # one expensive client keeps calling until the pool is spent
            clients[1].call(model="claude-sonnet-5-5", messages=msg)
    assert clients[1].spent_usd > total * 0.9, "one client could use (almost) the whole total"
    assert all(c.n_calls == 0 for i, c in enumerate(clients) if i != 1)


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


# --- Phase 1.1: worker isolation, tracing, --allow, annotations -----------------


def _write_module(project: Path, name: str, src: str) -> str:
    (project / f"{name}.py").write_text(src)
    return name


@needs_mcp
def test_sys_exit_in_user_module_does_not_kill_server(project: Path) -> None:
    exiter = _write_module(project, f"exiter_{uuid.uuid4().hex[:6]}", "import sys\nsys.exit(3)\n")
    server = mcp_server.build_server(project)

    async def go(c: Any) -> tuple[Any, Any]:
        first = await c.call_tool("analyze_workflow", {"spec": f"{exiter}:graph"})
        second = await c.call_tool("list_examples", {})
        return first, second

    first, second = _run(server, go)
    assert first.is_error and "sys.exit(3)" in _text(first)
    assert not second.is_error, "the server keeps answering after the user's sys.exit"


@needs_mcp
def test_hard_exit_in_user_module_is_reported(project: Path) -> None:
    hard = _write_module(project, f"hard_{uuid.uuid4().hex[:6]}", "import os\nos._exit(7)\n")
    res = _call(mcp_server.build_server(project), "analyze_workflow", {"spec": f"{hard}:graph"})
    assert res.is_error and "exited with code 7" in _text(res)


@needs_mcp
def test_user_exception_reason_reaches_the_client(project: Path) -> None:
    raiser = _write_module(project, f"raiser_{uuid.uuid4().hex[:6]}",
                           "raise RuntimeError('boom from user code')\n")
    res = _call(mcp_server.build_server(project), "analyze_workflow",
                {"spec": f"{raiser}:graph"})
    assert res.is_error and "RuntimeError: boom from user code" in _text(res)


@needs_mcp
def test_hanging_user_module_times_out(project: Path) -> None:
    import time

    hang = _write_module(project, f"hang_{uuid.uuid4().hex[:6]}",
                         "import time\ntime.sleep(60)\n")
    server = mcp_server.build_server(project, timeout_s=2)
    t0 = time.monotonic()
    res = _call(server, "analyze_workflow", {"spec": f"{hang}:graph"})
    assert res.is_error and "timed out after 2s" in _text(res)
    assert time.monotonic() - t0 < 20


@needs_mcp
def test_prints_in_user_code_do_not_corrupt_results(project: Path) -> None:
    graph_py = project / _pkg(project) / "graph.py"
    graph_py.write_text("print('noise on stdout')\n" + graph_py.read_text())
    out = _data(_call(mcp_server.build_server(project), "analyze_workflow",
                      {"spec": f"{_pkg(project)}.graph:graph"}))
    assert out["verdict"] == "compilable"


@needs_mcp
def test_edits_are_seen_without_restarting(project: Path) -> None:
    server = mcp_server.build_server(project)
    spec = f"{_pkg(project)}.graph:graph"
    graph_py = project / _pkg(project) / "graph.py"

    async def go(c: Any) -> tuple[Any, Any]:
        before = await c.call_tool("analyze_workflow", {"spec": spec})
        graph_py.write_text(graph_py.read_text().replace(
            'g.add_edge("b", END)',
            'g.add_node("c", step, metadata={"model": "claude-haiku-5-5"})\n'
            '    g.add_edge("b", "c")\n    g.add_edge("c", END)',
        ))
        after = await c.call_tool("analyze_workflow", {"spec": spec})
        return before, after

    before, after = _run(server, go)
    assert _data(before)["workflow"]["nodes"] == ["a", "b"]
    assert _data(after)["workflow"]["nodes"] == ["a", "b", "c"]


@needs_mcp
def test_server_process_never_imports_user_graphs(project: Path) -> None:
    pkg = _pkg(project)
    _data(_call(mcp_server.build_server(project), "analyze_workflow",
                {"spec": f"{pkg}.graph:graph"}))
    assert not any(m == pkg or m.startswith(pkg + ".") for m in sys.modules)
    assert str(project) not in sys.path


@needs_mcp
def test_trace_inputs_needs_allow_trace_for_own_graphs(project: Path) -> None:
    spec = f"{_pkg(project)}.graph:graph"
    args = {"spec": spec, "trace_inputs": [{"topic": "x"}]}
    res = _call(mcp_server.build_server(project), "analyze_workflow", args)
    assert res.is_error and "--allow-trace" in _text(res)
    ok = _data(_call(mcp_server.build_server(project, allow_trace=True),
                     "analyze_workflow", args))
    assert ok["verdict"] == "compilable"
    # The bundled examples are ours, so tracing them needs no flag.
    bundled = _data(_call(mcp_server.build_server(project), "analyze_workflow", {
        "spec": "examples.graphs.dynamic_router:graph", "trace_inputs": [{"n": 0}, {"n": 1}],
    }))
    assert bundled["verdict"] in {"compilable", "partial"}


@needs_mcp
def test_allow_list_narrows_project_modules(project: Path) -> None:
    pkg = _pkg(project)
    spec = f"{pkg}.graph:graph"
    res = _call(mcp_server.build_server(project, allow=["somethingelse"]),
                "analyze_workflow", {"spec": spec})
    assert res.is_error and "--allow list" in _text(res)
    ok = _call(mcp_server.build_server(project, allow=[pkg]), "analyze_workflow", {"spec": spec})
    assert _data(ok)["verdict"] == "compilable"
    # Bundled examples stay reachable under an --allow list.
    assert not _call(mcp_server.build_server(project, allow=[pkg]), "analyze_workflow",
                     {"spec": "examples.graphs.linear:graph"}).is_error


def test_allow_list_rejects_malformed_prefix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--allow"):
        mcp_server.ServerSettings(project_root=tmp_path, allow=("../evil",))


@needs_mcp
def test_tools_that_load_graphs_are_not_marked_read_only(project: Path) -> None:
    listed = _run(mcp_server.build_server(project), lambda c: c.list_tools())
    hints = {t.name: t.annotations.read_only_hint for t in listed.tools}
    assert hints == {
        "analyze_workflow": False, "bench_workflow": False, "route_report": False,
        "gateway_savings": True, "list_examples": True,
    }


def test_symlink_out_of_project_root_is_refused(project: Path, tmp_path_factory: Any) -> None:
    outside = tmp_path_factory.mktemp("outside_target")
    (outside / "target.py").write_text("graph = 1\n")
    (outside / "data.jsonl").write_text('{"input": 1}\n')
    try:
        (project / "linked.py").symlink_to(outside / "target.py")
        (project / "linked.jsonl").symlink_to(outside / "data.jsonl")
    except OSError:  # pragma: no cover - Windows without symlink rights
        pytest.skip("this platform does not allow creating symlinks")
    settings = mcp_server.ServerSettings(project_root=project)
    with pytest.raises(mcp_server.SpecRefused, match="outside the project root"):
        mcp_server.classify_spec("linked:graph", settings)
    with pytest.raises(mcp_server.SpecRefused, match="outside the project root"):
        mcp_server.resolve_path("linked.jsonl", settings)


def test_module_already_imported_from_elsewhere_is_refused(
    project: Path, tmp_path_factory: Any
) -> None:
    """If a same-named module was already imported from outside the root, importing
    the spec would silently return that one, so the worker-side check refuses."""
    name = f"twin_{uuid.uuid4().hex[:6]}"
    outside = tmp_path_factory.mktemp("twin")
    (outside / f"{name}.py").write_text("graph = 1\n")
    (project / f"{name}.py").write_text("graph = 2\n")
    sys.path.insert(0, str(outside))
    importlib.import_module(name)
    with pytest.raises(mcp_server.SpecRefused, match="outside the project root"):
        mcp_server._check_project_module(name, project.resolve())


@needs_mcp
def test_measurement_missing_compiled_is_explained(project: Path) -> None:
    (project / "bad_measure.json").write_text(json.dumps({"separate": {}}))
    res = _call(mcp_server.build_server(project), "analyze_workflow", {
        "spec": "examples.graphs.linear:graph", "measurement_path": "bad_measure.json",
    })
    assert res.is_error and "'compiled'" in _text(res)


@needs_mcp
def test_paid_provider_without_key_is_refused_before_any_call(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = _call(mcp_server.build_server(project), "bench_workflow", {
        "spec": "examples.graphs.linear:graph", "provider": "anthropic", "max_usd": 0.01,
    })
    assert res.is_error and "ANTHROPIC_API_KEY is not set" in _text(res)


@needs_mcp
def test_route_spend_stays_inside_the_run_cap(project: Path) -> None:
    out = _data(_call(mcp_server.build_server(project), "route_report", {
        "spec": f"{_pkg(project)}.graph:graph", "dataset_path": "qa.jsonl", "max_usd": 50.0,
    }))
    assert out["max_usd_total"] == 50.0
    assert 0 < out["spent_usd"] <= 50.0


@needs_mcp
def test_runs_dir_flag_moves_the_run_logs(project: Path, tmp_path_factory: Any) -> None:
    runs = tmp_path_factory.mktemp("runs_elsewhere")
    server = mcp_server.build_server(project, runs_dir=runs)
    _data(_call(server, "bench_workflow", {"spec": "examples.graphs.linear:graph"}))
    assert list(runs.glob("mcp-*.jsonl"))
    assert not (project / "runs").exists()


# --- stopping runaway work (timeouts, child processes, both kill paths) ----------

_SPAWNS_CHILD = """
import subprocess, sys, time
HEARTBEAT = {hb!r}
subprocess.Popen([sys.executable, "-c",
    "import time\\nwhile True:\\n    open(%r, 'w').write(str(time.time()))\\n    time.sleep(0.1)"
    % HEARTBEAT])
time.sleep(60)
"""


def _heartbeat_stopped(hb: Path) -> bool:
    import time

    time.sleep(1.0)  # let any surviving child write once more
    first = hb.read_text() if hb.exists() else ""
    time.sleep(1.0)
    return (hb.read_text() if hb.exists() else "") == first


@needs_mcp
def test_timeout_also_stops_processes_the_graph_started(project: Path) -> None:
    hb = project / "heartbeat.txt"
    src = _SPAWNS_CHILD.format(hb=str(hb))
    mod = _write_module(project, f"spawner_{uuid.uuid4().hex[:6]}", src)
    res = _call(mcp_server.build_server(project, timeout_s=4), "analyze_workflow",
                {"spec": f"{mod}:graph"})
    assert res.is_error and "timed out" in _text(res)
    assert hb.exists(), "the child process should have started before the timeout"
    assert _heartbeat_stopped(hb), "a child of the timed-out worker is still running"


@needs_mcp
def test_non_posix_kill_path_still_stops_a_hung_worker(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forces the Windows branch (taskkill, then proc.kill). On POSIX taskkill is
    missing, so this covers the fallback; the Windows CI job covers taskkill itself."""
    import time

    monkeypatch.setattr(mcp_server, "_POSIX", False)
    hang = _write_module(project, f"hang_{uuid.uuid4().hex[:6]}", "import time\ntime.sleep(60)\n")
    t0 = time.monotonic()
    res = _call(mcp_server.build_server(project, timeout_s=2), "analyze_workflow",
                {"spec": f"{hang}:graph"})
    assert res.is_error and "timed out after 2s" in _text(res)
    assert time.monotonic() - t0 < 20


@needs_mcp
def test_runaway_dataset_is_stopped_by_the_timeout(project: Path) -> None:
    """There is no dataset-size cap; the per-call timeout is what bounds a huge run."""
    import time

    big = project / "huge.jsonl"
    line = json.dumps({"input": {"topic": "t"}, "reference": "t"})
    big.write_text("\n".join([line] * 200_000))
    t0 = time.monotonic()
    res = _call(mcp_server.build_server(project, timeout_s=3), "bench_workflow", {
        "spec": f"{_pkg(project)}.graph:graph", "dataset_path": "huge.jsonl",
    })
    assert res.is_error and "timed out after 3s" in _text(res)
    assert time.monotonic() - t0 < 25


# --- Phase 2: streamable-http is examples-only --------------------------------------

EXAMPLE_TOOLS = {"analyze_workflow", "bench_workflow", "list_examples"}


@needs_mcp
def test_examples_only_server_exposes_only_example_tools(project: Path) -> None:
    server = mcp_server.build_server(project, examples_only=True)
    listed = _run(server, lambda c: c.list_tools())
    # route_report and gateway_savings only work on files, which this mode refuses.
    assert {t.name for t in listed.tools} == EXAMPLE_TOOLS


@needs_mcp
def test_examples_only_refuses_project_graph_even_when_present(project: Path) -> None:
    server = mcp_server.build_server(project, examples_only=True)
    res = _call(server, "analyze_workflow", {"spec": f"{_pkg(project)}.graph:graph"})
    assert res.is_error and "examples-only" in _text(res)
    assert not any(m.startswith(_pkg(project)) for m in sys.modules)


@needs_mcp
def test_examples_only_refuses_files_and_paid_providers(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")  # must never be used here
    server = mcp_server.build_server(project, examples_only=True)
    spec = "examples.graphs.linear:graph"
    res = _call(server, "bench_workflow", {"spec": spec, "dataset_path": "golden.jsonl"})
    assert res.is_error and "examples-only" in _text(res)
    res = _call(server, "analyze_workflow", {"spec": spec, "measurement_path": "measurement.json"})
    assert res.is_error and "examples-only" in _text(res)
    res = _call(server, "bench_workflow", {"spec": spec, "provider": "anthropic", "max_usd": 1.0})
    assert res.is_error and "provider must be 'fake'" in _text(res)


@needs_mcp
def test_examples_only_runs_bundled_examples_offline(project: Path) -> None:
    server = mcp_server.build_server(project, examples_only=True)
    out = _data(_call(server, "analyze_workflow", {
        "spec": "examples.graphs.dynamic_router:graph", "trace_inputs": [{"n": 0}],
    }))
    assert out["verdict"] in {"compilable", "partial"}
    bench = _data(_call(server, "bench_workflow", {"spec": "examples.graphs.linear:graph"}))
    assert bench["provider"] == "fake"


@pytest.mark.parametrize("extra", [
    ["--allow", "mypkg"], ["--allow-trace"], ["--project-root", "."],
])
def test_http_transport_rejects_project_options(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        mcp_server.main(["--transport", "streamable-http", *extra])
    assert exc.value.code == 2
    assert "serves the bundled examples only" in capsys.readouterr().err


@needs_mcp
def test_streamable_http_server_is_examples_only(project: Path) -> None:
    """A real HTTP server process: lists the example tools, serves a bundled example,
    and refuses the project graph sitting in its working directory."""
    import socket
    import subprocess
    import time

    from mcp import Client

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "agentfold.mcp_server", "--transport", "streamable-http",
         "--port", str(port)],
        cwd=str(project), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/mcp"

    async def go() -> tuple[set[str], Any, Any]:
        async with Client(url) as client:
            tools = await client.list_tools()
            ok = await client.call_tool("analyze_workflow",
                                        {"spec": "examples.graphs.linear:graph"})
            refused = await client.call_tool("analyze_workflow",
                                             {"spec": f"{_pkg(project)}.graph:graph"})
            return {t.name for t in tools.tools}, ok, refused

    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                names, ok, refused = asyncio.run(go())
                break
            except Exception:
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise
                time.sleep(0.5)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert names == EXAMPLE_TOOLS
    assert _data(ok)["verdict"] == "compilable"
    assert refused.is_error and "examples-only" in _text(refused)


@needs_mcp
def test_readme_mcp_section_matches_the_server(project: Path) -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Use agentfold from any MCP client", 1)[1].split("\n## How", 1)[0]
    # Every flag the section mentions exists on agentfold-mcp.
    known = {opt for a in mcp_server.build_parser()._actions for opt in a.option_strings}
    mcp_flags = {"--project-root", "--allow", "--allow-trace", "--timeout", "--runs-dir",
                 "--transport", "--host", "--port"}
    mentioned = set(re.findall(r"--[a-z][a-z-]+", section)) & (mcp_flags | known)
    assert mentioned <= known, mentioned - known
    assert {"--allow", "--allow-trace", "--timeout", "--transport"} <= mentioned
    # The tool table lists exactly the stdio server's tools.
    table = set(re.findall(r"^\| `([a-z_]+)` \|", section, re.M))
    listed = _run(mcp_server.build_server(project), lambda c: c.list_tools())
    assert table == {t.name for t in listed.tools}
    assert mcp_server.PHASE1_URI in section


# --- cancellation: a call that ends early must stop its worker -----------------------

_SLOW_GRAPH = """
import time
HB = {hb!r}
for _ in range(600):
    with open(HB, "w") as fh:
        fh.write(str(time.time()))
    time.sleep(0.1)
"""


def _slow_module(project: Path) -> tuple[str, Path]:
    hb = project / f"hb_{uuid.uuid4().hex[:6]}.txt"
    name = _write_module(project, f"slow_{uuid.uuid4().hex[:6]}", _SLOW_GRAPH.format(hb=str(hb)))
    return name, hb


async def _wait_for_heartbeat(hb: Path, seconds: float = 20.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not hb.exists():
        assert time.monotonic() < deadline, "the worker never started"
        await asyncio.sleep(0.1)


@needs_mcp
def test_cancelling_a_call_stops_the_worker(project: Path) -> None:
    mod, hb = _slow_module(project)
    server = mcp_server.build_server(project, timeout_s=60)

    async def go(c: Any) -> Any:
        call = asyncio.ensure_future(c.call_tool("analyze_workflow", {"spec": f"{mod}:graph"}))
        await _wait_for_heartbeat(hb)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await asyncio.sleep(0.5)
        return await c.call_tool("list_examples", {})

    after = _run(server, go)
    assert not after.is_error, "the server keeps answering after a cancelled call"
    assert _heartbeat_stopped(hb), "the cancelled call's worker is still running"


@needs_mcp
def test_closing_the_session_stops_the_worker(project: Path) -> None:
    mod, hb = _slow_module(project)
    server = mcp_server.build_server(project, timeout_s=60)

    async def go(c: Any) -> None:
        asyncio.ensure_future(c.call_tool("analyze_workflow", {"spec": f"{mod}:graph"}))
        await _wait_for_heartbeat(hb)
        # Leaving the Client context closes the session with the call still running.

    _run(server, go)
    assert _heartbeat_stopped(hb), "a worker outlived its session"


@needs_mcp
def test_stdio_client_timeout_stops_the_worker(project: Path) -> None:
    """The exact case from the review: a real stdio client gives up on a slow call."""
    from mcp import Client, StdioServerParameters

    mod, hb = _slow_module(project)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentfold.mcp_server", "--project-root", str(project), "--timeout", "60"],
        cwd=str(project),
    )

    async def go() -> Any:
        async with Client(params) as c:
            with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error
                await c.call_tool("analyze_workflow", {"spec": f"{mod}:graph"},
                                  read_timeout_seconds=4)
            await asyncio.sleep(0.5)
            stopped = await asyncio.to_thread(_heartbeat_stopped, hb)
            return stopped, await c.call_tool("list_examples", {})

    stopped, after = asyncio.run(go())
    assert not after.is_error
    assert stopped, "the worker kept running after the client timed out"


# --- --print-config: ready-to-paste client configs for THIS environment ---------------

JSON_CLIENTS = ["claude-desktop", "cursor", "vscode", "devin", "generic"]


def _printed(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[str, str]:
    assert mcp_server.main(argv) == 0
    captured = capsys.readouterr()
    return captured.out, captured.err


@pytest.mark.parametrize("client", JSON_CLIENTS)
def test_print_config_json_clients(
    client: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, err = _printed(capsys, ["--print-config", client, "--project-root", str(tmp_path)])
    entry = json.loads(out)["mcpServers"]["agentfold"]
    assert Path(entry["command"]).is_absolute() and Path(entry["command"]).exists()
    args = entry["args"]
    assert args[args.index("--project-root") + 1] == str(tmp_path.resolve())
    if client == "vscode":
        assert entry["type"] == "stdio"
    assert "ANTHROPIC_API_KEY" in err  # how to give paid runs a key, on stderr only
    assert "ANTHROPIC_API_KEY" not in out


def _split_command(line: str, windows: bool) -> list[str]:
    """Split a printed command the way that platform's shell would. On Windows the
    command comes from subprocess.list2cmdline, whose backslash paths POSIX-mode
    shlex would mangle (it treats \\ as an escape)."""
    import shlex

    if not windows:
        return shlex.split(line)
    return [w[1:-1] if len(w) >= 2 and w[0] == w[-1] == '"' else w
            for w in shlex.split(line, posix=False)]


def test_windows_command_split_round_trips() -> None:
    """Runs on every OS: the Windows branch recovers backslash paths with spaces."""
    import subprocess

    words = ["claude", "mcp", "add", "--transport", "stdio", "agentfold", "--",
             r"C:\hostedtoolcache\windows\Python\3.12.10\x64\python.exe", "-m",
             "agentfold.mcp_server", "--project-root", r"C:\Users\RUNNER~1\Temp\my project"]
    assert _split_command(subprocess.list2cmdline(words), windows=True) == words


def test_print_config_claude_code_is_a_runnable_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os

    out, _ = _printed(capsys, ["--print-config", "claude-code", "--project-root", str(tmp_path)])
    words = _split_command(out.strip(), windows=os.name == "nt")
    assert words[:6] == ["claude", "mcp", "add", "--transport", "stdio", "agentfold"]
    assert words[6] == "--"
    assert Path(words[7]).exists()
    assert words[words.index("--project-root") + 1] == str(tmp_path.resolve())


def test_print_config_carries_the_safety_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "logs"
    out, _ = _printed(capsys, [
        "--print-config", "generic", "--project-root", str(tmp_path), "--allow", "myapp.graphs",
        "--allow-trace", "--timeout", "120", "--runs-dir", str(runs),
    ])
    args = json.loads(out)["mcpServers"]["agentfold"]["args"]
    assert args[args.index("--allow") + 1] == "myapp.graphs"
    assert "--allow-trace" in args
    assert args[args.index("--timeout") + 1] == "120"
    assert args[args.index("--runs-dir") + 1] == str(runs.resolve())


def test_print_config_refuses_http_transport(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        mcp_server.main(["--print-config", "cursor", "--transport", "streamable-http"])
    assert exc.value.code == 2
    assert "--print-config writes configs for the stdio transport" in capsys.readouterr().err


@needs_mcp
def test_printed_config_actually_starts_a_working_server(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Launch the server exactly as the printed config says, like a client would."""
    from mcp import Client, StdioServerParameters

    out, _ = _printed(capsys, ["--print-config", "generic", "--project-root", str(project)])
    entry = json.loads(out)["mcpServers"]["agentfold"]
    params = StdioServerParameters(command=entry["command"], args=entry["args"])

    async def go() -> tuple[set[str], Any]:
        async with Client(params) as client:
            tools = await client.list_tools()
            res = await client.call_tool("analyze_workflow",
                                         {"spec": f"{_pkg(project)}.graph:graph"})
            return {t.name for t in tools.tools}, res

    names, res = asyncio.run(go())
    assert names == TOOLS
    assert _data(res)["verdict"] == "compilable"


def test_budget_stop_message_shows_the_exact_cap() -> None:
    from agentfold.llm.types import BudgetExceeded

    msg = mcp_server.budget_message("bench_workflow", BudgetExceeded(0.000264, 0.00001, "x"))
    assert msg.startswith("budget exceeded during bench_workflow")
    assert "max_usd cap of $0.00001" in msg and "$0.000264" in msg
    assert "$0.00 " not in msg  # the old, rounded-away cap


@needs_mcp
def test_tiny_cap_on_fake_provider_reports_the_cap(project: Path) -> None:
    res = _call(mcp_server.build_server(project), "bench_workflow", {
        "spec": "examples.graphs.plan_execute:graph", "max_usd": 0.000000001,
    })
    assert res.is_error and "max_usd cap of $0.000000001" in _text(res)
