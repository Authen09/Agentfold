"""The Hugging Face Space (space/app.py): examples-only, offline, key-safe.

The logic tests need only agentfold + LangGraph. The UI/MCP tests need
``gradio[mcp]``, which pins ``mcp<2`` and so can't share the dev environment with
agentfold's own MCP server; they skip here and run in CI's ``space`` job, which
installs the Space's requirements.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")

REPO = Path(__file__).resolve().parents[1]
SPACE = REPO / "space"


@pytest.fixture(scope="module")
def app() -> Any:
    spec = importlib.util.spec_from_file_location("space_app", SPACE / "app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- logic: every example, offline ------------------------------------------------


def test_every_example_gets_its_expected_verdict(app: Any) -> None:
    from agentfold.mcp_server import EXAMPLES

    assert app.EXAMPLE_NAMES == [e[0] for e in EXAMPLES]
    for name, verdict, reason, _ in EXAMPLES:
        d = app.analyze_example_data(name)
        assert d["verdict"] == verdict, name
        if reason:
            assert reason in {f["code"] for f in d["findings"]}, name
        assert d["structure"]["nodes"], name
        assert all(f["label"] for f in d["findings"])
        assert d["cost"] is None  # never priced without a measurement


def test_compile_shows_one_conversation_for_compilable_examples(app: Any) -> None:
    d = app.compile_and_run_data("plan_execute")
    assert d["compiled"] is True
    roles = [m["role"] for m in d["transcript"]]
    assert roles == ["user", "assistant"] * 4  # one turn pair per node, one conversation
    assert "[role: synthesize]" in d["transcript"][-2]["content"]
    assert d["tokens"]["cache_read"] > 0
    assert "FakeLLM" in d["note"]


@pytest.mark.parametrize("name", ["multi_model", "tool_search", "fan_out", "human_review"])
def test_blocked_examples_are_not_compiled_and_say_why(app: Any, name: str) -> None:
    d = app.compile_and_run_data(name)
    assert d["compiled"] is False and d["transcript"] == []
    assert d["explanation"].startswith("Not compiled:")


def test_partial_examples_that_cannot_run_explain_prop_1_ii(app: Any) -> None:
    d = app.compile_and_run_data("branching")
    assert d["compiled"] is False and "Proposition 1(ii)" in d["explanation"]


@pytest.mark.parametrize("bad", [
    "os", "os:system", "examples.graphs.linear:graph", "agentfold._examples.linear:graph",
    "../linear", "linear; rm -rf /", "", "LINEAR",
])
def test_only_bundled_example_names_are_accepted(app: Any, bad: str) -> None:
    with pytest.raises(app.NotAnExample):
        app.analyze_example_data(bad)
    with pytest.raises(app.NotAnExample):
        app.compile_and_run_data(bad)


def test_a_module_name_sent_to_the_space_is_never_imported(app: Any, tmp_path: Path) -> None:
    name = f"canary_{uuid.uuid4().hex[:8]}"
    marker = tmp_path / "imported"
    (tmp_path / f"{name}.py").write_text(f"open({str(marker)!r}, 'w').write('x')\ngraph = 1\n")
    sys.path.insert(0, str(tmp_path))
    try:
        for value in (name, f"{name}:graph"):
            with pytest.raises(app.NotAnExample):
                app.analyze_example_data(value)
    finally:
        sys.path.remove(str(tmp_path))
    assert not marker.exists()


# --- the live bench: key safety, without spending -------------------------------------


def _fake_factory(key: str) -> Any:
    from agentfold.llm.fake import FakeLLM

    return FakeLLM()


FAKE_KEY = "sk-ant-api03-NOT-A-REAL-KEY-for-tests"


def test_live_bench_runs_and_never_echoes_the_key(app: Any) -> None:
    out = app.live_bench_text("plan_execute", FAKE_KEY, 0.05, provider_factory=_fake_factory)
    assert "Input-cost saved" in out and "| separate |" in out and "| compiled |" in out
    assert FAKE_KEY not in out


def test_live_bench_caps_spend_at_the_ceiling(app: Any) -> None:
    out = app.live_bench_text("plan_execute", FAKE_KEY, 5.0, provider_factory=_fake_factory)
    assert f"${app.LIVE_MAX_USD:.2f} cap" in out


def test_live_bench_refuses_other_examples_and_missing_keys(app: Any) -> None:
    assert "runs only on" in app.live_bench_text("multi_model", FAKE_KEY, 0.05,
                                                 provider_factory=_fake_factory)
    assert "Paste an Anthropic API key" in app.live_bench_text("plan_execute", "  ", 0.05,
                                                               provider_factory=_fake_factory)


def test_live_bench_scrubs_the_key_from_errors(app: Any) -> None:
    def leaky(key: str) -> Any:
        raise RuntimeError(f"upstream rejected {key} (401)")

    out = app.live_bench_text("rag_answer", FAKE_KEY, 0.05, provider_factory=leaky)
    assert out.startswith("The live run failed: RuntimeError")
    assert FAKE_KEY not in out and "***" in out


def test_live_bench_never_touches_the_environment(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app.live_bench_text("plan_execute", FAKE_KEY, 0.05, provider_factory=_fake_factory)
    import os

    assert "ANTHROPIC_API_KEY" not in os.environ  # shared process: keys stay per request


# --- the Space's config files -----------------------------------------------------------


def _front_matter() -> dict[str, str]:
    text = (SPACE / "README.md").read_text(encoding="utf-8")
    block = text.split("---", 2)[1]
    return {k.strip(): v.strip().strip('"') for k, v in
            (line.split(":", 1) for line in block.splitlines() if ":" in line and
             not line.startswith(" "))}


def test_space_front_matter() -> None:
    fm = _front_matter()
    assert fm["sdk"] == "gradio" and fm["app_file"] == "app.py"
    major, minor = map(int, fm["python_version"].split(".")[:2])
    assert (major, minor) >= (3, 11)  # agentfold needs 3.11+; Spaces default to 3.10
    assert len(fm["short_description"]) <= 60


def test_requirements_pin_agentfold_and_match_the_sdk_version() -> None:
    import agentfold

    reqs = (SPACE / "requirements.txt").read_text(encoding="utf-8")
    pin = re.search(r"^agentfold\[[^\]]*langgraph[^\]]*\]==(\d+\.\d+\.\d+)$", reqs, re.M)
    assert pin, "requirements.txt must pin agentfold exactly"
    assert pin.group(1) == agentfold.__version__, "the Space must pin THIS release"
    gradio_pin = re.search(r"^gradio\[mcp\]==([\d.]+)$", reqs, re.M)
    assert gradio_pin and gradio_pin.group(1) == _front_matter()["sdk_version"]


def test_space_files_hold_no_keys() -> None:
    for f in SPACE.iterdir():
        if f.is_file():
            assert not re.search(r"sk-ant-[A-Za-z0-9]", f.read_text(encoding="utf-8")), f


# --- the running app: API and MCP surface (needs gradio[mcp]) ---------------------------


@pytest.fixture(scope="module")
def running(app: Any) -> Any:
    gr = pytest.importorskip("gradio")
    pytest.importorskip("gradio.mcp")
    demo = app.build_demo()
    demo.launch(prevent_thread_lock=True, mcp_server=True, server_port=None, quiet=True)
    yield demo
    demo.close()
    del gr


def test_api_exposes_only_the_examples_only_endpoints(running: Any) -> None:
    import json
    import urllib.request

    info = json.load(urllib.request.urlopen(running.local_url + "gradio_api/info"))
    assert sorted(info["named_endpoints"]) == [
        "/analyze_example", "/compile_and_run_example", "/list_examples", "/phase1_results",
    ]
    assert not info.get("unnamed_endpoints")


def test_mcp_lists_three_tools_and_hides_the_live_bench(running: Any) -> None:
    import json
    import urllib.request

    schema = json.load(urllib.request.urlopen(running.local_url + "gradio_api/mcp/schema"))
    entries = schema if isinstance(schema, list) else schema.get("tools", [])
    by_type: dict[str, list[str]] = {}
    for e in entries:
        by_type.setdefault(e["meta"]["mcp_type"], []).append(e["name"])
    assert sorted(by_type["tool"]) == ["analyze_example", "compile_and_run_example",
                                       "list_examples"]
    assert by_type["resource"] == ["phase1_results"]
    assert set(by_type) == {"tool", "resource"}  # nothing else, e.g. no live bench
    tools = [e for e in entries if e["meta"]["mcp_type"] == "tool"]
    # Clients see the full list of valid examples as an enum, not a truncated sentence.
    from agentfold.mcp_server import EXAMPLES

    for t in tools:
        if t["name"] != "list_examples":
            prop = t["inputSchema"]["properties"]["example"]
            assert prop["enum"] == [e[0] for e in EXAMPLES], t["name"]
    for t in tools:  # no tool takes anything key-like
        props = json.dumps(t).lower()
        assert "api_key" not in props and "password" not in props


# --- honesty and setup notes -----------------------------------------------------------


def test_compilable_verdict_warns_that_quality_can_still_change(app: Any) -> None:
    verdict_md, _ = app.analyze_markdown("plan_execute")
    assert "COMPILABLE" in verdict_md and app.QUALITY_NOTE in verdict_md
    blocked_md, _ = app.analyze_markdown("multi_model")
    assert app.QUALITY_NOTE not in blocked_md


def test_results_say_measured_workflows_differ_from_bundled_examples() -> None:
    from agentfold.mcp_server import PHASE1_RESULTS_MD

    assert "different graphs" in PHASE1_RESULTS_MD
    assert "only means folding is allowed" in PHASE1_RESULTS_MD


def test_mcp_url_uses_the_space_host(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_SPACE_HOST", raising=False)
    monkeypatch.delenv("SPACE_HOST", raising=False)
    assert "<this-space>" in app.mcp_url()
    monkeypatch.setenv("HF_SPACE_HOST", "me-agentfold.hf.space,demo.example.com")
    assert app.mcp_url() == "https://me-agentfold.hf.space/gradio_api/mcp/"
    monkeypatch.delenv("HF_SPACE_HOST")
    monkeypatch.setenv("SPACE_HOST", "me-agentfold.hf.space")
    assert app.mcp_url() == "https://me-agentfold.hf.space/gradio_api/mcp/"


def test_live_note_advises_a_low_limit_key(app: Any) -> None:
    note = app.LIVE_NOTE.format(cap=app.LIVE_MAX_USD)
    assert "low spending limit" in note and "$0.25" in note
