"""CrewAI -> IR importer. Skipped where crewai isn't installed (optional extra).

Run against real CrewAI in an env that has it (Python <= 3.13):
    pip install crewai && pytest tests/test_importer_crewai.py
"""

from __future__ import annotations

import pytest

from agentfold.importers.crewai import import_crew
from agentfold.ir import UnsupportedGraph

crewai = pytest.importorskip("crewai")
from crewai import Agent, Crew, Process, Task  # noqa: E402

_MODEL = "gpt-4o-mini"


def _agent(role: str) -> Agent:
    return Agent(role=role, goal=f"{role} goal", backstory="bg", llm=_MODEL)


def _sequential_crew() -> Crew:
    writer, editor = _agent("Writer"), _agent("Editor")
    t1 = Task(description="Draft about the topic", agent=writer, expected_output="a draft")
    t2 = Task(description="Edit the draft", agent=editor, expected_output="final text")
    return Crew(agents=[writer, editor], tasks=[t1, t2], process=Process.sequential)


def test_sequential_crew_maps_to_linear_workflow() -> None:
    wf = import_crew(_sequential_crew())
    assert list(wf.nodes) == ["task0", "task1"]
    assert wf.entry == "task0"
    assert wf.finish == ["task1"]
    assert {(e.src, e.dst) for e in wf.static_edges} == {("task0", "task1")}
    assert wf.conditional_edges == []
    assert wf.meta["source"] == "crewai"


def test_agent_model_and_prompt_are_extracted() -> None:
    wf = import_crew(_sequential_crew())
    assert wf.nodes["task0"].model == _MODEL
    sp = wf.nodes["task0"].system_prompt
    assert "Role: Writer" in sp and "Task: Draft about the topic" in sp


def test_distinct_models_are_recorded_not_refused() -> None:
    # Importer records per-agent models; the analyzer is what flags multi-model.
    writer = Agent(role="Writer", goal="g", backstory="b", llm="gpt-4o-mini")
    editor = Agent(role="Editor", goal="g", backstory="b", llm="gpt-4o")
    t1 = Task(description="draft", agent=writer, expected_output="d")
    t2 = Task(description="edit", agent=editor, expected_output="f")
    wf = import_crew(Crew(agents=[writer, editor], tasks=[t1, t2], process=Process.sequential))
    assert {n.model for n in wf.nodes.values()} == {"gpt-4o-mini", "gpt-4o"}


def test_hierarchical_process_is_refused() -> None:
    writer = _agent("Writer")
    t1 = Task(description="draft", agent=writer, expected_output="d")
    crew = Crew(
        agents=[writer],
        tasks=[t1],
        process=Process.hierarchical,
        manager_llm=_MODEL,
    )
    with pytest.raises(UnsupportedGraph, match="hierarchical|not supported"):
        import_crew(crew)


def test_string_process_is_accepted() -> None:
    w = _agent("Writer")
    t = Task(description="d", agent=w, expected_output="o")
    wf = import_crew(Crew(agents=[w], tasks=[t], process="sequential"))
    assert wf.entry == "task0"


def test_empty_crew_is_refused() -> None:
    w = _agent("Writer")
    with pytest.raises(UnsupportedGraph, match="no tasks"):
        import_crew(Crew(agents=[w], tasks=[], process=Process.sequential))


def test_task_context_dag_is_refused() -> None:
    w, e = _agent("Writer"), _agent("Editor")
    t1 = Task(description="d1", agent=w, expected_output="o1")
    t2 = Task(description="d2", agent=e, expected_output="o2", context=[t1])
    with pytest.raises(UnsupportedGraph, match="context|DAG"):
        import_crew(Crew(agents=[w, e], tasks=[t1, t2], process=Process.sequential))


def test_duplicate_task_names_get_unique_ids() -> None:
    w = _agent("Writer")
    t1 = Task(description="x", agent=w, expected_output="o", name="step")
    t2 = Task(description="y", agent=w, expected_output="o", name="step")
    wf = import_crew(Crew(agents=[w], tasks=[t1, t2], process=Process.sequential))
    assert list(wf.nodes) == ["step", "step_1"]


def test_imported_crew_analyzes() -> None:
    # The CrewAI-sourced IR flows through the same analyzer as LangGraph.
    from agentfold.analyze import analyze_workflow

    wf = import_crew(_sequential_crew())
    findings = analyze_workflow(wf)
    # single model here -> no multi_model finding
    assert "multi_model" not in {f.code for f in findings}
