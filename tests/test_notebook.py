"""The Colab quickstart notebook runs top to bottom offline, with no key.

The test executes ``examples/notebooks/agentfold_quickstart.ipynb`` in a fresh
kernel. The one cell tagged ``install`` (pip install from PyPI / git) is swapped
for a plain import, because the test already runs inside an environment with
agentfold installed; every other cell runs as committed.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "examples" / "notebooks" / "agentfold_quickstart.ipynb"


def _load() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _src(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def test_committed_notebook_has_no_outputs_or_secrets() -> None:
    nb = _load()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == [], "commit the notebook with outputs cleared"
            assert cell.get("execution_count") is None
        assert not re.search(r"sk-ant-[A-Za-z0-9]", _src(cell)), "no keys in the notebook"


def test_exactly_one_install_cell_with_one_source_variable() -> None:
    cells = [c for c in _load()["cells"] if "install" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    src = _src(cells[0])
    assert src.count("AGENTFOLD_PIP =") == 1
    assert "github.com/Authen09/agentfold@" in src or "agentfold[langgraph]==" in src


def test_live_cell_is_off_by_default_and_capped() -> None:
    live = [c for c in _load()["cells"] if "RUN_LIVE" in _src(c) and c["cell_type"] == "code"]
    assert len(live) == 1
    src = _src(live[0])
    assert "RUN_LIVE = False" in src
    assert 'AGENTFOLD_MAX_USD"] = "0.50"' in src
    assert "google.colab" in src and "getpass" in src
    # A failed secret read says why, instead of silently waiting for typing.
    assert "Notebook access" in src and "The cell waits for it" in src
    assert "print(os.environ" not in src  # the key is never printed


def test_results_table_matches_the_readme() -> None:
    nb_text = "".join(_src(c) for c in _load()["cells"] if c["cell_type"] == "markdown")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    rows = [ln for ln in readme.splitlines() if re.match(r"\| [a-z_]+ \| ", ln)]
    assert len(rows) == 10
    for row in rows:
        assert row in nb_text, f"notebook results table is missing: {row}"
    assert "docs/phase1_final_verdict.md" in nb_text


def test_notebook_runs_top_to_bottom_offline(tmp_path: Path) -> None:
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("langgraph")

    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    for cell in nb.cells:
        if "install" in cell.get("metadata", {}).get("tags", []):
            cell.source = "import agentfold\nprint('agentfold', agentfold.__version__)"

    # Pin the kernel to THIS interpreter: a user-level "python3" kernelspec could
    # otherwise point at some other Python.
    spec_dir = tmp_path / "kernels" / "agentfold-test"
    spec_dir.mkdir(parents=True)
    (spec_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "agentfold test", "language": "python",
    }))
    import os

    old = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = str(tmp_path)
    try:
        client = nbclient.NotebookClient(
            nb, timeout=300, kernel_name="agentfold-test",
            resources={"metadata": {"path": str(REPO)}},
        )
        client.execute()
    finally:
        if old is None:
            os.environ.pop("JUPYTER_PATH", None)
        else:
            os.environ["JUPYTER_PATH"] = old

    out = []
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            assert o.get("output_type") != "error", o
            out.append(o.get("text", "") or "".join(o.get("data", {}).get("text/plain", "")))
    text = "\n".join(out)
    for expected in (
        "Verdict: COMPILABLE",
        "Verdict: PARTIAL",
        "Verdict: NOT COMPILABLE",
        "[role: synthesize]",          # the single cached conversation is printed
        "input-cost saved",            # the offline bench ran ...
        "SIMULATED with FakeLLM",      # ... and its output says the numbers are not real
        "simulated input-cost saved",
        "one model: compilable",       # the inline graph
        "two models: not_compilable",
        "Skipped (RUN_LIVE = False)",  # no key needed
    ):
        assert expected in text, f"missing from notebook output: {expected!r}"
