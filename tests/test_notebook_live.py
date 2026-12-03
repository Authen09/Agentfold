"""LIVE: the notebook's optional paid cell, run for real (costs about $0.003).

Skipped unless ``pytest --live`` AND ANTHROPIC_API_KEY is available (from .env,
never printed). The notebook runs with ``RUN_LIVE = True`` and a stand-in for
Colab's ``google.colab.userdata`` module that returns the key from the
environment, so the cell's real Colab-secrets code path is the one that runs.
If that path failed, the cell would fall back to ``getpass``, which cannot work in
an automated kernel, so the test would fail rather than hang.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")
pytest.importorskip("anthropic")
pytest.importorskip("langgraph")

from agentfold.gateway._env import load_dotenv  # noqa: E402

load_dotenv()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"),
                       reason="ANTHROPIC_API_KEY not set"),
]

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "examples" / "notebooks" / "agentfold_quickstart.ipynb"


def test_live_notebook_cell_with_colab_secrets(tmp_path: Path) -> None:
    import nbclient
    import nbformat

    # A stand-in for Colab's secrets module. `google` stays a namespace package so
    # any installed google.* packages keep working.
    colab = tmp_path / "shim" / "google" / "colab"
    colab.mkdir(parents=True)
    (colab / "__init__.py").write_text("")
    (colab / "userdata.py").write_text(
        "import os\n\n\ndef get(name):\n    return os.environ[name]\n"
    )

    spec_dir = tmp_path / "kernels" / "agentfold-live"
    spec_dir.mkdir(parents=True)
    (spec_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "agentfold live", "language": "python",
        "env": {"PYTHONPATH": str(tmp_path / "shim")},
    }))

    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    switched = 0
    for cell in nb.cells:
        if "install" in cell.get("metadata", {}).get("tags", []):
            cell.source = "import agentfold"
        if cell.cell_type == "code" and "RUN_LIVE = False" in cell.source:
            cell.source = cell.source.replace("RUN_LIVE = False", "RUN_LIVE = True", 1)
            switched += 1
    assert switched == 1

    old = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = str(tmp_path)
    try:
        nbclient.NotebookClient(
            nb, timeout=600, kernel_name="agentfold-live",
            resources={"metadata": {"path": str(REPO)}},
        ).execute()
    finally:
        if old is None:
            os.environ.pop("JUPYTER_PATH", None)
        else:
            os.environ["JUPYTER_PATH"] = old

    key = os.environ["ANTHROPIC_API_KEY"]
    texts = []
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            assert o.get("output_type") != "error", o
            text = o.get("text", "") or "".join(o.get("data", {}).get("text/plain", ""))
            assert key not in text, "the API key appeared in a notebook output"
            texts.append(text)
    out = "\n".join(texts)
    live = out[out.index("rag_answer    input-cost saved"):] if "rag_answer    input" in out else ""
    print("\n" + live.strip())
    assert "rag_answer" in live and "plan_execute" in live, out[-2000:]
    assert "Stopped at the cap" not in out
    spent = float(re.search(r"total spent: \$([0-9.]+) of \$0\.50", out).group(1))
    assert 0 < spent <= 0.50
