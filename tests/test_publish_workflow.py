"""The PyPI publish workflow: tag-only, tested first, version-checked, tokenless."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"


def _wf() -> dict:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as the boolean True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def test_runs_only_on_version_tags() -> None:
    assert _wf()["on"] == {"push": {"tags": ["v*"]}}


def test_tests_then_build_then_publish() -> None:
    jobs = _wf()["jobs"]
    assert jobs["build"]["needs"] == "test" and jobs["publish"]["needs"] == "build"
    test_steps = " ".join(str(s.get("run", "")) for s in jobs["test"]["steps"])
    assert "pytest -q" in test_steps and "ruff check ." in test_steps


def test_build_refuses_a_tag_that_does_not_match_the_version() -> None:
    steps = " ".join(str(s.get("run", "")) for s in _wf()["jobs"]["build"]["steps"])
    assert "GITHUB_REF_NAME" in steps and "__version__" in steps
    assert "twine check dist/*" in steps


def test_publishes_with_trusted_publishing_and_no_token() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    pub = _wf()["jobs"]["publish"]
    assert pub["permissions"] == {"id-token": "write"}
    assert pub["environment"]["name"] == "pypi"
    assert any(str(s.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
               for s in pub["steps"])
    assert not re.search(r"secrets\.|password:|PYPI_API_TOKEN", text)


def test_top_level_token_is_read_only() -> None:
    assert _wf()["permissions"] == {"contents": "read"}
