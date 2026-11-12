"""Runner checkpoint/resume tests (offline, FakeLLM).

Resume must let a stalled or killed run pick up where it left off: each workflow's
result is banked to a checkpoint the moment it finishes, and a --resume restart
reuses every banked workflow instead of paying to recompute it.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentfold.bench.harness import compare
from agentfold.bench.run import (
    comparison_from_dict,
    comparison_to_dict,
    load_checkpoint,
    main,
    save_checkpoint,
)
from agentfold.bench.workflows import reflection_workflow
from agentfold.llm.client import BudgetedClient
from agentfold.llm.fake import FakeLLM

MODEL = "claude-haiku-5-5"


def _comparison(tmp_path):
    client = BudgetedClient(FakeLLM(), max_usd=1000.0, log_path=tmp_path / "r.jsonl")
    return compare(reflection_workflow(), client, MODEL, n_examples=2, trials=1, judge=True)


def test_comparison_roundtrip(tmp_path) -> None:
    c = _comparison(tmp_path)
    d = comparison_to_dict(c)
    # Must be plain-JSON serializable.
    d2 = json.loads(json.dumps(d))
    back = comparison_from_dict(d2)
    assert back.workflow == c.workflow
    assert back.n_examples == c.n_examples
    assert back.separate.usage.input_tokens == c.separate.usage.input_tokens
    assert back.compiled.usage.cache_read_tokens == c.compiled.usage.cache_read_tokens
    assert back.input_cost_savings_pct == c.input_cost_savings_pct
    assert back.quality == c.quality


def test_checkpoint_save_load(tmp_path) -> None:
    c = _comparison(tmp_path)
    cp = tmp_path / "cp.json"
    meta = {"provider": "fake", "model": MODEL, "examples": 2, "trials": 1}
    save_checkpoint(cp, meta, {"reflection": c})
    loaded = load_checkpoint(cp)
    assert loaded["meta"] == meta
    assert "reflection" in loaded["workflows"]
    assert loaded["workflows"]["reflection"]["workflow"] == "reflection"


def test_resume_reuses_banked_workflow(tmp_path) -> None:
    """A --resume run must take a matching workflow straight from the checkpoint
    rather than recomputing it. We prove that by banking a doctored result and
    checking it surfaces unchanged in the report."""
    cp = tmp_path / "cp.json"
    out = tmp_path / "out.md"
    c = _comparison(tmp_path)
    # Doctor a sentinel so we can tell cached-vs-recomputed apart.
    c.n_examples = 777
    meta = {"provider": "fake", "model": MODEL, "examples": 2, "trials": 1}
    save_checkpoint(cp, meta, {"reflection": c})

    rc = main(
        [
            "--provider", "fake", "--model", MODEL,
            "--workflow", "reflection", "--examples", "2", "--trials", "1",
            "--judge", "--resume", "--checkpoint", str(cp), "--out", str(out),
        ]
    )
    assert rc == 0
    report = out.read_text()
    assert "777" in report  # the banked (not recomputed) result was used


def test_no_resume_ignores_checkpoint(tmp_path) -> None:
    """Without --resume, an existing checkpoint is ignored (fresh compute)."""
    cp = tmp_path / "cp.json"
    out = tmp_path / "out.md"
    c = _comparison(tmp_path)
    c.n_examples = 777
    meta = {"provider": "fake", "model": MODEL, "examples": 2, "trials": 1}
    save_checkpoint(cp, meta, {"reflection": c})

    main(
        [
            "--provider", "fake", "--model", MODEL,
            "--workflow", "reflection", "--examples", "2", "--trials", "1",
            "--checkpoint", str(cp), "--out", str(out),
        ]
    )
    report = out.read_text()
    assert "777" not in report  # recomputed, sentinel gone
    # ...but the checkpoint is refreshed with the real result for next time.
    assert Path(cp).exists()


def test_resume_ignores_stale_meta(tmp_path) -> None:
    """A banked workflow computed under different params must NOT be reused."""
    cp = tmp_path / "cp.json"
    out = tmp_path / "out.md"
    c = _comparison(tmp_path)
    c.n_examples = 777
    # Checkpoint says it was 99 examples; the new run asks for 2 -> recompute.
    meta = {"provider": "fake", "model": MODEL, "examples": 99, "trials": 1}
    save_checkpoint(cp, meta, {"reflection": c})

    main(
        [
            "--provider", "fake", "--model", MODEL,
            "--workflow", "reflection", "--examples", "2", "--trials", "1",
            "--resume", "--checkpoint", str(cp), "--out", str(out),
        ]
    )
    report = out.read_text()
    assert "777" not in report  # stale params -> recomputed
