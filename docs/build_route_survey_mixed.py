"""Provenance: how docs/route_survey_mixed.jsonl (the Phase-1 dataset) was built.

This reconstructs the committed per-item artifact from the hardened Phase-0 re-run of
2026-11-17 WITHOUT re-spending, from three authoritative sources that align by dataset
index:

  1. Per-item correctness — the survey runner's PER-ITEM printout (one line per query:
     "<id> [<kind>] ref=... cheap=Y/. full=Y/. | C=... F=...").
  2. True per-item cost — runs/20261117T134408Z.jsonl, the budgeted-client log for the
     re-run: 238 lines interleaved cheap,full,cheap,full... in dataset order. (Verified:
     per-tier cost sums == docs/route_phase0.md, cheap $0.004896 / full $0.10834.)
  3. Question text — regenerated deterministically via
     load_mixed({gsm8k:40, bbh:40, mmlu_pro:40}, seed=0) -> tasks_to_dataset.

It cross-checks ids between (1) and (3) and verifies all aggregates against route_phase0.md
before writing, then emits the committed JSONL. The artifact is the ground truth; this
script is kept for auditability. It is NOT rerunnable as-is once source (1) — a transient
run-output file — is gone; set CORRECTNESS_SRC to that file to reproduce.

Run from the repo root:  .venv/bin/python -I docs/build_route_survey_mixed.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from agentfold.bench import tasksets as ts

# Source (1): the original run's per-item printout (transient; set to your copy to rerun).
CORRECTNESS_SRC = Path("docs/_route_run_output.txt")
# Source (2): the committed budgeted-client log for the hardened re-run.
COST_LOG = Path("runs/20261117T134408Z.jsonl")
OUT = Path("docs/route_survey_mixed.jsonl")

_LINE = re.compile(
    r"^(?P<id>\S+)\s+\[(?P<kind>\w+)\s*\]\s+ref=(?P<ref>.+?)\s+"
    r"cheap=(?P<cheap>[Y.])\s+full=(?P<full>[Y.])\s+\|"
)


def parse_correctness(path: Path) -> list[dict]:
    items: list[dict] = []
    for raw in path.read_text().splitlines():
        m = _LINE.match(raw)
        if m:
            items.append(
                {
                    "id": m.group("id"),
                    "kind": m.group("kind"),
                    "cheap_correct": m.group("cheap") == "Y",
                    "full_correct": m.group("full") == "Y",
                }
            )
    return items


def main() -> None:
    items = parse_correctness(CORRECTNESS_SRC)
    assert len(items) == 119, f"expected 119 items, got {len(items)}"

    # (2) true per-item cost from the interleaved log
    log_rows = [json.loads(ln) for ln in COST_LOG.read_text().splitlines() if ln.strip()]
    assert len(log_rows) == 238, f"expected 238 log rows, got {len(log_rows)}"
    for i, it in enumerate(items):
        cheap_row, full_row = log_rows[2 * i], log_rows[2 * i + 1]
        assert "haiku" in cheap_row["model"] and "sonnet" in full_row["model"]
        it["cheap_usd"] = float(cheap_row["cost_usd"])
        it["full_usd"] = float(full_row["cost_usd"])

    # (3) regenerate questions deterministically and cross-check ids
    ds = ts.tasks_to_dataset(ts.load_mixed({"gsm8k": 40, "bbh": 40, "mmlu_pro": 40}, seed=0))
    assert len(ds) == len(items)
    for ex, it in zip(ds, items, strict=True):
        assert str(ex["id"]) == it["id"], f"id mismatch: {ex['id']!r} vs {it['id']!r}"
        it["source"] = str(ex["id"]).split(":")[0]
        it["question"] = str(ex["question"])
        it["answer"] = str(ex["answer"])

    # verify aggregates against docs/route_phase0.md
    cheap_right = sum(it["cheap_correct"] for it in items)
    full_right = sum(it["full_correct"] for it in items)
    needs_full = sum(it["full_correct"] and not it["cheap_correct"] for it in items)
    cheap_usd = sum(it["cheap_usd"] for it in items)
    full_usd = sum(it["full_usd"] for it in items)
    assert cheap_right == 76 and full_right == 106 and needs_full == 32
    assert abs(cheap_usd - 0.004896) < 1e-6 and abs(full_usd - 0.10834) < 1e-5
    for src, cc, fc in (("gsm8k", 21, 34), ("bbh", 33, 38), ("mmlu_pro", 22, 34)):
        sc = sum(it["cheap_correct"] for it in items if it["source"] == src)
        sf = sum(it["full_correct"] for it in items if it["source"] == src)
        assert sc == cc and sf == fc

    fields = ["id", "source", "kind", "question", "answer",
              "cheap_correct", "full_correct", "cheap_usd", "full_usd"]
    with OUT.open("w") as fh:
        for it in items:
            fh.write(json.dumps({k: it[k] for k in fields}) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes); all cross-checks passed")


if __name__ == "__main__":
    main()
