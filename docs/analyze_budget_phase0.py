"""Reproduce the Budget Phase 0 Acc@B table, utilization/headroom, and bootstrap CIs.

Reads the committed per-task results (docs/budget_phase0_results.jsonl) and prints
the numbers in docs/budget_phase0.md. Pure stdlib, deterministic (seeded bootstrap).

    python docs/analyze_budget_phase0.py
"""
from __future__ import annotations

import json
import pathlib
import random

RESULTS = pathlib.Path(__file__).resolve().parent / "budget_phase0_results.jsonl"
rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]

cells: dict[tuple[str, float], list[dict]] = {}
for r in rows:
    cells.setdefault((r["cell"], float(r["budget"])), []).append(r)


def boot_ci(flags: list[int], n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(flags)
    means = []
    for _ in range(n_boot):
        means.append(sum(flags[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


hdr = f"{'cell':18s} {'n':>2} {'acc':>5} {'ci95':>13} {'mean$':>8} {'B':>6} {'util':>5} {'head':>5}"
print(hdr)
for (cname, b) in sorted(cells, key=lambda k: (k[0], k[1])):
    rs = cells[(cname, b)]
    n = len(rs)
    flags = [1 if r["correct"] else 0 for r in rs]
    acc = sum(flags) / n
    lo, hi = boot_ci(flags)
    mean = sum(r["cost_usd"] for r in rs) / n
    util = mean / b
    print(f"{cname + ' B=$' + format(b, '.2f'):18s} {n:>2} {acc:>5.2f} "
          f"[{lo:.2f},{hi:.2f}] {mean:>8.4f} {b:>6.2f} {util:>5.2f} {1 - util:>5.2f}")


def by_task(cname: str, b: float) -> dict[str, bool]:
    return {r["task_id"]: r["correct"] for r in cells[(cname, b)]}


r10, r25, r50 = by_task("react", 0.10), by_task("react", 0.25), by_task("react", 0.50)
ids = sorted(r10)
ever = [t for t in ids if r10.get(t) or r25.get(t) or r50.get(t)]
print(f"\nreact gained .10->.25: {sum(1 for t in ids if r25.get(t) and not r10.get(t))}, "
      f"lost: {sum(1 for t in ids if r10.get(t) and not r25.get(t))}")
print(f"react gained .25->.50: {sum(1 for t in ids if r50.get(t) and not r25.get(t))}, "
      f"lost: {sum(1 for t in ids if r25.get(t) and not r50.get(t))}")
print(f"react solved at >=1 budget (ceiling): {len(ever)}/{len(ids)}")
print(f"TOTAL survey spend: ${sum(r['cost_usd'] for r in rows):.4f}")
