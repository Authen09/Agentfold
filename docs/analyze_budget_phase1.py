"""Reproduce the Budget Phase 1 Acc@B table + bootstrap CIs + the paired gap.

Reads docs/budget_phase1_results.jsonl (100 rows = 5 strategies x 20 tasks).
Pure stdlib, deterministic.  python docs/analyze_budget_phase1.py
"""
from __future__ import annotations

import json
import pathlib
import random

RESULTS = pathlib.Path(__file__).resolve().parent / "budget_phase1_results.jsonl"
rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]

ORDER = ["fixed", "react", "budget_aware", "best_of_n", "verification"]
by: dict[str, list[dict]] = {k: [] for k in ORDER}
for r in rows:
    by[r["strategy"]].append(r)


def boot_ci(flags: list[int], n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(flags)
    means = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


print(f"{'strategy':14s} {'n':>2} {'acc':>5} {'ci95':>13} {'mean$':>8} {'total$':>8}")
for k in ORDER:
    rs = by[k]
    n = len(rs)
    flags = [1 if r["correct"] else 0 for r in rs]
    acc = sum(flags) / n
    lo, hi = boot_ci(flags)
    tc = sum(r["cost_usd"] for r in rs)
    print(f"{k:14s} {n:>2} {acc:>5.2f} [{lo:.2f},{hi:.2f}] {tc/n:>8.4f} {tc:>8.4f}")

# paired: does any strategy beat budget_aware on the SAME tasks?
aware = {r["task_id"]: r["correct"] for r in by["budget_aware"]}
for k in ("react", "best_of_n", "verification"):
    other = {r["task_id"]: r["correct"] for r in by[k]}
    ids = sorted(aware)
    k_only = sum(1 for t in ids if other.get(t) and not aware.get(t))
    a_only = sum(1 for t in ids if aware.get(t) and not other.get(t))
    print(f"{k} vs budget_aware: {k}-only={k_only}  aware-only={a_only}  net={k_only - a_only:+d}")

print(f"\nPhase 1 total spend: ${sum(r['cost_usd'] for r in rows):.4f}")
