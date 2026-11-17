"""Reproduce the Phase 5 router benchmark table + bootstrap CIs from the committed artifact.

Reads docs/route_results.jsonl (119 per-item records WITH raw answers, so results are
re-gradeable offline). Run: python docs/analyze_route_results.py
"""
from __future__ import annotations

import json
import pathlib
import random
import statistics

from agentfold.bench import route_bench as rb

RESULTS = pathlib.Path(__file__).resolve().parent / "route_results.jsonl"
items = [rb.BenchItem(**json.loads(ln))
         for ln in RESULTS.read_text().splitlines() if ln.strip()]

thr = int(statistics.median(i.features["word_count"] for i in items))
strategies = [
    rb.always_cheap(items),
    rb.naive_heuristic(items, rb.by_word_count(thr)),
    rb.cascade(items),
    rb.always_full(items),
    rb.oracle(items),
]
af = next(s for s in strategies if s.name == "always_full")
naive = next(s for s in strategies if s.name == "naive_heuristic")
casc = next(s for s in strategies if s.name == "cascade")

print(f"n={len(items)}  naive threshold={thr} words")
print(f"{'strategy':16s} {'quality':>7} {'cost$':>8} {'mean$':>9} {'full_rate':>9}")
for s in strategies:
    d = s.as_dict()
    print(f"{d['name']:16s} {d['quality']:>7.3f} {d['cost_usd']:>8.4f} "
          f"{d['mean_cost_usd']:>9.5f} {d['full_rate']:>9.2f}")

print("\nGATE:", rb.quality_gate(casc, af, naive))
save = 1 - casc.cost_usd / af.cost_usd
print(f"cascade saving vs always-FULL at equal quality: {save:.1%}")
oracle_capture = (af.cost_usd - casc.cost_usd) / (af.cost_usd - strategies[-1].cost_usd)
print(f"fraction of the ORACLE's available saving the cascade captures: {oracle_capture:.1%}")


def boot(n_boot: int = 5000, seed: int = 0) -> None:
    rng = random.Random(seed)
    n = len(items)
    casc_q, full_q, saves = [], [], []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        c, f = rb.cascade(sample), rb.always_full(sample)
        casc_q.append(c.quality)
        full_q.append(f.quality)
        saves.append(1 - c.cost_usd / f.cost_usd if f.cost_usd else 0.0)

    def ci(xs: list[float]) -> tuple[float, float]:
        xs = sorted(xs)
        return xs[int(0.025 * n_boot)], xs[int(0.975 * n_boot)]

    cq, fq, sv = ci(casc_q), ci(full_q), ci(saves)
    print(f"\nbootstrap 95% CI  cascade quality [{cq[0]:.3f},{cq[1]:.3f}]  "
          f"full quality [{fq[0]:.3f},{fq[1]:.3f}]  saving [{sv[0]:.1%},{sv[1]:.1%}]")


boot()
