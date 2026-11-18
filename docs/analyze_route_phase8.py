"""Reproduce the Phase 8 finding: graded self-confidence does NOT beat the binary cascade.

Reads docs/route_phase8_scores.jsonl (verifier scores) + docs/route_results.jsonl (Phase-5
binary verdicts). Same seeded train/test split as the live run.  python docs/analyze_route_phase8.py
"""
from __future__ import annotations

import json
import pathlib
import random
import statistics

from agentfold.route.calibrate import ScoredItem, calibrate_threshold, cascade_at_threshold

HERE = pathlib.Path(__file__).resolve().parent
scored = [ScoredItem(**json.loads(ln))
          for ln in (HERE / "route_phase8_scores.jsonl").read_text().splitlines() if ln.strip()]
rows = {json.loads(ln)["id"]: json.loads(ln)
        for ln in (HERE / "route_results.jsonl").read_text().splitlines() if ln.strip()}

right = [s.score for s in scored if s.cheap_correct]
wrong = [s.score for s in scored if not s.cheap_correct]
print(f"score separation (cheap correct vs wrong): "
      f"correct mean={statistics.mean(right):.1f} median={statistics.median(right):.0f} | "
      f"wrong mean={statistics.mean(wrong):.1f} median={statistics.median(wrong):.0f}")


def binary(items: list[ScoredItem]) -> tuple[float, float, float]:
    nc = nfull = 0
    cost = 0.0
    for s in items:
        r = rows[s.id]
        cost += s.cheap_usd + float(r["verify_usd"])
        if r["verify_confident"]:
            nc += int(s.cheap_correct)
        else:
            cost += s.full_usd
            nc += int(s.full_correct)
            nfull += 1
    n = len(items)
    return nc / n, cost, nfull / n


rng = random.Random(0)
idx = list(range(len(scored)))
rng.shuffle(idx)
cut = len(idx) // 2
train = [scored[i] for i in idx[:cut]]
test = [scored[i] for i in idx[cut:]]
full_q_train = sum(s.full_correct for s in train) / len(train)
thr = calibrate_threshold(train, full_quality=full_q_train, frac=0.97)
print(f"\ncalibrated threshold (train n={len(train)}): {thr:.0f}")

for name, items in (("TEST (held-out)", test), ("FULL", scored)):
    fq = sum(s.full_correct for s in items) / len(items)
    cal = cascade_at_threshold(items, thr)
    bq, bcost, bfull = binary(items)
    print(f"\n[{name}] n={len(items)} full_quality={fq:.3f}")
    print(f"  binary cascade (Phase 5)  q={bq:.3f} cost=${bcost:.5f} full_rate={bfull:.2f}")
    print(f"  calibrated (Phase 8)      q={cal.quality:.3f} cost=${cal.cost_usd:.5f} "
          f"full_rate={cal.full_rate:.2f}")
print("\n=> graded self-confidence does not separate correctness; the binary cascade wins.")
