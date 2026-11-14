# ROUTER_PROJECT.md — Per-Query Compute Router (working name: `agentfold-route`)

> Companion to `PROJECT.md` (agentfold). This layer sits ON TOP of the existing
> agentfold package and reuses its budgeted client, pricing table, FakeLLM, and
> bench harness. Hand this file to the coding agent at the start of every
> session. Work ONE phase at a time. Do not start a phase until the previous
> phase's acceptance tests pass.

## 1. What we are building

A routing layer that decides, **per incoming query**, how much compute to spend:
a cheap path for easy queries, an expensive path only when the query needs it.
agentfold already makes each path cheaper (one cached conversation); the router
decides *which path to run at all*.

The two levers stack into one pitch for AI agencies:
- **Compile** (agentfold): stop re-paying for repeated context.
- **Route** (this layer): stop burning a big model / full multi-agent run on the
  70–80% of queries that an easy pass handles.

The free `analyze` hook extends naturally: "here's what you'd save from compiling
**and** from routing."

### Source idea (be honest about it)
Paper: *AGENT\*: Optimizing Test-Time Compute for Multi-Agent Systems* (ICLR 2026
submission). What we rely on and what we do NOT assume:
- Core claim: test-time compute (model size, number of samples, number of agents,
  debate rounds) should be allocated per query, not fixed, because most queries
  don't need the maximum.
- We do NOT assume the paper's reported savings transfer. They must be re-measured
  on real workflows against real baselines (below).
- A router only wins if it keeps **near-FULL quality at near-CHEAP cost**. A router
  that saves money by quietly lowering answer quality is worthless and must be
  caught by the quality gate.

**Therefore: the router must beat BOTH trivial baselines — always-CHEAP and
always-FULL — at a quality bar we fix up front. Never claim a saving that isn't
measured net of the router's own overhead.**

## 2. Non-goals (v0.1)
- No training a large custom classifier. Start with cheap signals + a small model.
- No new provider adapters — reuse agentfold's `llm/`.
- No multi-tenant service or dashboard.
- Not a replacement for agentfold's compiler; it calls into it.

## 3. Hard rules for the coding agent
1. Reuse agentfold's infrastructure. The router's tiers call existing runners;
   do NOT fork the LLM layer.
2. **Cost safety:** every LLM call (including the classifier's own calls and every
   escalation) goes through `agentfold.llm.client` (`BudgetedClient`) and is logged
   to `runs/*.jsonl`. The classifier's tokens are counted in savings, never free.
3. Tests must not call real LLMs by default. Use `FakeLLM`. Real-API tests are
   `@pytest.mark.live`, skipped unless `--live`.
4. Python 3.11+, type hints, `pytest`, `ruff`, `mypy`. Commit after each passing phase.
5. No API keys in the repo. Env vars only.
6. Do not claim success without running the tests and showing the output.
7. Do not weaken or delete a test to make it pass. If a test seems wrong, stop and ask.
8. Keep it small: plain dataclasses and functions over frameworks.
9. Every savings number is reported **net of router overhead** and **with a quality
   number beside it**. A cost figure without a quality figure is incomplete.

## 4. Repo layout (extends agentfold/)
```
agentfold/
  route/
    __init__.py
    tiers.py         # RouteTier definitions (cheap / mid / full) over existing runners
    policy.py        # RoutePolicy: decide(query, features) -> tier; cascade logic
    features.py      # cheap query features (length, task hints) — no LLM
    classifier.py    # optional small-model difficulty classifier (counts its cost)
    verifier.py      # confidence / self-check signal used to trigger escalation
    run.py           # `agentfold route` CLI + measurement runner
  bench/
    route_bench.py   # router vs baselines, quality-gated (reuses bench harness)
tests/
  test_route_*.py
docs/
  route_phase0.md    # headroom survey
  route_phase1.md    # oracle + baselines measurement
```

## 5. The contract (do not change without asking)
```python
from dataclasses import dataclass, field
from typing import Callable, Any

@dataclass(frozen=True)
class RouteTier:
    name: str                      # "cheap" | "mid" | "full"
    run: Callable[[str], Any]      # takes a query, returns an answer (calls agentfold)
    rank: int                      # 0 = cheapest; higher = more compute

@dataclass
class RouteDecision:
    tier: str
    reason: str                    # why this tier (feature/classifier/escalation)
    escalated_from: str | None = None

@dataclass
class RoutePolicy:
    tiers: list[RouteTier]
    # decide() may itself spend tokens (classifier); those go through BudgetedClient
    def decide(self, query: str, features: dict) -> RouteDecision: ...
```
Two router styles are in scope; both must obey the contract:
- **Predict-then-route:** classify difficulty up front, pick a tier.
- **Cascade (escalate):** run CHEAP, check a verifier/confidence signal, escalate
  to a higher tier only if it fails. Usually safer on quality — measure both.

## 6. Phases and acceptance tests

### Phase 0 — Headroom survey (no product code)
On a labeled task set (reuse agentfold's bench workflows + a QA set with graders),
run every query at CHEAP and at FULL and record quality + cost for each.
**Produce `docs/route_phase0.md`:** the fraction of queries where CHEAP already
matches FULL quality (that fraction is the savings headroom), and the quality gap
on the rest.
**Decision gate (human):** if CHEAP matches FULL on < ~20% of queries, per-query
routing can't save much — stop or rethink the tiers.

### Phase 1 — Oracle + baselines measurement
Using Phase 0 data, compute: (a) always-CHEAP cost+quality, (b) always-FULL
cost+quality, (c) the **oracle router** (perfect per-query tier) cost at FULL
quality, (d) a naive length/keyword heuristic router.
**Produce `docs/route_phase1.md`:** a table showing the oracle's cost saving vs
always-FULL at equal quality (the ceiling), and how much the naive heuristic
already captures.
**Decision gate (human):** if the oracle saving over always-FULL is small, or the
naive heuristic already captures most of it, a learned router isn't worth building
— stop. This is the real go/no-go.

### Phase 2 — Tiers + contract
Implement `tiers.py`, `policy.py`, `features.py`. CHEAP/MID/FULL tiers wrap
existing agentfold runners (e.g. compiled-single-agent vs full multi-agent).
**Tests (FakeLLM):**
- Each tier runs end to end and returns an answer.
- A fixed-tier policy routes every query to that tier (control).
- The classifier/decision path's token cost is logged and attributable.

### Phase 3 — Cascade router
Implement `verifier.py` + cascade logic in `policy.py`: run CHEAP, escalate on a
low-confidence signal.
**Tests (FakeLLM):**
- A query the verifier marks low-confidence escalates exactly once, to the next rank.
- A high-confidence query never escalates (no wasted FULL call).
- Total logged cost = cheap pass + (escalation only when triggered); budget cap
  still halts with `BudgetExceeded`.

### Phase 4 — Predict-then-route classifier (optional path)
Implement `classifier.py` (cheap signals first; a small-model classifier only if
signals underperform). Its inference cost is counted in every saving.
**Tests:** on a held-out split it beats the naive heuristic from Phase 1 at equal
quality; its own cost is included in the reported total.

### Phase 5 — Benchmark vs baselines (quality-gated)
`route_bench.py` runs the router against always-CHEAP, always-FULL, naive-heuristic,
and oracle, over N examples × trials, reporting cost, quality, latency — all net of
router overhead.
**Done when:** `docs/route_results.md` shows the router beats always-FULL on cost
**while** holding quality within a fixed threshold (e.g. ≥ 97% of FULL quality), and
beats the naive heuristic. A deliberately miscalibrated router trips the quality gate.

### Phase 6 — Integration + packaging
`agentfold route <workflow>` in the existing CLI; README section; worked example
showing compile-saving and route-saving stacked; CI; version bump.
**Tests:** CLI smoke test on a FakeLLM workflow produces a report with both savings.

### Phase 7 — Launch material (human-led)
Extend the `analyze` audit to report routing headroom. Write-up with real numbers
including cases where routing did NOT help. Update landing page: "two ways we cut
your agent bill."

### Phase 8 — Optional extensions (only if Phase 5 clears the gate)
- Closed-loop improvement: log escalations, use them to recalibrate the verifier /
  retrain the classifier (capped, spend-limited).
- A third mid-tier or sample-count control if Phase 1 shows headroom for it.

## 7. Working agreement per session
1. Read this file, `PROJECT.md`, and `git log` first.
2. State which phase and which acceptance test you are working on.
3. Write tests first, then code, then run the tests and show the output.
4. Report every cost number with a quality number beside it, net of router overhead.
5. Summarize what changed, what's untested, and any assumption. Ask before changing
   the contract (Section 5) or scope.
