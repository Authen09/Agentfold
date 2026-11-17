# BUDGET_PROJECT.md — Budget-Aware Multi-Agent Orchestrator (working name: `agentfold-budget`)

> Companion to `PROJECT.md` (agentfold). This layer sits ON TOP of the existing
> agentfold package and reuses its budgeted client, pricing table, FakeLLM, and
> bench harness. Hand this file to the coding agent at the start of every session.
> Work ONE phase at a time. Do not start a phase until the previous phase's
> acceptance tests pass.

## 1. What we are building

An orchestration layer that, given a **fixed per-query cost budget B**, decides
which agents and which reusable multi-agent sub-workflows to invoke so as to get
the **most accuracy per dollar**. agentfold already makes each workflow cheaper
(one cached conversation); this layer decides *how to spend a capped budget across
agents* to maximize task success.

The two levers stack into one pitch for AI agencies:
- **Compile** (agentfold): stop re-paying for repeated context.
- **Orchestrate under budget** (this layer): spend a fixed per-query budget where
  it actually raises answer quality, instead of a flat workflow that over- or
  under-spends.

**The real overlap:** each reusable sub-workflow ("collaboration module" below) is
itself a multi-agent workflow, so agentfold compiles it into one cached
conversation. Cheaper modules → more budget headroom → more accuracy per dollar.

### Source idea (be honest about it)
Paper: *AGENT\*: Optimizing Test-Time Compute for Multi-Agent Systems with
Modularized Collaboration* (ICLR 2026 submission, double-blind). What it actually
proposes — and what we must NOT overclaim:

- **Setting:** orchestrator–worker multi-agent system (ReAct orchestrator). At each
  step the orchestrator picks an action α = (agent-or-module, subtask); each action
  has a token cost; cumulative cost must stay ≤ B. Metric is **Acc@B** (accuracy
  under budget).
- **Collaboration modules:** m = (S, κ) — a subset S of agents plus a coordination
  strategy κ (e.g. ensemble, pipeline). The action space becomes A′ = base agents ∪
  modules. Collaboration = a function-calling choice for the orchestrator.
- **Self-play reflection:** modules and average per-action cost estimates are
  auto-induced from trajectories on a small validation set (the paper used the
  first 30 questions, 5 rounds, ~1 module per round). Cost is approximated by
  averaging across observed subtasks — an explicit relaxation.
- **Dual-level planning (A\*-like):** f(α) = g(α) + h(α). g = short-term
  self-consistency over K sampled candidate actions; h = long-term budget
  feasibility from *symbolic* speculative trajectories (module-level rollouts that
  invoke no agents), filtering out continuations that would exceed the remaining
  budget. Pick argmax f.
- **Evidence and caveats:** tested on only GAIA and BrowseComp-Plus; absolute
  accuracies are low (~16–48%); gains over a plain **Budget-Aware Prompt** baseline
  (just telling the orchestrator the budget) are real but modest; long-term planning
  alone nearly matches the full dual-level system; cost is token-money only (no
  latency); no code released. Treat all of this as hypotheses to re-measure, not
  settled results.

**Therefore: the system must beat the cheap baselines — especially "just tell the
orchestrator its budget in the prompt" — at matched budgets, measured as Acc@B on a
held-out set. Never report a cost number without the accuracy it bought.**

## 2. Non-goals (v0.1)
- No new provider adapters — reuse agentfold's `llm/`.
- No training; modules are induced by reflection, not learned weights.
- No multi-tenant service or dashboard.
- Not a replacement for agentfold's compiler; modules are compiled BY it.
- Latency optimization is out of scope (cost = tokens × price, as in the paper).

## 3. Hard rules for the coding agent
1. Reuse agentfold's infrastructure. Modules and agents call existing runners; do
   NOT fork the LLM layer.
2. **Cost safety:** every LLM call — orchestrator, candidate sampling, agents,
   modules, and self-play reflection — goes through `agentfold.llm.client`
   (`BudgetedClient`) and is logged to `runs/*.jsonl`. The per-query budget B is
   enforced on cumulative cost; exceeding it stops the run. The orchestrator's own
   planning tokens count against nothing being "free".
3. Tests must not call real LLMs by default. Use `FakeLLM`. Real-API tests are
   `@pytest.mark.live`, skipped unless `--live`.
4. Python 3.11+, type hints, `pytest`, `ruff`, `mypy`. Commit after each passing phase.
5. No API keys in the repo. Env vars only.
6. Do not claim success without running the tests and showing the output.
7. Do not weaken or delete a test to make it pass. If a test seems wrong, stop and ask.
8. Keep it small: plain dataclasses and functions over frameworks.
9. Every result reports **Acc@B** — accuracy achieved while staying under budget B —
   never cost alone.

## 4. Repo layout (extends agentfold/)
```
agentfold/
  budget/
    __init__.py
    modules.py       # CollaborationModule (S, κ); compiled via agentfold
    orchestrator.py  # ReAct orchestrator over action space A' = agents ∪ modules
    planning.py      # dual-level: short-term g (self-consistency) + long-term h (speculation)
    selfplay.py      # self-play reflection: induce modules + cost estimates
    costs.py         # per-action average-cost table (from self-play)
    run.py           # `agentfold budget` CLI + Acc@B runner
  bench/
    budget_bench.py  # Acc@B vs baselines (reuses bench harness + graders)
tests/
  test_budget_*.py
docs/
  budget_phase0.md   # headroom survey (is budget underused? does accuracy rise with B?)
  budget_phase1.md   # baselines measurement (the numbers to beat)
```

## 5. The contract (do not change without asking)
```python
from dataclasses import dataclass, field
from typing import Callable, Any

@dataclass(frozen=True)
class Agent:
    id: str
    run: Callable[[str], Any]      # subtask -> output (one worker agent)

@dataclass(frozen=True)
class CollaborationModule:
    id: str
    members: tuple[str, ...]       # S: agent ids this module coordinates
    strategy: str                  # κ: "ensemble" | "pipeline" | ...
    run: Callable[[str], Any]      # subtask -> output; compiled by agentfold

@dataclass
class Action:
    target: str                    # an agent id or a module id (from A' = A ∪ M)
    subtask: str
    est_cost_usd: float            # from the self-play cost table

@dataclass
class BudgetState:
    total_usd: float               # B
    spent_usd: float
    @property
    def remaining(self) -> float: ...

# Orchestrator picks argmax f(α) = g(α) + h(α) over K candidates, subject to
# est_cost keeping cumulative spend <= B. Must never exceed B.
```

## 6. Phases and acceptance tests

### Phase 0 — Headroom survey (no product code)
On a GRADED task set (reuse agentfold bench workflows + GAIA-style QA with
automatic graders), run the agency's existing flat workflow and plain ReAct at
several budgets. Record Acc@B and actual cost at each budget.
**Produce `docs/budget_phase0.md`:** does accuracy rise as budget grows, and is the
budget underutilized (cost plateauing below B)? That gap is the headroom.
**Decision gate (human):** if accuracy is already flat in budget AND the budget is
fully used, there is little to win — stop or rethink.

### Phase 1 — Baselines measurement (the numbers to beat)
Implement the **Acc@B harness** and measure: fixed workflow, ReAct, ReAct+Best-of-N,
ReAct+Iterative-Verification, and **Budget-Aware Prompt** (orchestrator simply told
its remaining budget in the prompt — the cheap trick that must be beaten).
**Produce `docs/budget_phase1.md`:** Acc@B per method across budgets, with
Budget-Aware Prompt flagged as the bar.
**Decision gate (human):** if Budget-Aware Prompt already captures most of the
achievable gain, a full planner isn't worth building — stop. This is the real
go/no-go.

### Phase 2 — Collaboration modules
Implement `modules.py`: `CollaborationModule(S, κ)` as a callable, added to the
action space. Each module is **compiled by agentfold** into one cached conversation
(the overlap). Start with 2–3 hand-written modules (ensemble, pipeline).
**Tests (FakeLLM):**
- A module runs end to end and returns an output.
- Its internal multi-agent calls are compiled/cached via agentfold and logged.
- The orchestrator can invoke either a base agent or a module.

### Phase 3 — Self-play reflection
Implement `selfplay.py`: run trajectories on a small validation set, log
agents/subtasks/outputs/costs, build the per-action average-cost table (`costs.py`),
and have an LLM abstract recurring successful patterns into new modules.
**Tests:**
- Produces a cost table covering every agent and module.
- Induces at least one valid module from seeded recurring trajectories.
- All self-play LLM calls go through `BudgetedClient` and are logged.

### Phase 4 — Dual-level planning orchestrator
Implement `planning.py` + `orchestrator.py`: sample K candidate actions; score
short-term g by self-consistency; score long-term h by symbolic speculative
trajectories filtered against the remaining budget; pick argmax f = g + h; execute;
repeat until solved or budget exhausted.
**Tests (FakeLLM):**
- Cumulative cost NEVER exceeds B (hard invariant).
- A candidate whose speculative continuations all exceed the budget is not chosen.
- Ablation hooks: short-term-only, long-term-only, and dual all runnable.
- Budget cap also enforced by `BudgetedClient` as a backstop.

### Phase 5 — Acc@B benchmark vs baselines (gated)
`budget_bench.py` runs the orchestrator against all Phase 1 baselines on a held-out
graded set, across the same budget grid, reporting Acc@B, actual cost, and budget
utilization.
**Done when:** `docs/budget_results.md` shows the orchestrator beats **Budget-Aware
Prompt** at matched budgets on accuracy, net of its own planning overhead; and the
ablation shows whether short-term planning adds anything over long-term alone
(report honestly — the paper found the gap small).

### Phase 6 — Integration + packaging
`agentfold budget <workflow> --budget 0.3` in the existing CLI; README section;
worked example showing compile-saving and budget-orchestration stacked; CI; version
bump.
**Tests:** CLI smoke test on a FakeLLM workflow produces an Acc@B report.

### Phase 7 — Launch material (human-led)
Extend the `analyze` audit to report budget headroom ("your flat workflow leaves
X% of budget unused / overspends on easy queries"). Write-up with real Acc@B
numbers including cases where planning did NOT beat the prompt baseline. Update
landing page: "two ways we get more out of your agent budget."

### Phase 8 — Optional extensions (only if Phase 5 clears the gate)
- More self-play rounds / a larger module library if headroom remains.
- Per-agent heterogeneous model costs (cheap vs expensive workers) in the cost table.
- Latency alongside cost, if an agency asks for it.

## 7. Working agreement per session
1. Read this file, `PROJECT.md`, and `git log` first.
2. State which phase and which acceptance test you are working on.
3. Write tests first, then code, then run the tests and show the output.
4. Report every result as Acc@B — accuracy with the cost that bought it — never cost alone.
5. Summarize what changed, what's untested, and any assumption. Ask before changing
   the contract (Section 5) or scope.
```
