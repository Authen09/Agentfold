# Route Phase 0 — Headroom survey

**Question this phase answers:** on a labeled task set, how often does a CHEAP model
already match a FULL model's answer quality? That fraction is the *savings headroom*
for a per-query router — if it's high, most queries can be served cheap with no
quality loss; if it's low (< ~20%), per-query routing can't save much and we stop.

## Method

- **Tiers (v0.1):** CHEAP = `claude-haiku-5-5`, FULL = `claude-sonnet-5-5`, each a
  single pass. This is the cleanest cheap-vs-full contrast; sample-count and
  multi-agent tiers are deferred to later phases.
- **Task set:** `docs/route_qa.jsonl` — 24 short-answer questions (6 easy, 8 medium,
  10 hard); the hard items are multi-step reasoning problems (break-even, work-rate,
  clock angle, units-digit, etc.) chosen to try to separate the tiers. Each has a
  single gradeable reference answer.
- **Grader:** `qa_correct` (deterministic). Numeric references must appear as a
  standalone number token in the answer (so "40" matches "40 km/h" but not "140");
  text references must appear in the normalized answer. No LLM judge — the grade is
  reproducible.
- **Cost:** every call goes through `BudgetedClient`; CHEAP and FULL spend are
  measured separately, so each quality number has a cost beside it (hard rule #9).
- **Harness:** `agentfold/bench/route_survey.py::run_survey`.

**Definitions**

- `cheap_quality` / `full_quality` — fraction each tier gets right.
- `needs_full` — fraction where FULL is right **and** CHEAP is wrong (the queries a
  router must escalate).
- `headroom` — fraction where CHEAP loses nothing vs FULL (`= 1 − needs_full`). This
  is the survey's headline.

## Status

**Harness: offline-proven.** `tests/test_route_survey.py` validates the grader and
the headroom/needs-full arithmetic against a scripted provider with known
correctness (7 tests, green), and the pipeline has been run end-to-end over all 24
real items under `FakeLLM` (which proves it executes — FakeLLM answers are hashes, so
its quality numbers are meaningless and are not reported here).

**Real numbers: collected 2026-11-15 (live).** Results below. To reproduce (needs
`ANTHROPIC_API_KEY`; 48 calls, cost ~$0.004, well under a dollar):

```python
from agentfold.bench.route_survey import run_survey
from agentfold.bench.metrics import load_dataset
from agentfold.llm.client import BudgetedClient
from agentfold.llm.anthropic import AnthropicProvider

def mk():
    return BudgetedClient(AnthropicProvider(), max_usd=1.00)

res = run_survey(
    load_dataset("docs/route_qa.jsonl"),
    make_client=mk, cheap_model="claude-haiku-5-5", full_model="claude-sonnet-5-5",
)
print(res.as_dict())
```

## Results (live, 2026-11-15)

CHEAP = `claude-haiku-5-5`, FULL = `claude-sonnet-5-5`, 24 items, single pass each.

| Metric | Value |
|---|---|
| CHEAP quality | 0.958 (23/24) |
| FULL quality | 0.958 (23/24) |
| **Headroom** (CHEAP matches FULL) | **1.00** |
| Needs FULL (FULL right, CHEAP wrong) | **0.00** |
| Cost ratio (FULL / CHEAP) | 20.1× |
| CHEAP spend | $0.000175 |
| FULL spend | $0.003504 |

**By difficulty** — headroom was total at every level; there was no routable slice
anywhere:

| Difficulty | n | CHEAP right | FULL right | needs_full | headroom |
|---|---|---|---|---|---|
| easy | 6 | 5 | 5 | 0 | 6/6 |
| medium | 8 | 8 | 8 | 0 | 8/8 |
| hard | 10 | 10 | 10 | 0 | 10/10 |

**Caveat — the one "miss" is a grader artifact, not a model error.** Both tiers
answered item `e4` (symbol for water) as `H₂O` with a Unicode subscript `₂`; the text
grader normalizes to `h₂o`, which does not contain the token `h2o`, so both are scored
wrong *identically*. True quality is effectively 24/24 for both tiers, and because both
fail the same item it does not move headroom. (Left unfixed on purpose: fixing the
grader here would be scope creep and does not change the decision.)

## Decision gate (human)

- **Headroom ≥ ~20%** → proceed to Phase 1 (oracle + baselines).
- **Headroom < ~20%** → CHEAP is rarely good enough; per-query routing can't save
  much. Stop, or rethink the tiers (e.g. make CHEAP stronger, or FULL a multi-sample
  / multi-agent tier so the quality gap — and thus the routable set — is larger).

### Recorded decision (2026-11-15): DO NOT PROCEED on this task set — rethink tiers

Headroom came back at **1.00** and `needs_full` at **0.00**: CHEAP matched FULL on
every item. Read literally, headroom ≥ 20% says "proceed" — but that gate was written
assuming headroom lands in a middling range (some queries CHEAP-ok, some FULL-only).
The degenerate `needs_full = 0` case is the *opposite* signal: there is **no query the
router would ever escalate**, so always-CHEAP already ties always-FULL at ~1/20th the
cost. A per-query router **cannot beat always-CHEAP** here, because always-CHEAP is
already optimal. There is nothing to route.

This lands in the **"rethink the tiers"** branch — reached for the inverse reason the
doc anticipated: on this task set CHEAP (Haiku 5.5) is *too strong*, not too weak. Even
the rebuilt multi-step hard items did not separate the tiers.

**The real blocker is the task set, not the router.** A meaningful router experiment
needs a graded set with a genuine `needs_full` slice — queries where CHEAP demonstrably
fails but FULL succeeds. Options before any Phase 1:
1. **Harder, tier-discriminating tasks** (GAIA / BrowseComp / GSM-hard / domain-expert
   QA / tool-use), not short trivia + arithmetic.
2. **Widen the tier gap** — CHEAP = a smaller/older/cheaper model so it genuinely fails
   a measurable fraction that FULL recovers.

> Note: this is the same finding the `agentfold-budget` evaluation board reached
> independently — the missing piece across both companion projects is a **discriminating
> graded task set**, not the orchestration/routing machinery. Resolve that first.

---

## Follow-up: mixed-reasoning task set via the shared harness (2026-11-17)

Acting on "rethink the tiers", we built the shared, tier-discriminating task set the
"resolve that first" note called for: `agentfold/bench/tasksets.py` loads established
reasoning benchmarks from the HuggingFace Hub and normalizes them to one gradeable
`Task` shape (kind = mc | numeric | text). The default mixed blend spans difficulty for
a routable gradient — **GSM8K** (numeric), **BBH** (reasoning MC), **MMLU-Pro** (hard
graduate MC). `run_survey` grades per-kind via the additive `example_grader` hook.

Re-ran the headroom survey over **119 mixed items** (40 GSM8K / 39 BBH / 40 MMLU-Pro),
CHEAP = `claude-haiku-5-5` vs FULL = `claude-sonnet-5-5`, 238 live calls, cost ~$0.11.

| Metric | Toy set (2026-11-15) | **Mixed set (2026-11-17)** |
|---|---|---|
| CHEAP quality | 0.958 | **0.672** |
| FULL quality | 0.958 | **0.824** |
| Headroom | 1.00 | 0.798 |
| **Needs FULL** | **0.00** | **0.202** |
| Cost ratio (FULL/CHEAP) | 20.1× | 22.6× |
| Total spend | ~$0.004 | ~$0.113 |

**By source:** GSM8K `needs_full` 12/40 (30%), MMLU-Pro 8/40 (20%), BBH 4/39 (10%) —
the multi-step arithmetic discriminated the tiers most.

**Oracle headroom.** `cheap-right-or-full-right` = 0.874, `both-wrong` = 0.126. A
perfect-foresight router (serve CHEAP, escalate only the ~20% CHEAP gets wrong that FULL
gets right) could reach **~0.87 quality — above always-FULL's 0.82 — at ~1/5 the cost**,
because ~5% of items are ones CHEAP gets right and FULL gets wrong. There is now a
genuine routable gap for a predictor to chase.

### Recorded decision (2026-11-17): PROCEED to router Phase 1

`needs_full ≈ 20%` (vs 0% on the toy set) clears the headroom gate for real. The task
set discriminates the tiers and an oracle beats both always-CHEAP and always-FULL. The
blocker that stopped both companions — no discriminating graded task set — is resolved
by the shared harness (`bench/tasksets.py`). Next: router Phase 1 (oracle + baselines)
to measure how much of the oracle gap a real predictor captures, and whether it beats
the cheap "escalate on low confidence" baseline.

**Caveat — absolute quality is noisy (under-estimated); harden before trusting Acc.**
The MC grader extracts the first standalone A–J letter; on hard items the models reason
instead of emitting a bare letter, so a stray capital (e.g. the "C" in "C-14", or a
variable name) can be grabbed as the answer and score a correct response wrong. This
deflates both tiers' measured quality and makes `needs_full` likely an *under*-estimate
of the true routable slice. The go/no-go signal (`needs_full` ≫ 0) is robust to this;
the absolute Acc values are not yet. **First task of Phase 1:** harden MC grading
(prefer a letter after "answer"/the final letter, or constrain decoding) and re-measure.
