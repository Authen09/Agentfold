# Route Phase 0 — Headroom survey

**Question this phase answers:** on a labeled task set, how often does a CHEAP model
already match a FULL model's answer quality? That fraction is the *savings headroom*
for a per-query router — if it's high, most queries can be served cheap with no
quality loss; if it's low (< ~20%), per-query routing can't save much and we stop.

## Method

- **Tiers (v0.1):** CHEAP = `claude-haiku-5-5`, FULL = `claude-sonnet-5-5`, each a
  single pass. This is the cleanest cheap-vs-full contrast; sample-count and
  multi-agent tiers are deferred to later phases.
- **Task set:** `docs/route_qa.jsonl` — 24 short-answer questions (8 easy, 8 medium,
  8 hard), each with a single gradeable reference answer.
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

**Real numbers: pending a live run.** Meaningful headroom requires real model
answers. Run it with the two real models (needs `ANTHROPIC_API_KEY`; ~48 calls,
well under a dollar):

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

## Results (live)

_To be filled by the live run._

| Metric | Value |
|---|---|
| CHEAP quality | _pending_ |
| FULL quality | _pending_ |
| **Headroom** (CHEAP matches FULL) | _pending_ |
| Needs FULL | _pending_ |
| Cost ratio (FULL / CHEAP) | _pending_ |

**By difficulty** (expected shape, to confirm): headroom high on easy, lower on hard.

## Decision gate (human)

- **Headroom ≥ ~20%** → proceed to Phase 1 (oracle + baselines).
- **Headroom < ~20%** → CHEAP is rarely good enough; per-query routing can't save
  much. Stop, or rethink the tiers (e.g. make CHEAP stronger, or FULL a multi-sample
  / multi-agent tier so the quality gap — and thus the routable set — is larger).
