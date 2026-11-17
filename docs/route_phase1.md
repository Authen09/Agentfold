# Route Phase 1 — Oracle + baselines measurement

**Question this phase answers:** Phase 0 showed a real routable slice exists
(`needs_full ≈ 27%`). Phase 1 asks the *go/no-go* question for the whole project:
**how big is the best-case cost saving a per-query router could win (the oracle
ceiling), and does a dumb no-LLM heuristic already capture most of it?** If the oracle
barely beats always-FULL, or a naive length/keyword rule already grabs the saving, a
learned router isn't worth building.

This phase is measurement only — no product code (tiers/policy are Phase 2). It reuses
the Phase 0 survey data; nothing was re-spent.

## Data

`docs/route_survey_mixed.jsonl` — the 119 mixed items from the Phase 0 hardened re-run
(2026-11-17), one record per query carrying each tier's **measured** correctness and
**true per-call cost** (`cheap_usd` / `full_usd`, from the budgeted-client log
`runs/20261117T134408Z.jsonl`). The artifact was reconstructed from three authoritative
sources and cross-checked before commit: per-item correctness (hardened grader), true
per-item cost (the interleaved run log, per-tier sums matching `route_phase0.md`
exactly: cheap $0.004896 / full $0.10834), and the questions regenerated deterministically
via `load_mixed({gsm8k:40, bbh:40, mmlu_pro:40}, seed=0)`. Aggregates verified against
`route_phase0.md`: cheap 76/119 right, full 106/119 right, needs_full 32.

CHEAP = `claude-haiku-5-5`, FULL = `claude-sonnet-5-5`.

## Method

`agentfold/bench/route_baselines.py` computes, from the per-item data:

- **always-CHEAP / always-FULL** — the two trivial baselines the router must beat.
- **oracle** — the perfect per-query router: serve CHEAP whenever CHEAP is right,
  escalate to FULL otherwise. Best any router could do. Its cost at ≥ FULL quality is
  the **savings ceiling**.
- **naive length router** — escalate to FULL when the question is ≥ T characters
  (swept over T); a zero-LLM rule.
- **naive keyword router** — escalate when the question contains a compute signal word
  (`calculate`, `how many`, `total`, `solve`, …).
- **random frontier** — route to FULL independently with probability *f*. Quality and
  cost are both linear in *f* (the straight line from always-CHEAP to always-FULL). Any
  router that doesn't sit **above/left** of this line carries no usable signal.

**Cost model:** each strategy's cost is the exact sum of the real measured cost of
whichever tier it chose per item — no averaging, no fabrication (hard rule #9). Every
quality number has its cost beside it.

## Results (119 items)

| Strategy | Quality | Cost (total) | Cost / query | FULL rate | vs always-FULL |
|---|---|---|---|---|---|
| always-CHEAP | 0.639 (76/119) | $0.004896 | $4.11e-5 | 0% | −95.5% cost, **−25.2 pp quality** |
| always-FULL | 0.891 (106/119) | $0.108340 | $9.10e-4 | 100% | — (baseline) |
| **oracle** | **0.908 (108/119)** | **$0.059726** | **$5.02e-4** | 36.1% | **−44.9% cost, +1.7 pp quality** |

**The oracle strictly dominates always-FULL** — higher quality *and* 45% cheaper. It
serves 76 queries on CHEAP, escalates 32 that genuinely need FULL, and spends FULL on
11 futile queries no tier gets right (the `both-wrong` floor). That 45% at equal-or-better
quality is the ceiling a router chases.

### Naive heuristics capture almost none of the ceiling

**Length (representative sweep points):**

| Rule | FULL rate | Quality | Cost | Random @ same FULL-rate | Beats random? |
|---|---|---|---|---|---|
| len ≥ 150 | 0.975 | 0.874 | $0.1076 | q 0.884 / $0.1057 | no |
| len ≥ 250 | 0.739 | 0.815 | $0.0967 | q 0.825 / $0.0814 | no |
| len ≥ 300 | 0.521 | 0.765 | $0.0818 | q 0.770 / $0.0588 | no |
| len ≥ 400 | 0.378 | 0.714 | $0.0609 | q 0.734 / $0.0440 | no |
| len ≥ 500 | 0.193 | 0.681 | $0.0437 | q 0.687 / $0.0249 | no |

Across the **entire** threshold grid the length router never beats the random line — at
matched FULL-rate its quality is at or below random and its cost is higher. Question
length carries essentially **no signal** about which queries need FULL (long ≠ hard: a
10-option MMLU-Pro stem is long whether easy or hard). To hold always-FULL quality it must
route ~everything to FULL → **0% of the oracle ceiling captured.**

**Keyword:** FULL rate 0.454, quality **0.782**, cost **$0.0525** vs random-at-same-rate
0.753 / $0.0518 — it beats random by only **+2.9 pp** quality. It carries *some* signal
(compute words ≈ GSM8K, which needs FULL most), but it lands far short of the oracle
frontier (0.782/$0.052 vs the oracle's 0.908/$0.060) and well below always-FULL quality.

## Decision gate (human)

- **Oracle saving over always-FULL small** → stop.
- **Naive heuristic already captures most of it** → a learned router isn't worth building,
  stop.
- **Otherwise** → a real gap exists; proceed to build the router (Phase 2+).

### Recorded decision (2026-11-17): PROCEED to Phase 2

Both gate conditions point the same way:

1. **The oracle ceiling is large.** A perfect router saves **44.9%** of always-FULL's
   cost *while improving quality* (0.908 vs 0.891). This is not a marginal saving.
2. **Naive heuristics do not capture it.** The length router is worthless (never beats
   random; 0% capture at equal quality). The keyword router beats random by only ~3 pp and
   stays far from the frontier. The achievable gap is almost entirely **unclaimed** by
   zero-effort rules.

So there is real, large headroom for a smarter (cascade / learned) router to chase, and
the dumb baselines leave it on the table. This is the project's genuine go/no-go and it
clears. **Next: Phase 2 — implement `tiers.py` / `policy.py` / `features.py`** (CHEAP/FULL
tiers over agentfold runners + a fixed-tier control policy), then Phase 3's cascade router,
which is the first real candidate to convert this ceiling into measured savings.

## Robustness checks (2026-11-17)

Added to keep the go/no-go from resting on a single point estimate. All offline, in
`route_baselines.py`, covered by tests.

**Bootstrap 95% CIs** (resample the 119 items with replacement, `n_boot=5000`, seed 0):

| Quantity | Point | 95% CI |
|---|---|---|
| Oracle saving vs always-FULL | 44.9% | **[32.8%, 59.2%]** |
| Quality gap (FULL − CHEAP) | 25.2 pp | **[16.8, 33.6] pp** |
| Oracle quality | 0.908 | [0.857, 0.958] |

The oracle saving's lower bound is still ~33% — the ceiling stays large under resampling.
The quality gap's CI excludes zero, so CHEAP is genuinely worse than FULL (there is
something to route), not a sampling fluke.

**Oracle cost sensitivity.** The 44.9% uses the fair convention (escalate the 11 futile
both-wrong queries to FULL, as a real low-confidence router would). The cost *floor* —
serving those CHEAP (same quality, lower cost) — is **62.6%**. So a perfect router's saving
is bracketed **[45%, 63%]**; 45% is the conservative figure.

**Naive heuristics, hardened.** Beyond length, I swept word-count and a length-OR-keyword
union and ran a strict test: does any rule **Pareto-beat** the random line at its own
escalation rate (higher quality *and* not higher cost)? **None does** — across the full
length (100–2000 chars), word-count (10–400 words) and keyword sweep, no naive rule beats
random by any quality margin at equal-or-lower cost. The keyword rule is the only one with a
faint signal (~+3 pp quality over the random line at equal cost) but it pays slightly more
than random at the same escalation rate and sits far below the oracle frontier. Conclusion
holds and is stronger: **zero-effort query features do not capture the ceiling.**

### Honest caveats

- **Quality ceiling, not perfection.** The oracle leaves 11/119 (9.2%) wrong because
  *neither* tier solves them; no router recovers those. "FULL quality" here is 0.891, not 1.0.
- **One sample per tier.** Each tier is a single pass; self-consistency / multi-sample
  tiers (a wider quality gap) are out of scope until Phase 8.
- **Single task mix, n=119.** The 45% ceiling is specific to this GSM8K/BBH/MMLU-Pro blend
  and sample (bootstrap 95% CI [33%, 59%], above). It is a headroom estimate, not a
  production SLA; Phase 5 re-measures a real router end-to-end with trials.
- **Artifact not yet self-validating.** `route_survey_mixed.jsonl` stores each tier's
  correctness *flag* and true cost, but not the raw model answer text (which survived only
  truncated in the run output), so the flags can't be re-graded offline from the artifact
  alone. They were cross-checked against `route_phase0.md` aggregates (and are locked by a
  test). Capturing raw answers for offline re-grading would need a ~$0.11 live re-run.
- **Oracle needs labels.** It peeks at correctness, so it is unbuildable — it bounds what
  a real router (which must *predict* difficulty, paying its own classifier cost) can reach.
