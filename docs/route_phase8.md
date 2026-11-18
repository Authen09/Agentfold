# agentfold-route — Phase 8: Verifier recalibration (closed-loop)

**Status:** complete · **Result: NEGATIVE** — graded self-confidence does **not** beat the Phase-5 binary cascade.
**Date:** 2026-11-18 · **Live spend:** $0.005 (one scoring call per item, reusing Phase-5 records)

> Phase 8 (ROUTER_PROJECT.md §8) is the closed-loop step, unlocked because Phase 5 cleared the
> gate: log escalation outcomes and recalibrate the verifier to cut the over-escalation (Phase 5
> sent 58% to FULL vs the oracle's 21%). We tried the obvious lever — a **graded** 0–100 confidence
> verifier plus a **learned escalation threshold** — and measured it honestly on a held-out split.

## What we did

- Added a graded verifier (`make_scored_verifier`): the cheap model rates 0–100 how confident it is
  that its own answer is correct; the cascade escalates below a threshold.
- `calibrate_threshold` picks the cheapest threshold holding quality ≥ 0.97 × FULL, fit on logged
  (score, cheap-correct, full-correct) tuples.
- Reused the Phase-5 records (stored cheap/full correctness + costs + cheap answers) and only added
  one scoring call per item (**$0.005 total**). Calibrated on a seeded TRAIN half, reported on the
  held-out TEST half.

## Result — the recalibration did not help (it hurt)

Calibrated threshold (train) = **88**.

| split | strategy | quality | cost | full-rate |
|---|---|---|---|---|
| **TEST** (n=60) | binary cascade (Phase 5) | 0.900 | $0.0415 | 63% |
| | calibrated (Phase 8) | 0.900 | **$0.0503** | **82%** |
| **FULL** (n=119) | binary cascade (Phase 5) | 0.882 | $0.0782 | 58% |
| | calibrated (Phase 8) | 0.874 | **$0.0999** | **82%** |

The calibrated cascade escalates **more** (82%), costs **more**, and does **not** improve quality —
the opposite of the goal.

## Why: the self-confidence signal doesn't separate correctness

Mean confidence score for answers the cheap model got **right = 26.4** vs **wrong = 19.2**, and the
**median is 5 for both**. Most scores pile up near 0 (the cheap model is badly under-confident) and
the tiny right-vs-wrong gap means no threshold cleanly separates the cases. To hold 97% quality the
calibrator must escalate almost everything (82%). The Phase-5 binary "YES/NO, is this correct?"
prompt is, empirically, a **better** escalation trigger than the model's own 0–100 number.

## Conclusion

- **The Phase-5 binary cascade remains the recommended router** (full quality, 27% cheaper). Phase 8
  recalibration is a dead end *with this signal*.
- **Threshold tuning was never the real lever** — the ceiling is set by signal quality, and
  cheap-model self-report is too weak. Chasing the oracle's 21% escalation needs a genuinely better
  confidence signal, e.g.: token-logprob confidence, a *different/stronger* verifier model (not the
  same cheap model grading itself), or a small learned classifier combining features + the binary
  verdict + agreement across samples. That is the honest future-work direction (a new experiment,
  not a tweak).
- The graded verifier + calibration code stays as reusable infrastructure; it is sound (the result
  is about the signal, not the code).

## Provenance

- `agentfold/route/verifier.py` (`make_scored_verifier`), `agentfold/route/calibrate.py`
  (commit `2d76fa5`); +4 offline tests.
- Scores `docs/route_phase8_scores.jsonl` (id + score + correctness + costs; no dataset content),
  reproducer `docs/analyze_route_phase8.py` (reproduces the table + split from the committed files).
- Suite green: 257 passed / 4 skipped, ruff + mypy clean.
