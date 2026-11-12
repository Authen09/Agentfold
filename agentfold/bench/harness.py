"""Phase 1 measurement harness: original (separate calls) vs compiled (single
cached conversation), comparing tokens, USD, and latency.

Both modes pass ``cache=True`` so the baseline is treated fairly (it gets any
caching it naturally can). The difference is structural:

* **separate** — each step is an independent call. Each agent has its own system
  (role) prompt and re-receives the task + all prior step outputs as fresh input.
  Because each agent's prefix differs, the big shared context mostly cannot be
  reused from cache. This is the multi-agent baseline the source paper describes.

* **compiled** — one growing message list with a single stable system prefix;
  each step appends its instruction and the model's reply. The prefix is
  append-only, so each step after the first reads the prior turns from cache.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..llm.client import BudgetedClient
from ..llm.pricing import cost_breakdown
from ..llm.types import Usage
from .workflows import Workflow


def _parse_verdict(text: str) -> str:
    """Parse a judge reply into FIRST / SECOND / EQUAL / UNCERTAIN.

    Prefers an explicit ``VERDICT: <X>`` marker, so a model that reasons in prose
    first (Sonnet tends to) still yields a clean verdict instead of UNCERTAIN —
    the marker is read regardless of any keywords in the reasoning before it.
    Falls back to a lone bare keyword for terse replies.
    """
    up = text.upper()
    if "VERDICT:" in up:
        after = up.split("VERDICT:", 1)[1]
        best: str | None = None
        best_pos = len(after) + 1
        for tok in ("FIRST", "SECOND", "EQUAL"):
            pos = after.find(tok)
            if pos != -1 and pos < best_pos:
                best, best_pos = tok, pos
        if best is not None:
            return best
    hits = [tok for tok in ("FIRST", "SECOND", "EQUAL") if tok in up]
    return hits[0] if len(hits) == 1 else "UNCERTAIN"


def judge_quality(
    client: BudgetedClient,
    judge_model: str,
    task: str,
    baseline_out: str,
    compiled_out: str,
    rng: random.Random,
    *,
    label: str = "judge",
) -> str:
    """Compare baseline vs compiled final outputs; return one of
    'compiled_better' | 'equal' | 'compiled_worse' | 'uncertain'.

    The two answers are presented in a randomized order so the judge cannot favor
    a fixed position. Uses the BudgetedClient like every other LLM call.
    """
    compiled_is_first = rng.random() < 0.5
    first, second = (
        (compiled_out, baseline_out) if compiled_is_first else (baseline_out, compiled_out)
    )
    system = (
        "You are a strict evaluator comparing two answers to the same task. "
        "Judge overall quality: correctness, usefulness, completeness, concision. "
        "Your reply MUST BEGIN with a line of exactly 'VERDICT: FIRST', "
        "'VERDICT: SECOND', or 'VERDICT: EQUAL' (the verdict first, before any "
        "reasoning). You may add one short sentence after it, or nothing."
    )
    user = (
        f"TASK:\n{task}\n\n=== FIRST ANSWER ===\n{first}\n\n"
        f"=== SECOND ANSWER ===\n{second}\n\n"
        "Which answer is higher quality? Begin your reply with: "
        "VERDICT: FIRST | SECOND | EQUAL."
    )
    resp = client.call(
        model=judge_model,
        system=system,
        messages=[{"role": "user", "content": user}],
        cache=False,
        label=label,
    )
    verdict = _parse_verdict(resp.text)
    if verdict == "EQUAL":
        return "equal"
    if verdict == "UNCERTAIN":
        return "uncertain"
    compiled_won = (verdict == "FIRST") == compiled_is_first
    return "compiled_better" if compiled_won else "compiled_worse"


@dataclass
class RunResult:
    """One execution of one workflow on one task, in one mode."""

    mode: str
    usage: Usage
    latency_s: float
    n_calls: int
    outputs: list[str] = field(default_factory=list)


def run_compiled(
    wf: Workflow, task: str, client: BudgetedClient, model: str
) -> RunResult:
    messages: list[dict] = []
    usage = Usage()
    latency = 0.0
    outputs: list[str] = []
    for i, step in enumerate(wf.steps):
        instruction = step.instruction.format(task=task)
        if i == 0:
            instruction = f"TASK:\n{task}\n\n{instruction}"
        messages.append({"role": "user", "content": instruction})
        resp = client.call(
            model=model,
            system=wf.system,
            messages=messages,
            cache=True,
            label=f"{wf.name}/compiled/{step.label}",
        )
        messages.append({"role": "assistant", "content": resp.text})
        usage = usage + resp.usage
        latency += resp.latency_s
        outputs.append(resp.text)
    return RunResult("compiled", usage, latency, len(wf.steps), outputs)


def run_separate(
    wf: Workflow, task: str, client: BudgetedClient, model: str, *, cache: bool = False
) -> RunResult:
    """Naive multi-agent baseline: each step is an independent call that
    re-sends the task + all prior outputs as fresh input.

    ``cache`` defaults to False for a *fair* baseline: these per-agent prefixes
    diverge, so caching them only incurs cache-write premiums that are never read
    back (it makes the baseline more expensive, not less). Set True only to study
    that (worse) variant.
    """
    usage = Usage()
    latency = 0.0
    prior: list[tuple[str, str]] = []
    outputs: list[str] = []
    for step in wf.steps:
        ctx = f"TASK:\n{task}\n"
        for label, out in prior:
            ctx += f"\n[{label}]:\n{out}\n"
        ctx += "\n" + step.instruction.format(task=task)
        # Each agent is its own call with its own role system prompt.
        step_system = f"{wf.system}\n\nYou are the '{step.label}' step."
        resp = client.call(
            model=model,
            system=step_system,
            messages=[{"role": "user", "content": ctx}],
            cache=cache,
            label=f"{wf.name}/separate/{step.label}",
        )
        prior.append((step.label, resp.text))
        usage = usage + resp.usage
        latency += resp.latency_s
        outputs.append(resp.text)
    return RunResult("separate", usage, latency, len(wf.steps), outputs)


@dataclass
class ModeSummary:
    mode: str
    usage: Usage
    input_cost_usd: float
    output_cost_usd: float
    latency_s: float
    n_runs: int
    n_calls: int

    @property
    def cost_usd(self) -> float:
        return self.input_cost_usd + self.output_cost_usd

    @property
    def cost_per_run(self) -> float:
        return self.cost_usd / self.n_runs if self.n_runs else 0.0


@dataclass
class Comparison:
    workflow: str
    model: str
    n_examples: int
    trials: int
    separate: ModeSummary
    compiled: ModeSummary
    quality: dict[str, int] = field(default_factory=dict)

    @property
    def n_judged(self) -> int:
        return sum(self.quality.values())

    @property
    def quality_no_loss_pct(self) -> float:
        """Share of judged examples where compiled did NOT lose quality
        (compiled_better + equal), over all judged."""
        n = self.n_judged
        if not n:
            return 0.0
        ok = self.quality.get("compiled_better", 0) + self.quality.get("equal", 0)
        return 100.0 * ok / n

    @property
    def cost_savings_pct(self) -> float:
        """Total-cost savings (input + output). Note: output-token differences
        between modes are a confound; see input_cost_savings_pct for the clean
        caching metric."""
        s = self.separate.cost_usd
        return 100.0 * (s - self.compiled.cost_usd) / s if s else 0.0

    @property
    def input_cost_savings_pct(self) -> float:
        """Input-side cost savings only — the clean measure of the caching effect,
        free of output-token confounds."""
        s = self.separate.input_cost_usd
        return 100.0 * (s - self.compiled.input_cost_usd) / s if s else 0.0

    @property
    def input_token_savings_pct(self) -> float:
        """Reduction in full-price (uncached) input tokens, compiled vs separate."""
        s = self.separate.usage.input_tokens
        c = self.compiled.usage.input_tokens
        return 100.0 * (s - c) / s if s else 0.0


def compare(
    wf: Workflow,
    client: BudgetedClient,
    model: str,
    *,
    n_examples: int,
    trials: int = 1,
    reset_cache_between_examples: bool = True,
    judge: bool = False,
    judge_model: str | None = None,
    judge_seed: int = 0,
    output_sink: list[dict[str, str]] | None = None,
) -> Comparison:
    """Run both modes over n_examples x trials and aggregate.

    ``reset_cache_between_examples`` matters only for FakeLLM (clears its
    simulated cache so each example starts cold); the real provider ignores it.

    ``output_sink`` (if given) receives one record per example with the task and
    both modes' final outputs, so a separate pass can re-judge the *same* outputs
    with a different (e.g. stronger, independent) judge model — isolating the
    judge as the only variable. These records carry model content, so callers
    must persist them outside the counts-only budget log.
    """
    tasks = wf.dataset[:n_examples]
    acc: dict[str, dict[str, float]] = {
        m: {"in_cost": 0.0, "out_cost": 0.0, "latency": 0.0, "runs": 0.0, "calls": 0.0}
        for m in ("separate", "compiled")
    }
    usages: dict[str, Usage] = {"separate": Usage(), "compiled": Usage()}
    quality: dict[str, int] = {
        "compiled_better": 0, "equal": 0, "compiled_worse": 0, "uncertain": 0
    }
    rng = random.Random(judge_seed)
    jmodel = judge_model or model

    for _ in range(trials):
        for task in tasks:
            _maybe_reset(client, reset_cache_between_examples)
            sep = run_separate(wf, task, client, model)
            _maybe_reset(client, reset_cache_between_examples)
            comp = run_compiled(wf, task, client, model)
            for res in (sep, comp):
                usages[res.mode] = usages[res.mode] + res.usage
                in_cost, out_cost = cost_breakdown(model, res.usage, client.prices)
                acc[res.mode]["in_cost"] += in_cost
                acc[res.mode]["out_cost"] += out_cost
                acc[res.mode]["latency"] += res.latency_s
                acc[res.mode]["runs"] += 1
                acc[res.mode]["calls"] += res.n_calls
            if sep.outputs and comp.outputs:
                if output_sink is not None:
                    output_sink.append(
                        {
                            "workflow": wf.name,
                            "task": task,
                            "baseline_out": sep.outputs[-1],
                            "compiled_out": comp.outputs[-1],
                        }
                    )
                if judge:
                    verdict = judge_quality(
                        client, jmodel, task, sep.outputs[-1], comp.outputs[-1], rng,
                        label=f"{wf.name}/judge",
                    )
                    quality[verdict] += 1

    def summ(mode: str) -> ModeSummary:
        a = acc[mode]
        return ModeSummary(
            mode=mode,
            usage=usages[mode],
            input_cost_usd=a["in_cost"],
            output_cost_usd=a["out_cost"],
            latency_s=a["latency"],
            n_runs=int(a["runs"]),
            n_calls=int(a["calls"]),
        )

    return Comparison(
        workflow=wf.name,
        model=model,
        n_examples=len(tasks),
        trials=trials,
        separate=summ("separate"),
        compiled=summ("compiled"),
        quality=quality if judge else {},
    )


def _maybe_reset(client: BudgetedClient, enabled: bool) -> None:
    if not enabled:
        return
    reset = getattr(client.provider, "reset_cache", None)
    if callable(reset):
        reset()
