# Outreach copy — agentfold (compile + route)

Target: teams running multi-agent / LangGraph workloads in production with real LLM bills
(AI agencies, AI-native startups, platform teams). The hook is the **free audit** — a concrete
number about *their* workload, not a pitch. Lead with honesty; the "where it doesn't help"
story is a feature, not a bug.

Rules of thumb: one ask per message, name a number, make the first reply cheap (the audit is
self-serve). Never claim a saving you haven't measured on their data.

---

## 1. Cold email (engineering lead)

**Subject:** cutting your agent LLM bill — a 2-minute audit

Hi [name],

I built an open-source tool, agentfold, that finds two kinds of waste in multi-agent /
LangGraph workloads:

1. **Repeated context** — every node re-sends the same history; folding the workflow into one
   cached conversation removes that.
2. **Over-powered queries** — most queries don't need your biggest model; a per-query router
   runs a cheap model and escalates only when a check says it's unsure.

On a public mixed-reasoning benchmark the router held **full-model quality at ~27% lower cost**
(and I'm upfront about where it *didn't* help). I'd love to run the free audit on a sample of
your real queries — it reports, for your workload, how much each lever would save before you
change a line of code.

Want me to send the one-liner, or can I point you at it? No commitment either way.

[your name] · [repo link]

---

## 2. Short DM (LinkedIn / X)

Built an open-source tool that audits multi-agent LLM cost: how much you'd save by (a) folding
repeated context into one cached run and (b) routing easy queries to a cheap model. On a public
benchmark the router kept full quality at ~27% less cost. Happy to run the free audit on a
sample of your queries — interested?

---

## 3. Show HN / Reddit (r/LocalLLaMA, r/LLMDevs)

**Title:** agentfold – audit and cut multi-agent LLM cost (compile + route), with the honest nulls

I kept paying for two kinds of waste in agent workloads and built a tool to measure both:

- **Compile:** fold a LangGraph workflow into one cached conversation so nodes stop re-sending
  the same context.
- **Route:** per query, run a cheap model and escalate to the big one only when a cheap
  self-check is unsure.

Measured on a 119-item mixed-reasoning set (Haiku vs Sonnet): the cascade router held
**full-model quality at 26.9% lower cost** and beat a naive length heuristic, clearing a quality
gate (≥97% of full quality). Bootstrap CI on the saving excluded zero.

I also kept the experiments that **failed**, because a cost tool you can't trust is useless:
a naive "long query → big model" rule doesn't work; the router over-escalates (captures ~39% of
the theoretical ceiling); grading the cheap model's own confidence to fix that made it *worse*;
and a separate budget-aware planner lost to a one-line prompt, so I didn't build it.

Free self-serve audit: `agentfold analyze your_graph --route-dataset sample.jsonl` reports both
headrooms on your own queries. Repo: [link]. Feedback (especially "this is wrong because…")
very welcome.

---

## 4. Thread reply (someone complaining about LLM / agent cost)

Two things that cut this a lot in practice: (1) if it's multi-agent, you're probably re-sending
the same context every node — folding it into one cached conversation kills that; (2) most
queries don't need your top model — a cheap-first-then-escalate router held full quality at ~27%
less cost in my tests. I open-sourced a tool that measures both on your own workload if useful:
[link].

---

## Follow-up / audit-result template

Ran the audit on your sample ([N] queries):

- **Compile headroom:** [X]% of your input cost is repeated context compiling would remove.
- **Routing headroom:** a cheap pass already matches your full model on [Y]% of these queries —
  that's your routing savings potential.
- Honest caveat: [where it won't help for them].

Want to see the full cascade benchmark (saving *with the quality number beside it*) on a bigger
sample?
