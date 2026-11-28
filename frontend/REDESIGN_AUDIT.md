# agentfold website redesign: Phase 1 audit and plan

Date: 2026-11-28. Scope: the marketing website only. No changes to the Python engine, gateway, CLI or benchmarks.

## 1. What exists today

**Frontend:** `frontend/site/` only: `index.html`, `styles.css`, `script.js` (commit `675f500`).
- Single page, light theme, Tailwind v4 browser CDN, no build step, no other dependencies.
- Sections: sticky nav with mobile menu, hero, compile results (6 filterable cards plus the full 10-row table with both judges and caveats), how it works (Compile / Route / Gateway), audit request form, footer.
- The audit form validates client-side but is **not connected to a backend** (`data-endpoint=""`). Its banner says so.
- Links: every internal anchor resolves. The only external-style link is GitHub, which is a `#` placeholder. No images; the favicon is inline SVG.
- Guarded by `tests/test_site_figures.py` (15 tests). Every figure must match `docs/phase1_final_verdict.md` exactly.

**Old console is gone.** `frontend/index.html` (cost-audit calculator plus the `events.jsonl` live dashboard), `frontend/README.md` and `frontend/example-workflow.json` were deleted from disk on 2026-11-28 at 17:51. They were never committed, so git cannot restore them. This matters because the brief's console direction overlaps with what that file did. If the deletion was accidental, check Time Machine.

**Preserve:** the honest results presentation (negative results shown as prominently as wins), the figures test, the accessibility work (focus rings, aria states, 375px with no overflow), and the audit form.

**Change:** positioning (two levers becomes a control plane), light to dark palette, single page to a small multi-page site, Tailwind CDN to a production CSS build.

## 2. Claims check: the brief vs the sources

| Claim | Status | Source and required context |
|---|---|---|
| Routing: 26.9% lower cost at full-model quality | ✅ verified | `docs/route_results.md`. 119-item mixed reasoning set (GSM8K, BBH, MMLU-Pro), Haiku 5.5 cheap / Sonnet 5.5 full, quality 0.882 for both, 95% CI on the saving **15.0–40.8%**, single trial. The verifier sends 58% of requests to the full model when the oracle needs only 21%. |
| Routing recalibration (Phase 8) | negative result | `docs/route_phase8.md`: a graded verifier cost *more*. The binary cascade stays the recommended router. This belongs on the benchmarks page. |
| Compile: ≈30% average input-cost saving, 9 of 10 cheaper | ✅ verified | `docs/phase1_final_verdict.md`. Use exact figures (+45.1%), not the README's rounded ones (+45%). |
| "390+ tests" | ✅ | README. Today's run: 411 passed, 8 skipped. |
| **Latency** | ❌ never measured | The gateway event log has no latency field. Streamed first-token latency equals the cascade latency (documented trade-off). The site must say "not measured", not stay silent. |
| **Install command** | ⚠️ not on PyPI | `docs/route_launch.md`. Use `pip install -e ".[gateway,anthropic,openai]"` from source. Never `pip install agentfold`. |
| Providers | ⚠️ split | Gateway: Anthropic, OpenAI, Gemini. Compile/bench/route CLI `--provider` accepts only `fake` or `anthropic`. |
| Frameworks | ✅ | Compile: LangGraph importer plus a CrewAI importer (sequential crews only). Gateway: any OpenAI-compatible client (README lists LangChain, LlamaIndex, CrewAI, n8n, Langflow). |
| GitHub URL | ❓ unverified | `pyproject.toml` lists `github.com/agentfold/agentfold`, but this repo has no git remote. Keep `#` until confirmed. |
| Budget-aware orchestrator | null result | `docs/budget_phase1.md`. Did not beat a one-line baseline. Optional "what didn't work" entry. |

**Brief copy that overstates today's product** (keep the idea, fix the tense or add a label):
- "Observe everything" and "Know exactly where your inference budget goes" describe planned observability in the present tense. Use them only as headlines of sections badged *Roadmap*.
- "Measuring execution quality across your AI stack": what exists today is gateway agreement sampling and `bench` quality gates. Suggested wording: "measuring the quality impact of every optimisation".
- PROJECT.md lists "no hosted service, no dashboard" as v0.1 non-goals. The site can present the platform pillars as direction; that does not change PROJECT.md's scope.

## 3. Pillar status (what each page will badge)

| Pillar | Live today | Planned / roadmap |
|---|---|---|
| 01 Intelligence & Routing | Cheap-first cascade; binary, heuristic and scored verifiers; cross-provider routes (Anthropic/OpenAI/Gemini); shadow and active modes; quality floor (`min_agreement`, `monitor_sample`); streaming; tool and multi-turn tool calls | A better escalation signal (Phase 8 showed self-confidence is too weak); shared controller state across replicas |
| 02 Workflow Optimisation | LangGraph and sequential-CrewAI importers; IR; `analyze` (Proposition 1 checks plus cost estimate); compile to a single-conversation runtime; per-node fallback; `bench --max-quality-drop` gate | Context optimisation beyond caching; more frameworks. Refused today: parallel fan-out, multi-model graphs, human-in-the-loop |
| 03 Observability & Analytics | **Partial:** per-call run logs (input, cached and output tokens plus USD); gateway `events.jsonl`; dashboard CLI with text and HTML output, per-key and time-window filters | Latency, unified traces, workflow-level analytics, a console UI |
| 04 Evaluation & Quality | **Partial:** `bench` quality gate; shadow cheap-vs-full agreement (configurable LLM judge); sampled agreement in active mode; offline re-judge tooling | Evaluation history, regression detection over time, dataset management, UI |
| 05 Governance & Compute | **Partial:** per-key monthly caps persisted in SQLite (`fail_open`/`reject`); per-key rate limits; hashed keys; process-wide `AGENTFOLD_MAX_USD`; each key bound to one route; self-hosting via Docker | Org and app budgets, model allowlists as policy, team permissions, audit logs, alerts |

## 4. Proposed information architecture

The brief's own rule is "do not create empty or misleading pages", so the IA is trimmed to what has real content.

**Nav:** Platform ▾ (Overview, Intelligent routing, Workflow optimisation, plus anchors to the three roadmap pillars) · Benchmarks · Developers ▾ (Quickstart, Gateway deploy, CLI, GitHub `#`) · **Get started**

| Page | Content |
|---|---|
| `index.html` | Brief sections 1–11, condensed. Each roadmap section carries a visible *Roadmap* badge. |
| `platform.html` | The 5 pillars with the live/partial/planned matrix above |
| `routing.html` | Cascade flow diagram (shadow vs active), config, honest limits |
| `compile.html` | Graph to one conversation, Proposition 1 checks, fallback, paper citation (Section 3.2, not OneFlow) |
| `benchmarks.html` | Research-report style: routing table with CI, all 10 compile rows with both judges, Phase 8 and budget null results, methodology, "latency: not measured" |
| `docs.html` | Quickstart using only real commands and config from README and `docs/gateway_deploy.md` |
| `get-started.html` | Developers: install from source. Teams: the existing audit form. |

**Dropped for now:** the 4 Solutions pages (no customers or evidence; replaced by one "Who it's for" block), API and SDK pages (there is no SDK; the API is the OpenAI-compatible endpoint, covered in docs), Blog, Tutorials and Research (no content; research is the paper citation plus benchmarks), Pricing (no commercial model).

## 5. Stack recommendation

- **Stay static HTML/CSS/vanilla JS; no React or Next.js.** This is a content site with no app state. Diagrams can be inline SVG with CSS animation, so React Flow and Recharts aren't needed.
- **Replace the Tailwind CDN with the Tailwind standalone CLI.** It's a single binary with no `node_modules` and emits one static CSS file. The CDN build is not meant for production and causes a flash of unstyled content.
- **Self-host Geist and Geist Mono** as woff2 (OFL licence), with no third-party font requests.
- **Shared header and footer:** duplicated across pages, with a test asserting they're identical.
- **Console:** stays a separate later project. The site only shows a preview labelled *illustrative*.

## 6. Design system direction (Phase 2)

- **Palette:** the brief's tokens (`#090B0F` background, `#11161D` surface, `#19212B` elevated, `#F2F5F8` text, `#9BA7B5` muted, `#28313C` border, `#5CE0B0` mint, `#7CA8FF` blue).
- **Added tokens:** danger (about `#F87171`) and warning (about `#FBBF24`). The benchmark results include losses, and the palette has no negative state.
- **Contrast:** every pair will be checked against WCAG AA.

## 7. Verification plan

**Figures test.** `tests/test_site_figures.py` needs rewriting for the new rules. This needs approval per AGENTS.md. Proposed rules:
- Figure sources become the verdict doc plus `route_results.md` and `route_phase8.md`.
- Every percentage on every page must appear in a source doc.
- All 10 compile rows must be exact.
- Every savings figure needs an adjacent context element.
- Planned features need a visible *Roadmap* label.
- No testimonials or logos, no `pip install agentfold`, GitHub stays `#`.
- Every internal link resolves.

**Browser checks:** no overflow at 375, 768 and 1280px; no console errors; nav dropdowns operable by keyboard; copy buttons work.

## 8. Phases

1. Audit (this document)
2. Design system
3. Homepage
4. Platform, routing, compile, benchmarks, docs, get-started pages
5. Responsive and interaction polish
6. QA with shown results
