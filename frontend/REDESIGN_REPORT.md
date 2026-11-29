# agentfold website redesign: final report

Date: 2026-11-29. Phases 1–6 of the redesign brief, committed one phase at a time.
The Phase 1 audit and plan are in [REDESIGN_AUDIT.md](REDESIGN_AUDIT.md).

## 1. What changed and why

The old site was one light-themed page about two cost levers, built on the Tailwind CDN.
The new site positions agentfold as **the control plane for AI inference optimisation**
across eight pages, on a dark design system with no CDN and no framework.

Three rules shaped every page:

- **Every figure is sourced.** Each percentage, quality score and dollar amount must
  appear in `docs/phase1_final_verdict.md`, `docs/route_results.md` or
  `docs/route_phase8.md`. Benchmark rows must match exactly. Tests enforce this.
- **Every figure carries its context.** A headline metric always sits beside the
  benchmark it came from and its quality qualification.
- **Status is always visible.** Every capability is marked Live, Partial or Roadmap.
  Planned features are never described as available. Failures and null results get
  as much space as the wins.

## 2. Site architecture

| Page | Purpose |
|---|---|
| `index.html` | The brief's 11 homepage sections, in order, with its headlines |
| `platform.html` | The five pillars, each with live and planned capabilities, plus project status |
| `routing.html` | Request flow, guard rails, modes, verifiers, cross-provider config, limits |
| `compile.html` | Mechanism, compatibility checks, the ten example graphs, when it helps or hurts |
| `benchmarks.html` | Research report: routing, failed recalibration, all 10 compile rows, method, null results |
| `docs.html` | Quickstart, install, deploy, configuration, dashboard, CLI reference, testing |
| `get-started.html` | Install-from-source steps and the audit request form |
| `styleguide.html` | Internal design-system reference (`noindex`, not linked) |

**Navigation:** Platform ▾ · Benchmarks · Developers ▾ · Get started. One canonical
header and footer, identical on every page (tested).

**Left out on purpose** (no honest content exists yet): the four Solutions pages, API
and SDK pages, blog, tutorials, pricing.

## 3. Design system

- **Colour:** the brief's palette, plus danger, warning, a 3:1 `line-strong` border for
  form controls, a focus colour and badge tints. Every pairing passes WCAG AA (tested).
- **Type:** Geist and Geist Mono, self-hosted. A fluid scale from 375px to 1280px.
- **Components:**
  - layout: header with dropdowns and mobile menu, footer, cards and diagram nodes;
  - controls: buttons, segmented toggles, tabs, form fields;
  - status: Live, Partial and Roadmap badges, plus helps, mixed and hurts verdict badges;
  - content: metrics with required context, data tables with scroll shadows, code blocks
    with copy, callouts, checklists, skeleton previews.

  All are shown in the style guide.
- **Motion:** restrained. Flow connectors, the routing-path trace, scroll reveals and the
  dropdown fade, all disabled under reduced motion.

## 4. Build

Tailwind v4.3.5 standalone CLI, pinned by sha256 for macOS and Linux, with no Node. The
built CSS is committed, so the site deploys as plain static files. See `README.md`.

## 5. Validation results (final run)

| Check | Result |
|---|---|
| Main test suite (includes the 291 website tests) | 687 passed, 8 skipped |
| Browser check, Chromium | 340 / 340 |
| Browser check, Firefox | 340 / 340 |
| Browser check, WebKit | 340 / 340 |
| Performance, 8 pages × phone on 4G and desktop | 16 / 16 within budget |

**The website tests cover:**
- every figure, benchmark row and code line traced to its source;
- every CLI flag, environment variable and config key on a page exists in the code;
- metrics have context, status blocks have badges, and previews say "Illustrative";
- every link, anchor, ARIA reference and asset resolves;
- metadata, a single `h1` and no skipped heading levels on every page;
- colour contrast, a page-weight budget, a marketing-claims sweep, and JavaScript syntax.

**The browser check covers**, for 8 pages at 375, 768, 1024 and 1280px:
- overflow, console errors and third-party requests;
- font loading;
- an axe-core WCAG 2.2 AA scan;
- keyboard use of dropdowns, tabs and the mobile menu, with a focus ring on every
  focusable element;
- 24px tap targets on phones;
- anchors landing below the sticky header;
- copy buttons, toggles, filters and the form;
- rendering with JavaScript disabled and under reduced motion.

**Performance:**
- **Largest contentful paint on a throttled phone:** 488–788 ms against a 2,500 ms
  budget. Layout shift is 0.000 on every page.
- **Weight:** 5–6 requests per page. The CSS is about 9 KB gzipped, and all the
  JavaScript together about 6 KB gzipped. The two fonts are 140 KB, the largest asset.

## 6. Remaining limitations

- **Audit form:** not connected to a backend. Set `data-endpoint` on the form in
  `get-started.html`.
- **GitHub links:** all are `#` placeholders. The URL in `pyproject.toml` isn't confirmed.
- **Untested:** real Safari, real phones, and screen readers (VoiceOver, NVDA). The
  automated checks don't replace those.
- **Docs bug:** the `docker run` example in `docs/gateway_deploy.md` puts `# comment \`
  after line continuations, which breaks the command. The site shows only the valid lines.
- **No production data:** every figure is measured on benchmarks, and the site says so.
- **Console:** the planned console is shown only as an illustrative, no-data preview.
  The old console page (cost-audit calculator and events dashboard) was deleted on
  2026-11-28 and was never in git.

## 7. Capabilities shown as Partial or Roadmap, not live

- **Routing (planned):** a stronger escalation signal, shared quality-floor state across
  replicas, and quality-aware routing policies.
- **Workflow optimisation (planned):** context optimisation beyond caching, and more
  framework importers.
- **Observability (Partial):** latency, unified traces, workflow-level cost attribution,
  and console views for models, providers, tokens and cache efficiency.
- **Evaluation (Partial):** evaluation history, regression detection over time, dataset
  management, and routing calibration from logged outcomes.
- **Governance (Partial):** organisation and application budgets, model allowlists and
  provider restrictions, team permissions, audit logs, and usage alerts.
