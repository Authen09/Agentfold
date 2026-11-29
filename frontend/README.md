# agentfold website

Static HTML, CSS and vanilla JavaScript in `site/`. No Node, no framework, no CDN.
The redesign plan is in [REDESIGN_AUDIT.md](REDESIGN_AUDIT.md), the final state and
validation results in [REDESIGN_REPORT.md](REDESIGN_REPORT.md), and every component is
shown in [`site/styleguide.html`](site/styleguide.html).

## View the site

Open `frontend/site/index.html` in a browser (double-click works), or serve the folder:

```bash
python3 -m http.server 8080 -d frontend/site    # then open http://localhost:8080
```

Viewing the `.html` file inside an editor or on a code host shows source, not the page.

## Where the CSS and JS live

```
site/
  *.html                  8 pages; most styling is Tailwind utility classes in the markup
  src/site.css            the CSS you edit: design tokens, fonts, component classes
  assets/css/site.css     the CSS the pages load: built from src/ by build.sh, minified to one line
  assets/js/site.js       navigation, dropdowns, tabs, toggles, copy buttons, filters, animations
  assets/js/audit-form.js the audit form (get-started.html only; the one script that can send data)
  assets/fonts/           Geist and Geist Mono, self-hosted (OFL)
```

There is no `styles.css` or `script.js` beside the pages: the stylesheet is generated,
so edit `src/site.css` and never `assets/css/site.css` by hand.

## Build the CSS

```bash
./frontend/build.sh           # one-off, minified
./frontend/build.sh --watch   # while editing
```

The built file is committed so the site deploys as plain files. The script fetches the
Tailwind v4 standalone CLI into `frontend/.bin/` and verifies its pinned sha256 (macOS
and Linux; on Windows use WSL).

## Connect the audit form

`get-started.html` has `data-endpoint=""` on the form. Until you set it to a URL that
accepts a JSON POST, the form validates and shows a preview banner, and sends nothing.

## Tests

```bash
# Figures, tokens, contrast, links, metadata, budgets, claims (part of the main suite)
.venv/bin/python -m pytest tests/test_site_figures.py tests/test_site_design_system.py tests/test_site_quality.py

# Real browsers: Chromium, Firefox and WebKit at four sizes: layout, keyboard and focus,
# tap targets, anchors, no-JS and reduced-motion rendering, axe-core WCAG 2.2 AA.
python3 -m venv frontend/.venv
frontend/.venv/bin/pip install playwright==1.65.2
PLAYWRIGHT_BROWSERS_PATH=frontend/.browsers frontend/.venv/bin/playwright install chromium firefox webkit
frontend/.venv/bin/python frontend/tests/browser_check.py --browsers chromium   # about a minute per engine
frontend/.venv/bin/python frontend/tests/browser_check.py --shots              # all engines, screenshots

# Throttled performance: LCP and layout shift per page, phone on 4G and desktop
frontend/.venv/bin/python frontend/tests/perf_check.py
```

Everything the browser checks download stays in `frontend/` and is gitignored. They do
not replace testing with a real screen reader or on real devices.
