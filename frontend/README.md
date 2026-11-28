# agentfold website

Static HTML, CSS and vanilla JavaScript in `site/`. No Node, no framework.
The plan and page status live in [REDESIGN_AUDIT.md](REDESIGN_AUDIT.md);
every component is shown in [`site/styleguide.html`](site/styleguide.html).

## Build the CSS

```bash
./frontend/build.sh           # one-off, minified
./frontend/build.sh --watch   # while editing
```

Edit `site/src/site.css`; the output `site/assets/css/site.css` is committed so the
site deploys as plain files. The script fetches the Tailwind v4 standalone CLI into
`frontend/.bin/` and verifies its pinned sha256 (macOS and Linux; on Windows use WSL).

## Tests

```bash
# Figures, tokens, contrast, links, build freshness (part of the main suite)
.venv/bin/python -m pytest tests/test_site_figures.py tests/test_site_design_system.py

# Real browsers: Chromium, Firefox and WebKit at phone/tablet/desktop sizes,
# keyboard behaviour, focus rings, tap targets, anchors under the sticky header,
# no-JavaScript and reduced-motion rendering, and an axe-core WCAG 2.2 AA scan.
python3 -m venv frontend/.venv
frontend/.venv/bin/pip install playwright==1.65.2
PLAYWRIGHT_BROWSERS_PATH=frontend/.browsers frontend/.venv/bin/playwright install chromium firefox webkit
frontend/.venv/bin/python frontend/tests/browser_check.py --shots
# add --browsers chromium for a one-minute run, --progress to see each page as it's checked
```

Everything the browser check downloads stays in `frontend/` and is gitignored.
It does not replace testing with a real screen reader or on real devices.
