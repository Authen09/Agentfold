"""Cross-browser checks for the agentfold website.

Runs every page in Chromium, Firefox and WebKit (Safari's engine) at phone,
tablet and desktop sizes, and reports:

  * horizontal overflow, console errors, failed or third-party requests
  * whether the self-hosted fonts actually loaded
  * keyboard behaviour of the header dropdowns and the mobile menu
  * the copy-to-clipboard buttons
  * an axe-core accessibility scan (WCAG 2.2 A/AA rules)

Setup (once, everything stays inside frontend/):
    python3 -m venv frontend/.venv
    frontend/.venv/bin/pip install playwright==1.65.2
    PLAYWRIGHT_BROWSERS_PATH=frontend/.browsers frontend/.venv/bin/playwright install chromium firefox webkit

Run:
    frontend/.venv/bin/python frontend/tests/browser_check.py [--browsers chromium webkit] [--shots]

Exits non-zero if any check fails. This is not part of the pytest suite because it
needs real browsers; it does not replace testing with a real screen reader.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import os
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1]
SITE = FRONTEND / "site"
CACHE = FRONTEND / ".cache"
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(FRONTEND / ".browsers"))

from playwright.sync_api import Browser, Page, sync_playwright  # noqa: E402

# Pages rebuilt on the new design system.
PAGES = ["index.html", "platform.html", "routing.html", "compile.html", "benchmarks.html",
         "docs.html", "get-started.html", "styleguide.html"]

AXE_VERSION = "4.14.1"
AXE_SHA256 = "29348999450cdf2849a8e70b7912fc2da85a849da39c0d0d5394f51d4a9ed95c"
AXE_URL = f"https://cdn.jsdelivr.net/npm/axe-core@{AXE_VERSION}/axe.min.js"
AXE_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]

VIEWPORTS = {
    "phone": {"width": 375, "height": 812},
    "tablet": {"width": 768, "height": 1024},
    "laptop": {"width": 1024, "height": 768},  # where layouts switch to their desktop grid
    "desktop": {"width": 1280, "height": 900},
}


# ---------- helpers ----------

def axe_source() -> str:
    path = CACHE / f"axe-{AXE_VERSION}.min.js"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        # curl uses the system trust store; python.org builds of Python ship none.
        data = subprocess.run(["curl", "-fsSL", AXE_URL], check=True, capture_output=True).stdout
        if hashlib.sha256(data).hexdigest() != AXE_SHA256:
            raise SystemExit("axe-core checksum mismatch; refusing to run it")
        path.write_bytes(data)
    return path.read_text(encoding="utf-8")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


class QuietServer(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        # Browsers drop spare connections on page close; that's not a site error.
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def serve() -> tuple[socketserver.TCPServer, str]:
    handler = functools.partial(QuietHandler, directory=str(SITE))
    # Threaded: WebKit holds a spare connection open, which stalls a single-threaded server.
    server = QuietServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passes = 0

    def check(self, ok: bool, label: str, detail: object = "") -> None:
        if ok:
            self.passes += 1
        else:
            self.failures.append(f"{label}: {detail}" if detail != "" else label)


def open_page(browser: Browser, url: str, viewport: str, engine: str, base: str, **extra):
    options: dict = {"viewport": VIEWPORTS[viewport], **extra}
    if viewport == "phone" and engine != "firefox":  # Firefox has no mobile emulation
        options.update(is_mobile=True, has_touch=True, device_scale_factor=3)
    if engine == "chromium":
        options["permissions"] = ["clipboard-read", "clipboard-write"]
    context = browser.new_context(**options)
    context.set_default_timeout(5000)
    page = context.new_page()
    problems: list[str] = []
    page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    page.on("request", lambda r: problems.append(f"third-party request: {r.url}")
            if not r.url.startswith((base, "data:", "blob:")) else None)
    page.goto(url, wait_until="networkidle")
    if extra.get("java_script_enabled", True):
        # With JS off, Firefox never settles this promise (and evaluate has no timeout).
        page.evaluate("document.fonts.ready")
    return context, page, problems


OVERFLOW_JS = """() => {
  const vw = document.documentElement.clientWidth;
  const bad = [...document.querySelectorAll('body *')].filter(e => {
    if (e.closest('[hidden], [role=region], pre, .skip-link')) return false;
    const r = e.getBoundingClientRect();
    return r.width > 0 && r.right > vw + 0.5;
  }).slice(0, 5).map(e => e.tagName.toLowerCase() + '.' + String(e.className).split(' ')[0]);
  return { scroll: document.documentElement.scrollWidth, vw, bad };
}"""


# ---------- checks ----------

def check_layout(page: Page, report: Report, label: str, problems: list[str]) -> None:
    result = page.evaluate(OVERFLOW_JS)
    report.check(result["scroll"] <= result["vw"] and not result["bad"], f"{label} no horizontal overflow", result)
    fonts = page.evaluate("""() => ({ sans: document.fonts.check('16px Geist'),
                                      mono: document.fonts.check('16px "Geist Mono"') })""")
    report.check(fonts["sans"] and fonts["mono"], f"{label} fonts loaded", fonts)
    report.check(not problems, f"{label} no console errors or stray requests", problems)


def check_dropdowns(page: Page, report: Report, label: str) -> None:
    toggle = page.locator("[data-dropdown-toggle]").first
    if not toggle.count():
        return
    panel_id = toggle.get_attribute("aria-controls")
    panel = page.locator(f"#{panel_id}")

    toggle.focus()
    page.keyboard.press("ArrowDown")
    first_item = panel.locator("a, button").first
    report.check(panel.is_visible() and toggle.get_attribute("aria-expanded") == "true",
                 f"{label} ArrowDown opens dropdown")
    report.check(first_item.evaluate("el => el === document.activeElement"),
                 f"{label} ArrowDown focuses first item")
    page.keyboard.press("ArrowDown")
    report.check(panel.locator("a, button").nth(1).evaluate("el => el === document.activeElement"),
                 f"{label} ArrowDown moves through items")
    page.keyboard.press("Escape")
    report.check(not panel.is_visible() and toggle.evaluate("el => el === document.activeElement"),
                 f"{label} Escape closes and returns focus")
    page.keyboard.press("Enter")
    report.check(panel.is_visible(), f"{label} Enter opens dropdown")
    page.keyboard.press("Escape")

    # Safari doesn't focus a clicked button, so a second click must still close the panel.
    toggle.click()
    report.check(panel.is_visible(), f"{label} clicking the toggle opens it")
    toggle.click()
    report.check(not panel.is_visible(), f"{label} clicking the toggle again closes it")

    toggle.click()
    page.mouse.click(5, 400)
    report.check(not panel.is_visible(), f"{label} click outside closes dropdown")

    # Safari does not focus clicked buttons or links; the panel must survive the click.
    start = page.url
    toggle.click()
    current = start.split("/")[-1].split("#")[0]
    item = next(a for a in panel.locator("a").all()
                if a.get_attribute("href").split("#")[0] not in ("", "#", current))
    href = item.get_attribute("href")
    item.click()
    page.wait_for_url(lambda u: u != start)
    report.check(page.url.split("#")[0].endswith(href.split("#")[0]), f"{label} dropdown links navigate", page.url)
    page.go_back()


def check_toggles(page: Page, report: Report, label: str) -> None:
    for group in page.locator("[data-toggle-group]").all():
        if not group.is_visible():
            continue
        target_id = group.get_attribute("data-toggle-target")
        attr = group.get_attribute("data-toggle-attr")
        buttons = group.locator("button[data-value]")
        second = buttons.nth(1)
        second.click()
        value = page.locator(f"#{target_id}").get_attribute(attr)
        report.check(value == second.get_attribute("data-value") and second.get_attribute("aria-pressed") == "true",
                     f"{label} toggle {target_id}/{attr} switches", value)
        buttons.nth(0).click()

    flow = page.locator("#route-flow")
    if flow.count():
        page.locator('[data-toggle-target="route-flow"][data-toggle-attr="data-mode"] [data-value="shadow"]').click()
        shadow_steps = flow.locator('[data-mode-only="shadow"]').first.is_visible()
        active_hidden = not flow.locator('[data-mode-only="active"]').first.is_visible()
        report.check(shadow_steps and active_hidden, f"{label} shadow mode shows the shadow flow only")
        page.locator('[data-toggle-target="route-flow"][data-toggle-attr="data-mode"] [data-value="active"]').click()


def check_pillars(page: Page, report: Report, label: str) -> None:
    buttons = page.locator("[data-pillar]")
    if not buttons.count():
        return
    buttons.nth(2).click()
    name = buttons.nth(2).get_attribute("data-pillar")
    shown = [d.get_attribute("data-pillar-detail") for d in page.locator("[data-pillar-detail]").all() if d.is_visible()]
    report.check(shown == [name], f"{label} pillar shows exactly its own details", shown)


def check_tabs(page: Page, report: Report, label: str) -> None:
    tabs = page.locator('[data-tabs] [role="tab"]')
    if not tabs.count():
        return
    tabs.first.focus()
    page.keyboard.press("ArrowRight")
    second_panel = page.locator(f"#{tabs.nth(1).get_attribute('aria-controls')}")
    first_panel = page.locator(f"#{tabs.first.get_attribute('aria-controls')}")
    report.check(tabs.nth(1).get_attribute("aria-selected") == "true" and second_panel.is_visible()
                 and not first_panel.is_visible(), f"{label} ArrowRight selects the next tab")
    page.keyboard.press("End")
    last = tabs.nth(tabs.count() - 1)
    report.check(last.get_attribute("aria-selected") == "true" and last.evaluate("el => el === document.activeElement"),
                 f"{label} End selects the last tab")
    tabs.first.click()


def check_filter(page: Page, report: Report, label: str) -> None:
    group = page.locator("[data-filter-group]")
    if not group.count():
        return
    rows = page.locator(f"#{group.get_attribute('data-filter-target')} tbody tr")
    expected = {"hurts": 4, "helps": 3, "mixed": 3, "all": 10}
    for name, n in expected.items():
        group.locator(f'[data-filter="{name}"]').click()
        visible = sum(1 for r in rows.all() if r.is_visible())
        report.check(visible == n, f"{label} filter '{name}' shows {n} rows", visible)


def check_form(page: Page, report: Report, label: str) -> None:
    form = page.locator("[data-audit-form]")
    if not form.count():
        return
    form.locator('button[type="submit"]').click()
    errors = [e for e in form.locator(".field-error").all() if e.is_visible()]
    report.check(len(errors) == 4, f"{label} empty submit flags all four fields", len(errors))
    report.check(page.evaluate("document.activeElement.id") == "name", f"{label} focus moves to the first error")
    page.fill("#name", "Ada Lovelace")
    page.fill("#email", "ada@example.com")
    page.select_option("#workflow", "rag_answer")
    page.fill("#message", "Five-agent LangGraph RAG pipeline on Haiku.")
    form.locator('button[type="submit"]').click()
    banner = page.locator("#form-banner")
    report.check(banner.is_visible() and "nothing was sent" in banner.inner_text(),
                 f"{label} valid submit shows the honest preview banner", banner.inner_text())


def check_focus_visible(page: Page, report: Report, label: str) -> None:
    """Tab through the page; every focused element must show an indicator."""
    page.evaluate("window.scrollTo(0, 0); document.activeElement && document.activeElement.blur()")
    missing, seen = [], set()
    # Safari's Tab skips links unless Option is held; keyboard users press Option+Tab.
    key = "Alt+Tab" if "webkit" in label else "Tab"
    for _ in range(80):
        page.keyboard.press(key)
        info = page.evaluate("""() => {
          const el = document.activeElement;
          if (!el || el === document.body) return null;
          if (!el.dataset.fvSeen) el.dataset.fvSeen = String(document.querySelectorAll('[data-fv-seen]').length);
          const cs = getComputedStyle(el);
          const ring = (cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0) || cs.boxShadow !== 'none';
          const name = el.tagName + ' ' + (el.id || el.getAttribute('href') || el.textContent.trim().slice(0, 30));
          return { key: el.dataset.fvSeen, name, ring };
        }""")
        if not info or info["key"] in seen:
            if info:
                break  # wrapped around
            continue
        seen.add(info["key"])
        if not info["ring"]:
            missing.append(info["name"])
    report.check(len(seen) > 3 and not missing, f"{label} every focused element shows a focus indicator",
                 missing[:6] or f"{len(seen)} focusables")


TARGET_JS = """() => [...document.querySelectorAll('a, button, input, select, textarea, [role=tab], summary')]
  .filter(el => {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height || el.closest('[hidden], .sr-only, .skip-link')) return false;
    // WCAG exception: a link inside a sentence (its parent has other text around it).
    if (el.tagName === 'A' && getComputedStyle(el).display === 'inline'
        && el.parentElement.textContent.trim().length > el.textContent.trim().length + 2) return false;
    return r.width < 24 || r.height < 24;
  })
  .slice(0, 6).map(el => el.tagName.toLowerCase() + ' "' + el.textContent.trim().slice(0, 24) + '"')"""


def check_targets(page: Page, report: Report, label: str) -> None:
    small = page.evaluate(TARGET_JS)
    report.check(not small, f"{label} tap targets are at least 24x24 (WCAG 2.5.8)", small)


def check_anchor_offset(page: Page, report: Report, label: str) -> None:
    ids = page.evaluate("""() => [...document.querySelectorAll('main [id]')]
        .filter(e => e.getBoundingClientRect().height > 40 && e.closest('main section, main div[id]') === e
                 && !e.closest('[hidden]') && getComputedStyle(e).display !== 'none')
        .map(e => e.id).slice(1, 4)""")
    hidden = []
    for target in ids:
        page.evaluate(f"document.documentElement.style.scrollBehavior = 'auto'; location.hash = '{target}'")
        page.wait_for_timeout(150)
        top, header = page.evaluate(f"""() => [document.getElementById('{target}').getBoundingClientRect().top,
                                              document.querySelector('.site-header').getBoundingClientRect().bottom]""")
        if top < header - 1:
            hidden.append(f"#{target}: top {round(top)} under header {round(header)}")
    report.check(not hidden, f"{label} anchor jumps land below the sticky header", hidden or ids)


def check_flow_trace(page: Page, report: Report, label: str) -> None:
    flow = page.locator("#route-flow")
    if not flow.count():
        return
    page.locator('[data-toggle-attr="data-outcome"] [data-value="escalate"]').click()
    page.wait_for_timeout(1500)
    traced = flow.evaluate("f => [...f.querySelectorAll('.route-step[data-traced]')].map(s => s.textContent.trim().slice(0, 12))")
    expected = flow.evaluate("""f => [...f.querySelectorAll('.route-step')].filter(s =>
        getComputedStyle(s).display !== 'none' && s.dataset.branch !== 'accept').map(s => s.textContent.trim().slice(0, 12))""")
    report.check(traced == expected and len(expected) >= 4, f"{label} flow animation traces exactly the taken path",
                 {"traced": traced, "expected": expected})
    page.locator('[data-toggle-attr="data-outcome"] [data-value="accept"]').click()


NO_JS_HIDDEN = """() => [...document.querySelectorAll('main *')].filter(el => {
    if (el.closest('[hidden], [data-toggle-group], .sr-only, [aria-hidden=true]')) return false;
    if (!el.childNodes.length || ![...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) return false;
    const cs = getComputedStyle(el);
    return cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0;
  }).slice(0, 5).map(el => el.tagName.toLowerCase() + ': ' + el.textContent.trim().slice(0, 30))"""


def check_without_js(browser: Browser, report: Report, url: str, engine: str, base: str, name: str) -> None:
    for viewport in ("phone", "desktop"):
        label = f"[{engine} {viewport} {name} no-JS]"
        context, page, _ = open_page(browser, url, viewport, engine, base, java_script_enabled=False)
        hidden = page.evaluate(NO_JS_HIDDEN)
        report.check(not hidden, f"{label} all main content visible without JavaScript", hidden)
        result = page.evaluate(OVERFLOW_JS)
        report.check(not result["bad"], f"{label} no horizontal overflow without JavaScript", result)
        context.close()


def check_reduced_motion(browser: Browser, report: Report, url: str, engine: str, base: str, name: str) -> None:
    label = f"[{engine} desktop {name} reduced-motion]"
    context, page, _ = open_page(browser, url, "desktop", engine, base, reduced_motion="reduce")
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(300)
    running = page.evaluate("""() => document.getAnimations()
        .filter(a => a.playState === 'running' && (a.effect.getComputedTiming().duration || 0) > 1)
        .slice(0, 5).map(a => (a.animationName || a.transitionProperty || 'animation') + ' on ' + a.effect.target.className)""")
    report.check(not running, f"{label} no animations run", running)
    faded = page.evaluate("""() => [...document.querySelectorAll('[data-reveal]')]
        .filter(e => parseFloat(getComputedStyle(e).opacity) < 1).length""")
    report.check(faded == 0, f"{label} reveal content is visible", faded)
    context.close()


def check_scroll_regions(page: Page, report: Report, label: str) -> None:
    unreachable = page.evaluate("""() => [...document.querySelectorAll('pre, [role=region]')]
        .filter(e => e.scrollWidth > e.clientWidth && e.tabIndex < 0)
        .map(e => e.tagName.toLowerCase() + '.' + String(e.className).split(' ')[0])""")
    report.check(not unreachable, f"{label} horizontally scrolling regions are keyboard-reachable", unreachable)


def check_mobile_menu(page: Page, report: Report, label: str) -> None:
    toggle = page.locator("[data-menu-toggle]")
    if not toggle.count():
        return
    menu = page.locator(f"#{toggle.get_attribute('aria-controls')}")
    report.check(toggle.is_visible() and not menu.is_visible(), f"{label} menu button shown, menu closed")
    toggle.click()
    report.check(menu.is_visible() and toggle.get_attribute("aria-expanded") == "true", f"{label} menu opens")
    overflow = page.evaluate(OVERFLOW_JS)
    report.check(not overflow["bad"], f"{label} open menu fits the screen", overflow)
    page.keyboard.press("Escape")
    report.check(not menu.is_visible() and toggle.evaluate("el => el === document.activeElement"),
                 f"{label} Escape closes menu and returns focus")


def check_copy(page: Page, report: Report, label: str) -> None:
    button = page.locator(".copy-btn").first
    if not button.count():
        return
    button.click()
    page.wait_for_timeout(250)
    report.check(button.inner_text().strip() == "Copied", f"{label} copy button copies",
                 button.inner_text().strip())


def check_axe(page: Page, report: Report, label: str, axe: str) -> None:
    page.add_script_tag(content=axe)
    result = page.evaluate("tags => axe.run(document, { runOnly: { type: 'tag', values: tags } })", AXE_TAGS)
    violations = [f"{v['id']} ({v['impact']}, {len(v['nodes'])} nodes): {v['help']}" for v in result["violations"]]
    report.check(not violations, f"{label} axe-core: no WCAG A/AA violations", violations)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browsers", nargs="+", default=["chromium", "firefox", "webkit"])
    parser.add_argument("--shots", action="store_true", help="save full-page screenshots to frontend/.cache/shots")
    parser.add_argument("--progress", action="store_true", help="print each page and size as it is checked")
    args = parser.parse_args()

    axe = axe_source()
    server, base = serve()
    report = Report()
    shots = CACHE / "shots"
    if args.shots:
        shots.mkdir(parents=True, exist_ok=True)

    try:
        with sync_playwright() as pw:
            for engine in args.browsers:
                browser = getattr(pw, engine).launch()
                for name in PAGES:
                    url = f"{base}/{name}"
                    for viewport in VIEWPORTS:
                        label = f"[{engine} {viewport} {name}]"
                        if args.progress:
                            print(f"{time.strftime('%H:%M:%S')} {label}", flush=True)
                        context, page, problems = open_page(browser, url, viewport, engine, base)
                        steps = [lambda: check_layout(page, report, label, problems),
                                 lambda: check_scroll_regions(page, report, label)]
                        if viewport == "desktop":
                            steps += [lambda: check_anchor_offset(page, report, label),  # before anything scrolls or navigates
                                      lambda: check_axe(page, report, label, axe),
                                      lambda: check_toggles(page, report, label),
                                      lambda: check_pillars(page, report, label),
                                      lambda: check_tabs(page, report, label),
                                      lambda: check_filter(page, report, label),
                                      lambda: check_form(page, report, label),
                                      lambda: check_copy(page, report, label)]
                        if viewport == "desktop":
                            steps += [lambda: check_focus_visible(page, report, label),
                                      lambda: check_flow_trace(page, report, label),
                                      # navigates away and back, so it runs last
                                      lambda: check_dropdowns(page, report, label)]
                        if viewport == "phone":
                            steps += [lambda: check_mobile_menu(page, report, label),
                                      lambda: check_targets(page, report, label)]
                        for step in steps:
                            try:
                                step()
                            except Exception as exc:  # a crashed check is a failed check
                                report.check(False, f"{label} {step.__code__.co_names[0]} crashed",
                                             str(exc).splitlines()[0])
                        if args.shots:
                            page.screenshot(path=str(shots / f"{name}-{engine}-{viewport}.png"), full_page=True)
                        context.close()
                    for extra in (check_without_js, check_reduced_motion):
                        try:
                            extra(browser, report, url, engine, base, name)
                        except Exception as exc:
                            report.check(False, f"[{engine} {name}] {extra.__name__} crashed", str(exc).splitlines()[0])
                browser.close()
    finally:
        server.shutdown()

    print(f"{report.passes} checks passed, {len(report.failures)} failed")
    for failure in report.failures:
        print("  FAIL", failure)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
