"""Performance check for the agentfold website (Chromium, throttled).

Loads every page on a simulated mid-range phone (4G-class network, CPU slowed
4x) and on desktop, and reports Largest Contentful Paint, Cumulative Layout
Shift, bytes transferred and request count. Fails if LCP > 2.5 s or CLS > 0.1
(Google's "good" thresholds).

The local server sends files uncompressed, so transfer sizes here are an upper
bound; any real host that gzips will be faster.

Run:
    frontend/.venv/bin/python frontend/tests/perf_check.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import browser_check as bc  # noqa: E402  (shared server + page list)

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(bc.FRONTEND / ".browsers"))
from playwright.sync_api import sync_playwright  # noqa: E402

LCP_BUDGET_MS = 2500
CLS_BUDGET = 0.1

PROFILES = {
    "phone-4g": {"viewport": {"width": 375, "height": 812}, "is_mobile": True, "has_touch": True,
                 "device_scale_factor": 2, "latency": 150, "down_kbps": 9000, "up_kbps": 1500, "cpu": 4},
    "desktop": {"viewport": {"width": 1280, "height": 900}, "latency": 40, "down_kbps": 30000,
                "up_kbps": 15000, "cpu": 1},
}

OBSERVE = """
window.__perf = { lcp: 0, cls: 0 };
new PerformanceObserver(list => {
  for (const e of list.getEntries()) window.__perf.lcp = e.renderTime || e.loadTime || e.startTime;
}).observe({ type: 'largest-contentful-paint', buffered: true });
new PerformanceObserver(list => {
  for (const e of list.getEntries()) if (!e.hadRecentInput) window.__perf.cls += e.value;
}).observe({ type: 'layout-shift', buffered: true });
"""


def main() -> int:
    server, base = bc.serve()
    failures: list[str] = []
    rows: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for name in bc.PAGES:
                for profile, cfg in PROFILES.items():
                    options = {k: v for k, v in cfg.items() if k in ("viewport", "is_mobile", "has_touch", "device_scale_factor")}
                    context = browser.new_context(**options)
                    page = context.new_page()
                    cdp = context.new_cdp_session(page)
                    cdp.send("Network.enable")
                    cdp.send("Network.setCacheDisabled", {"cacheDisabled": True})
                    cdp.send("Network.emulateNetworkConditions", {
                        "offline": False, "latency": cfg["latency"],
                        "downloadThroughput": cfg["down_kbps"] * 1000 / 8,
                        "uploadThroughput": cfg["up_kbps"] * 1000 / 8,
                    })
                    cdp.send("Emulation.setCPUThrottlingRate", {"rate": cfg["cpu"]})
                    page.add_init_script(OBSERVE)
                    page.goto(f"{base}/{name}", wait_until="load")
                    page.wait_for_timeout(1500)
                    m = page.evaluate("""() => {
                      const res = performance.getEntriesByType('resource');
                      const nav = performance.getEntriesByType('navigation')[0];
                      return { lcp: window.__perf.lcp, cls: window.__perf.cls,
                               bytes: res.reduce((s, r) => s + (r.transferSize || r.encodedBodySize || 0), 0)
                                      + (nav.transferSize || nav.encodedBodySize || 0),
                               requests: res.length + 1 };
                    }""")
                    rows.append(f"{name:18} {profile:9} LCP {m['lcp']:6.0f} ms   CLS {m['cls']:.3f}   "
                                f"{m['bytes'] / 1024:6.1f} KB   {m['requests']} requests")
                    if m["lcp"] > LCP_BUDGET_MS:
                        failures.append(f"{name} {profile}: LCP {m['lcp']:.0f} ms > {LCP_BUDGET_MS}")
                    if m["cls"] > CLS_BUDGET:
                        failures.append(f"{name} {profile}: CLS {m['cls']:.3f} > {CLS_BUDGET}")
                    context.close()
            browser.close()
    finally:
        server.shutdown()

    print("\n".join(rows))
    print(f"\n{len(rows) - len(failures)} of {len(rows)} page loads within budget")
    for f in failures:
        print("  FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
