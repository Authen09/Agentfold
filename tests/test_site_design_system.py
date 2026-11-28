"""Phase 2 of the website redesign: the design system.

Checks the tokens match the brief, every text/background pairing meets WCAG AA,
fonts and CSS are self-hosted (no CDN, no third-party requests), the Tailwind
build is pinned, and the style guide exercises every component.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
SITE = FRONTEND / "site"
SRC_CSS = SITE / "src" / "site.css"
BUILT_CSS = SITE / "assets" / "css" / "site.css"
SITE_JS = SITE / "assets" / "js" / "site.js"
FONTS = SITE / "assets" / "fonts"
STYLEGUIDE = SITE / "styleguide.html"
BUILD_SH = FRONTEND / "build.sh"
TAILWIND_BIN = FRONTEND / ".bin" / "tailwindcss"

BRIEF_PALETTE = {
    "canvas": "#090B0F",
    "surface": "#11161D",
    "raised": "#19212B",
    "fg": "#F2F5F8",
    "muted": "#9BA7B5",
    "line": "#28313C",
    "mint": "#5CE0B0",
    "blue": "#7CA8FF",
}
BACKGROUNDS = ("canvas", "surface", "raised")
TEXT_TOKENS = ("fg", "muted", "faint", "mint", "blue", "danger", "warning")
BADGE_PAIRS = {  # text token -> tint token it sits on
    "mint": "mint-tint",
    "blue": "blue-tint",
    "danger": "danger-tint",
    "warning": "warning-tint",
}


def _tokens() -> dict[str, str]:
    css = SRC_CSS.read_text(encoding="utf-8")
    theme = re.search(r"@theme\s*\{(.*?)\n\}", css, re.S)
    assert theme, "no @theme block in src/site.css"
    return {
        name: value.upper()
        for name, value in re.findall(r"--color-([a-z-]+):\s*(#[0-9A-Fa-f]{6})\s*;", theme.group(1))
    }


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# ---------- tokens ----------

def test_brief_palette_is_used_exactly() -> None:
    tokens = _tokens()
    for name, hex_value in BRIEF_PALETTE.items():
        assert tokens.get(name) == hex_value, f"--color-{name} should be {hex_value}"


def test_default_tailwind_palette_is_reset() -> None:
    assert "--color-*: initial;" in SRC_CSS.read_text(encoding="utf-8")


@pytest.mark.parametrize("text", TEXT_TOKENS)
@pytest.mark.parametrize("background", BACKGROUNDS)
def test_text_tokens_meet_wcag_aa(text: str, background: str) -> None:
    t = _tokens()
    ratio = _contrast(t[text], t[background])
    assert ratio >= 4.5, f"{text} on {background} is {ratio:.2f}:1"


@pytest.mark.parametrize("text,tint", BADGE_PAIRS.items())
def test_badge_text_on_tints_meets_wcag_aa(text: str, tint: str) -> None:
    t = _tokens()
    assert _contrast(t[text], t[tint]) >= 4.5


def test_primary_button_text_meets_wcag_aa() -> None:
    t = _tokens()
    assert _contrast(t["canvas"], t["mint"]) >= 4.5


@pytest.mark.parametrize("background", BACKGROUNDS)
def test_control_borders_and_focus_ring_meet_non_text_contrast(background: str) -> None:
    t = _tokens()
    assert _contrast(t["line-strong"], t[background]) >= 3.0
    assert _contrast(t["focus"], t[background]) >= 3.0


# ---------- self-hosting ----------

@pytest.mark.parametrize("name", ["Geist-Variable.woff2", "GeistMono-Variable.woff2"])
def test_fonts_are_self_hosted_woff2(name: str) -> None:
    data = (FONTS / name).read_bytes()
    assert data[:4] == b"wOF2", f"{name} is not woff2"


def test_font_licence_ships_with_fonts() -> None:
    assert "SIL OPEN FONT LICENSE" in (FONTS / "OFL.txt").read_text(encoding="utf-8").upper()


def test_font_faces_are_local_and_swap() -> None:
    css = SRC_CSS.read_text(encoding="utf-8")
    faces = re.findall(r"@font-face\s*\{(.*?)\}", css, re.S)
    assert len(faces) == 2
    for face in faces:
        assert "font-display: swap" in face
        assert re.search(r"url\(\"\.\./fonts/[A-Za-z-]+\.woff2\"\)", face)


def test_built_css_exists_and_makes_no_third_party_requests() -> None:
    css = BUILT_CSS.read_text(encoding="utf-8")
    assert "Geist" in css
    code = re.sub(r"/\*.*?\*/", "", css, flags=re.S)  # licence banners are not requests
    assert not re.search(r"url\(\s*['\"]?(https?:)?//", code), "external url() in built CSS"
    assert not re.search(r"@import\s+(url\()?['\"]?(https?:)?//", code), "external @import in built CSS"


def test_styleguide_uses_built_css_not_cdn() -> None:
    html = STYLEGUIDE.read_text(encoding="utf-8")
    assert 'href="assets/css/site.css"' in html
    assert 'src="assets/js/site.js"' in html
    assert "cdn." not in html and "tailwindcss/browser" not in html
    assert "fonts.googleapis" not in html


def test_site_js_makes_no_network_requests() -> None:
    js = SITE_JS.read_text(encoding="utf-8")
    assert "fetch(" not in js and "XMLHttpRequest" not in js


# ---------- build ----------

def test_build_script_pins_tailwind_version_and_checksum() -> None:
    sh = BUILD_SH.read_text(encoding="utf-8")
    assert re.search(r'TAILWIND_VERSION="v4\.\d+\.\d+"', sh)
    assert re.search(r"[0-9a-f]{64}", sh), "expected a pinned sha256"


def test_tailwind_binary_is_not_committed() -> None:
    assert ".bin/" in (FRONTEND / ".gitignore").read_text(encoding="utf-8")


@pytest.mark.skipif(not TAILWIND_BIN.exists(), reason="run frontend/build.sh once to fetch the CLI")
def test_built_css_is_up_to_date(tmp_path: Path) -> None:
    out = tmp_path / "site.css"
    subprocess.run(
        [str(TAILWIND_BIN), "-i", "src/site.css", "-o", str(out), "--minify"],
        cwd=SITE, check=True, capture_output=True,
    )
    assert out.read_text(encoding="utf-8") == BUILT_CSS.read_text(encoding="utf-8"), (
        "assets/css/site.css is stale: run frontend/build.sh"
    )


# ---------- components ----------

COMPONENTS = [
    "container-site", "section", "eyebrow",
    "btn-primary", "btn-secondary", "btn-ghost",
    "site-header", "nav-link", "dropdown", "dropdown-panel", "mobile-nav",
    "card", "card-raised",
    "badge-live", "badge-partial", "badge-roadmap", "badge-helps", "badge-mixed", "badge-hurts",
    "metric", "metric-context",
    "table-data",
    "code-block", "copy-btn",
    "callout",
    "field", "field-label", "field-error",
    "site-footer",
]


@pytest.mark.parametrize("component", COMPONENTS)
def test_component_is_defined_and_shown_in_styleguide(component: str) -> None:
    src = SRC_CSS.read_text(encoding="utf-8")
    assert re.search(rf"\.{component}\b", src), f".{component} not defined in src/site.css"
    html = STYLEGUIDE.read_text(encoding="utf-8")
    assert re.search(rf'class="[^"]*\b{component}\b', html), f".{component} not shown in styleguide"


def test_styleguide_is_not_indexed() -> None:
    assert '<meta name="robots" content="noindex">' in STYLEGUIDE.read_text(encoding="utf-8")


def test_dropdowns_are_disclosure_buttons() -> None:
    html = STYLEGUIDE.read_text(encoding="utf-8")
    toggles = re.findall(r"<button\b[^>]*data-dropdown-toggle[^>]*>", html)
    assert toggles, "expected dropdown toggles"
    for t in toggles:
        assert 'aria-expanded="false"' in t and "aria-controls=" in t


def test_build_script_is_executable() -> None:
    assert BUILD_SH.stat().st_mode & 0o111, "build.sh must be executable"


# ---------- gaps closed after phase 2 ----------

TAILWIND_PLATFORMS = [
    "macos_arm64", "macos_x64", "linux_x64", "linux_arm64", "linux_x64_musl", "linux_arm64_musl",
]


@pytest.mark.parametrize("platform", TAILWIND_PLATFORMS)
def test_build_script_pins_every_published_unix_platform(platform: str) -> None:
    sh = BUILD_SH.read_text(encoding="utf-8")
    assert re.search(rf'SHA_{platform}="[0-9a-f]{{64}}"', sh), f"no pinned checksum for {platform}"


def test_font_preload_is_skipped_when_opened_from_disk() -> None:
    # Chrome blocks crossorigin font preloads on file:// and logs a console error.
    html = STYLEGUIDE.read_text(encoding="utf-8")
    assert not re.search(r"<link[^>]*rel=\"preload\"", html), "preload must be added conditionally"
    assert re.search(r"location\.protocol\s*!==\s*\"file:\"", html)


# Pages in the agreed IA (frontend/REDESIGN_AUDIT.md) that later phases will build.
# Remove each entry when its page lands; the test below forces that.
PENDING_PAGES = {
    "platform.html": "phase 4",
    "routing.html": "phase 4",
    "compile.html": "phase 4",
    "benchmarks.html": "phase 4",
    "docs.html": "phase 4",
}


def _pages() -> list[Path]:
    return sorted(SITE.glob("*.html"))


def _ids(page: Path) -> set[str]:
    return set(re.findall(r'\bid="([^"]+)"', page.read_text(encoding="utf-8")))


def test_pending_pages_do_not_exist_yet() -> None:
    for name, phase in PENDING_PAGES.items():
        assert not (SITE / name).exists(), f"{name} exists now: remove it from PENDING_PAGES ({phase})"


@pytest.mark.parametrize("page", _pages(), ids=lambda p: p.name)
def test_internal_links_resolve(page: Path) -> None:
    html = page.read_text(encoding="utf-8")
    problems = []
    for href, text in re.findall(r'<a\b[^>]*href="([^"]*)"[^>]*>(.*?)</a>', html, re.S):
        if re.match(r"[a-z]+:", href):
            problems.append(f"external link {href!r}: none are confirmed yet")
            continue
        if href == "#":
            if "github" not in re.sub(r"<[^>]+>", "", text).lower():
                problems.append("bare '#' is reserved for the GitHub placeholder")
            continue
        path, _, anchor = href.partition("#")
        target = page if not path else SITE / path
        if not target.exists():
            if path not in PENDING_PAGES:
                problems.append(f"{href!r}: no such page")
            continue
        if anchor and anchor not in _ids(target):
            problems.append(f"{href!r}: no element with id={anchor!r}")
    assert not problems, "\n".join(problems)


def test_header_and_footer_are_marked_canonical() -> None:
    html = STYLEGUIDE.read_text(encoding="utf-8")
    assert "HEADER (canonical" in html and "FOOTER (canonical" in html


def _between(html: str, start: str, end: str) -> str:
    return html.split(start, 1)[1].split(end, 1)[0]


@pytest.mark.parametrize("page", _pages(), ids=lambda p: p.name)
def test_header_and_footer_match_the_canonical_copy(page: Path) -> None:
    canonical = STYLEGUIDE.read_text(encoding="utf-8")
    html = page.read_text(encoding="utf-8")
    for start, end in (("<!-- ===================== HEADER", "<!-- ===================== /HEADER"),
                       ("<!-- ===================== FOOTER", "<!-- ===================== /FOOTER")):
        assert start in html, f"{page.name} lacks the canonical {start.split()[-1].lower()}"
        mine = _between(html, start, end).replace(' aria-current="page"', "")
        assert mine == _between(canonical, start, end), f"{page.name}: {start.split()[-1].lower()} drifted"
