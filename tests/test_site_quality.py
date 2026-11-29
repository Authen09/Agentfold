"""Phase 6 of the website redesign: final QA that doesn't need a browser.

Metadata, heading structure, id integrity, asset references, a page-weight
budget, a marketing-claims sweep, JavaScript syntax, and a guard that every
page is covered by the real-browser check (frontend/tests/browser_check.py).
"""

from __future__ import annotations

import gzip
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "frontend" / "site"
PAGES = sorted(SITE.glob("*.html"))
PUBLIC_PAGES = [p for p in PAGES if p.name != "styleguide.html"]


def html(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def visible_text(page: Path) -> str:
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html(page), flags=re.S)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))


# ---------- metadata ----------

@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_metadata(page: Path) -> None:
    text = html(page)
    assert '<html lang="en">' in text
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in text
    assert '<meta charset="utf-8">' in text
    assert re.search(r'<link rel="icon" href="assets/favicon.svg"', text)
    assert re.search(r"<title>[^<]{10,80}</title>", text)


def test_titles_and_descriptions_are_unique() -> None:
    titles = [re.search(r"<title>(.*?)</title>", html(p)).group(1) for p in PUBLIC_PAGES]  # type: ignore[union-attr]
    descs = [re.search(r'<meta name="description" content="([^"]+)"', html(p)) for p in PUBLIC_PAGES]
    assert all(descs), "every public page needs a meta description"
    descriptions = [d.group(1) for d in descs]  # type: ignore[union-attr]
    assert len(set(titles)) == len(titles), Counter(titles)
    assert len(set(descriptions)) == len(descriptions)
    assert all(50 <= len(d) <= 160 for d in descriptions), [len(d) for d in descriptions]


# ---------- structure ----------

@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_one_h1_and_no_skipped_heading_levels(page: Path) -> None:
    levels = [int(n) for n in re.findall(r"<h([1-6])\b", html(page))]
    assert levels.count(1) == 1, "exactly one h1"
    assert levels[0] == 1, "the h1 comes first"
    for before, after in zip(levels, levels[1:], strict=False):
        assert after <= before + 1, f"heading jumps from h{before} to h{after}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_ids_are_unique(page: Path) -> None:
    dupes = [i for i, n in Counter(re.findall(r'\bid="([^"]+)"', html(page))).items() if n > 1]
    assert not dupes, dupes


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_aria_and_label_references_resolve(page: Path) -> None:
    text = html(page)
    ids = set(re.findall(r'\bid="([^"]+)"', text))
    refs: list[str] = []
    for attr in ("aria-controls", "aria-labelledby", "aria-describedby", "for", "data-toggle-target",
                 "data-filter-target", "data-toggle-caption"):
        for value in re.findall(rf'\b{attr}="([^"]+)"', text):
            refs.extend(value.split())
    missing = sorted(r for r in refs if r not in ids)
    assert not missing, f"references to missing ids: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_referenced_assets_exist(page: Path) -> None:
    text = html(page)
    refs = re.findall(r'<(?:link|script|img|source)\b[^>]*\b(?:href|src)="([^"#]+)"', text)
    refs += re.findall(r'\.href = "([^"]+)"', text)  # the conditional font preload
    assert refs
    missing = [r for r in refs if not (SITE / r).is_file()]
    assert not missing, missing


def test_every_page_is_covered_by_the_browser_check() -> None:
    src = (ROOT / "frontend" / "tests" / "browser_check.py").read_text(encoding="utf-8")
    listed = set(re.findall(r'"([a-z-]+\.html)"', src.split("PAGES =", 1)[1].split("]", 1)[0]))
    assert listed == {p.name for p in PAGES}


# ---------- performance budget ----------

def _size(path: Path, compressed: bool = False) -> int:
    data = path.read_bytes()
    return len(gzip.compress(data, 9)) if compressed else len(data)


SHARED = [SITE / "assets" / "css" / "site.css", SITE / "assets" / "js" / "site.js",
          SITE / "assets" / "fonts" / "Geist-Variable.woff2", SITE / "assets" / "fonts" / "GeistMono-Variable.woff2"]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_weight_budget(page: Path) -> None:
    extra = [SITE / "assets" / "js" / "audit-form.js"] if "audit-form.js" in html(page) else []
    wire = sum(_size(f, compressed=not f.suffix == ".woff2") for f in [page, *SHARED, *extra])
    assert wire <= 200_000, f"{page.name}: {wire} bytes over the wire (gzip), budget 200 KB"
    assert _size(page) <= 80_000, f"{page.name} HTML is {_size(page)} bytes"


def test_shared_asset_budgets() -> None:
    assert _size(SITE / "assets" / "css" / "site.css", compressed=True) <= 15_000
    js = sum(_size(f, compressed=True) for f in (SITE / "assets" / "js").glob("*.js"))
    assert js <= 10_000
    fonts = sum(_size(f) for f in (SITE / "assets" / "fonts").glob("*.woff2"))
    assert fonts <= 160_000


def test_no_images_or_third_party_requests() -> None:
    for page in PAGES:
        text = html(page)
        assert not re.search(r'\b(?:src|href)="https?://', text), page.name
        assert "<img" not in text, f"{page.name}: images must be inline SVG or have explicit dimensions"


# ---------- claims sweep ----------

FORBIDDEN = [
    r"\bguarantee", r"\b10x\b", r"enterprise[- ]grade", r"world[- ]class", r"best[- ]in[- ]class",
    r"revolutionar", r"\bAGI\b", r"effortless", r"seamless", r"production[- ]ready", r"battle[- ]tested",
    r"\breplaces? (?:langgraph|crewai)", r"build ai agents", r"\bunlimited savings", r"cut costs? by \d",
    r"trusted by", r"our customers", r"\bSOC ?2\b", r"\buptime\b", r"\bfunded\b",
]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_no_unsupported_marketing_claims(page: Path) -> None:
    text = visible_text(page)
    hits = [pat for pat in FORBIDDEN if re.search(pat, text, re.I)]
    assert not hits, f"{page.name}: {hits}"


@pytest.mark.parametrize("page", PUBLIC_PAGES, ids=lambda p: p.name)
def test_benchmark_context_is_never_far_from_a_headline_figure(page: Path) -> None:
    # A headline savings number must sit in the same card as the words that scope it.
    text = html(page)
    for card in re.findall(r'<article class="card[^"]*">(.*?)</article>', text, re.S):
        if 'class="metric' in card and re.search(r"\d+(?:\.\d+)?%", card):
            assert re.search(r"benchmark|questions|examples|workflow patterns|judge", card, re.I), card[:120]


# ---------- JavaScript ----------

@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("script", sorted((SITE / "assets" / "js").glob("*.js")), ids=lambda p: p.name)
def test_javascript_parses(script: Path) -> None:
    result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
