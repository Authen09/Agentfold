"""The marketing site must not invent numbers.

Every benchmark figure on frontend/site/index.html has to match
docs/phase1_final_verdict.md exactly. These tests parse the verdict table and
compare it against the cards, the full results table and every percentage that
appears anywhere on the page.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERDICT_MD = ROOT / "docs" / "phase1_final_verdict.md"
SITE_DIR = ROOT / "frontend" / "site"
INDEX = SITE_DIR / "index.html"
SCRIPT = SITE_DIR / "script.js"

FEATURED = [
    "research_report",
    "self_correct_extraction",
    "reflection",
    "rag_answer",
    "code_review_fix",
    "router_solver",
]

VERDICT_ICON_TO_CATEGORY = {"✅": "helps", "➖": "mixed", "❌": "hurts"}


def _clean(cell: str) -> str:
    return cell.replace("**", "").strip()


def _verdict_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line in VERDICT_MD.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Workflow") or line.startswith("|---"):
            continue
        cells = [_clean(c) for c in line.strip().strip("|").split("|")]
        if len(cells) != 5:
            continue
        workflow, savings, sonnet, haiku, verdict = cells
        sonnet_pct, sonnet_rec = re.match(r"(\d+%) \((.+)\)", sonnet).groups()  # type: ignore[union-attr]
        haiku_pct, haiku_rec = re.match(r"(\d+%) \((.+)\)", haiku).groups()  # type: ignore[union-attr]
        rows[workflow] = {
            "savings": savings,
            "sonnet": sonnet_pct,
            "sonnet_record": sonnet_rec,
            "haiku": haiku_pct,
            "haiku_record": haiku_rec,
            "category": VERDICT_ICON_TO_CATEGORY[verdict[0]],
        }
    return rows


def _html() -> str:
    return INDEX.read_text(encoding="utf-8")


def _block(html: str, tag: str, workflow: str) -> str:
    m = re.search(
        rf'<{tag}\b[^>]*data-workflow="{workflow}"[^>]*>(.*?)</{tag}>', html, re.S
    )
    assert m, f"no <{tag}> for {workflow}"
    return m.group(0)


def _field(block: str, name: str) -> str:
    m = re.search(rf'data-field="{name}"[^>]*>([^<]*)<', block)
    assert m, f"missing data-field={name!r}"
    return m.group(1).strip()


def test_verdict_doc_parses_all_ten_workflows() -> None:
    rows = _verdict_rows()
    assert len(rows) == 10
    assert set(FEATURED) <= set(rows)


def test_site_files_exist() -> None:
    assert INDEX.is_file()
    assert SCRIPT.is_file()
    assert (SITE_DIR / "styles.css").is_file()


def test_cards_are_exactly_the_six_featured_workflows_in_order() -> None:
    found = re.findall(r'<article\b[^>]*data-workflow="([a-z_]+)"', _html())
    assert found == FEATURED


@pytest.mark.parametrize("workflow", FEATURED)
def test_card_figures_match_verdict_doc(workflow: str) -> None:
    row = _verdict_rows()[workflow]
    card = _block(_html(), "article", workflow)
    assert _field(card, "savings") == row["savings"]
    assert _field(card, "noloss") == row["sonnet"]
    assert _field(card, "record") == row["sonnet_record"]
    verdict = re.search(r'data-verdict="([a-z]+)"', card)
    assert verdict and verdict.group(1) == row["category"]


def test_full_table_matches_verdict_doc_for_all_ten() -> None:
    html = _html()
    for workflow, row in _verdict_rows().items():
        tr = _block(html, "tr", workflow)
        assert _field(tr, "savings") == row["savings"], workflow
        assert _field(tr, "sonnet") == row["sonnet"], workflow
        assert _field(tr, "sonnet_record") == row["sonnet_record"], workflow
        assert _field(tr, "haiku") == row["haiku"], workflow
        assert _field(tr, "haiku_record") == row["haiku_record"], workflow
        verdict = re.search(r'data-verdict="([a-z]+)"', tr)
        assert verdict and verdict.group(1) == row["category"], workflow


def test_every_percentage_on_the_page_appears_in_the_verdict_doc() -> None:
    doc = VERDICT_MD.read_text(encoding="utf-8")
    html = re.sub(r'style="[^"]*"', "", _html())  # bar widths are layout, not claims
    html = re.sub(r"<style\b.*?</style>", "", html, flags=re.S)
    claims = set(re.findall(r"[+−-]?~?\d+(?:\.\d+)?%", html))
    assert claims, "expected benchmark percentages on the page"
    missing = sorted(c for c in claims if c not in doc)
    assert not missing, f"figures not in verdict doc: {missing}"


def test_script_contains_no_benchmark_figures() -> None:
    assert not re.findall(r"\d+(?:\.\d+)?%", SCRIPT.read_text(encoding="utf-8"))


def test_router_solver_negative_result_is_shown() -> None:
    card = _block(_html(), "article", "router_solver")
    assert _field(card, "savings").startswith("−")
    assert 'data-verdict="hurts"' in card


def test_github_links_are_placeholders() -> None:
    html = _html()
    assert "github.com" not in html.lower()
    for href, text in re.findall(r'<a\b[^>]*href="([^"]*)"[^>]*>(.*?)</a>', html, re.S):
        if "github" in re.sub(r"<[^>]+>", "", text).lower():
            assert href == "#", f"GitHub link must be a # placeholder, got {href!r}"


def test_no_testimonials_or_logos() -> None:
    lowered = _html().lower()
    for word in ("testimonial", "trusted by", "our customers", "logo-cloud"):
        assert word not in lowered
