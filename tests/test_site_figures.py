"""The website must not invent numbers, code, or capabilities.

Sources of truth:
  * docs/phase1_final_verdict.md  (compile benchmark)
  * docs/route_results.md         (routing benchmark)
  * docs/route_phase8.md          (routing recalibration, a negative result)
  * README.md, docs/gateway_deploy.md, docs/OVERVIEW.md (commands and config)

Every figure on every page must appear in a source doc, every benchmark row must
match exactly, every headline metric must sit next to its context, planned
capabilities must be labelled, and code samples must come from the repo's docs.
"""

from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "frontend" / "site"
VERDICT_MD = ROOT / "docs" / "phase1_final_verdict.md"
ROUTE_MD = ROOT / "docs" / "route_results.md"
ROUTE_P8_MD = ROOT / "docs" / "route_phase8.md"
FIGURE_SOURCES = [VERDICT_MD, ROUTE_MD, ROUTE_P8_MD]
CODE_SOURCES = [ROOT / "README.md", ROOT / "docs" / "gateway_deploy.md", ROOT / "docs" / "OVERVIEW.md"]
INDEX = SITE / "index.html"

VERDICT_ICON_TO_CATEGORY = {"✅": "helps", "➖": "mixed", "❌": "hurts"}


# ---------- a tiny DOM, enough to reason about structure ----------

BLOCKISH = {"p", "div", "li", "td", "th", "tr", "dt", "dd", "h1", "h2", "h3", "h4", "section", "article", "br"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class Node:
    def __init__(self, tag: str, attrs: dict[str, str], parent: Node | None) -> None:
        self.tag, self.attrs, self.parent = tag, attrs, parent
        self.children: list[Node | str] = []

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())

    def walk(self):
        for child in self.children:
            if isinstance(child, Node):
                yield child
                yield from child.walk()

    def text(self) -> str:
        parts = []
        for child in self.children:
            if isinstance(child, Node):
                # Block and table-cell boundaries render as whitespace.
                pad = " " if child.tag in BLOCKISH else ""
                parts.append(pad + child.text() + pad)
            else:
                parts.append(child)
        return re.sub(r"\s+", " ", "".join(parts)).strip()


class Builder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {k: v or "" for k, v in attrs}, self.cur)
        self.cur.children.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(Node(tag, {k: v or "" for k, v in attrs}, self.cur))

    def handle_endtag(self, tag):
        node = self.cur
        while node is not self.root and node.tag != tag:
            node = node.parent
        if node is not self.root:
            self.cur = node.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def dom(page: Path) -> Node:
    b = Builder()
    b.feed(page.read_text(encoding="utf-8"))
    return b.root


def pages() -> list[Path]:
    return sorted(SITE.glob("*.html"))


def field(node: Node, name: str) -> str:
    for n in node.walk():
        if n.attrs.get("data-field") == name:
            return n.text()
    raise AssertionError(f"missing data-field={name!r}")


# ---------- source parsing ----------

def _clean(cell: str) -> str:
    return cell.replace("**", "").strip()


def verdict_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line in VERDICT_MD.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith(("| Workflow", "|---")):
            continue
        cells = [_clean(c) for c in line.strip().strip("|").split("|")]
        if len(cells) != 5:
            continue
        workflow, savings, sonnet, haiku, verdict = cells
        s_pct, s_rec = re.match(r"(\d+%) \((.+)\)", sonnet).groups()  # type: ignore[union-attr]
        h_pct, h_rec = re.match(r"(\d+%) \((.+)\)", haiku).groups()  # type: ignore[union-attr]
        rows[workflow] = {
            "savings": savings, "sonnet": s_pct, "sonnet_record": s_rec,
            "haiku": h_pct, "haiku_record": h_rec,
            "category": VERDICT_ICON_TO_CATEGORY[verdict[0]],
        }
    return rows


def route_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    text = ROUTE_MD.read_text(encoding="utf-8")
    section = text.split("## Results", 1)[1].split("**Bootstrap", 1)[0]
    for line in section.splitlines():
        cells = [_clean(c) for c in line.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0] in ("strategy", "---") or set(cells[0]) <= {"-"}:
            continue
        name, quality, cost, _mean, full_rate = cells
        key = re.sub(r"[^a-z]+", "-", name.split("(")[0].strip().lower()).strip("-")
        rows[key] = {"quality": quality, "cost": cost, "full_rate": full_rate}
    return rows


def sources_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in FIGURE_SOURCES)


# ---------- sources parse ----------

def test_verdict_doc_parses_all_ten_workflows() -> None:
    assert len(verdict_rows()) == 10


def test_route_doc_parses_five_strategies() -> None:
    assert set(route_rows()) == {"always-cheap", "naive-heuristic", "cascade", "always-full", "oracle"}


# ---------- benchmark tables ----------

def test_homepage_compile_table_has_all_ten_workflows() -> None:
    found = {n.attrs["data-workflow"] for n in dom(INDEX).walk() if n.tag == "tr" and "data-workflow" in n.attrs}
    assert found == set(verdict_rows())


def test_homepage_route_table_has_all_five_strategies() -> None:
    found = {n.attrs["data-strategy"] for n in dom(INDEX).walk() if n.tag == "tr" and "data-strategy" in n.attrs}
    assert found == set(route_rows())


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_compile_rows_match_verdict_doc(page: Path) -> None:
    rows = verdict_rows()
    for tr in (n for n in dom(page).walk() if n.tag == "tr" and "data-workflow" in n.attrs):
        row = rows[tr.attrs["data-workflow"]]
        for name in ("savings", "sonnet", "sonnet_record", "haiku", "haiku_record"):
            assert field(tr, name) == row[name], (tr.attrs["data-workflow"], name)
        assert tr.attrs.get("data-verdict") == row["category"], tr.attrs["data-workflow"]


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_route_rows_match_route_doc(page: Path) -> None:
    rows = route_rows()
    for tr in (n for n in dom(page).walk() if n.tag == "tr" and "data-strategy" in n.attrs):
        row = rows[tr.attrs["data-strategy"]]
        for name in ("quality", "cost", "full_rate"):
            assert field(tr, name) == row[name], (tr.attrs["data-strategy"], name)


def test_router_solver_negative_result_is_shown() -> None:
    tr = next(n for n in dom(INDEX).walk() if n.tag == "tr" and n.attrs.get("data-workflow") == "router_solver")
    assert field(tr, "savings").startswith("−")


def test_latency_is_reported_as_not_measured() -> None:
    bench = next(n for n in dom(INDEX).walk() if n.attrs.get("id") == "benchmarks")
    assert re.search(r"latency[^.]*not (been )?measured", bench.text(), re.I)


# ---------- every figure is sourced ----------

def _visible_html(page: Path) -> str:
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<(style|script)\b.*?</\1>", "", text, flags=re.S)
    return re.sub(r'\s(style|d|viewBox|points|transform|width|height|x|y|x1|x2|y1|y2|cx|cy|r)="[^"]*"', "", text)


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_every_percentage_is_sourced(page: Path) -> None:
    src = sources_text()
    claims = set(re.findall(r"\d+(?:\.\d+)?%", _visible_html(page)))
    missing = sorted(c for c in claims if c not in src)
    assert not missing, f"figures not in any source doc: {missing}"


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_every_quality_score_and_dollar_figure_is_sourced(page: Path) -> None:
    src = sources_text()
    html = _visible_html(page)
    claims = set(re.findall(r"\b0\.\d{3}\b", html)) | set(re.findall(r"\$\d+(?:\.\d+)?", html))
    missing = sorted(c for c in claims if c not in src)
    assert not missing, f"figures not in any source doc: {missing}"


# ---------- context and labelling ----------

@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_every_metric_sits_next_to_its_context(page: Path) -> None:
    for n in dom(page).walk():
        if "metric" in n.classes:
            assert n.parent and any("metric-context" in d.classes for d in n.parent.walk()), (
                f"{n.text()!r} has no .metric-context beside it"
            )


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_status_blocks_carry_a_matching_badge(page: Path) -> None:
    for n in dom(page).walk():
        status = n.attrs.get("data-status")
        if status:
            assert status in {"live", "partial", "roadmap"}, status
            assert any(f"badge-{status}" in d.classes for d in n.walk()), (
                f"data-status={status!r} block lacks a visible badge: {n.text()[:60]!r}"
            )


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_previews_are_labelled_illustrative(page: Path) -> None:
    for n in dom(page).walk():
        if "data-illustrative" in n.attrs:
            assert "Illustrative" in n.text(), "preview must say it is illustrative"


def test_roadmap_pillars_are_not_presented_as_live() -> None:
    root = dom(INDEX)
    for section_id in ("observability", "evaluation", "governance"):
        section = next(n for n in root.walk() if n.attrs.get("id") == section_id)
        assert section.attrs.get("data-status") == "partial", section_id


# ---------- code comes from the repo ----------

def _pre_blocks(page: Path) -> list[str]:
    text = page.read_text(encoding="utf-8")
    blocks = re.findall(r"<pre\b[^>]*>(.*?)</pre>", text, re.S)
    return [html_lib.unescape(re.sub(r"<[^>]+>", "", b)) for b in blocks]


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_code_samples_come_from_repo_docs(page: Path) -> None:
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in CODE_SOURCES)
    corpus_lines = {re.sub(r"\s+", " ", line).strip() for line in corpus.splitlines()}
    invented = []
    for block in _pre_blocks(page):
        for line in block.splitlines():
            norm = re.sub(r"\s+", " ", line).strip()
            if not norm or norm.startswith(("#", "//")) or norm in {"{", "}", "},", ")", "]"}:
                continue
            if norm not in corpus_lines:
                invented.append(norm)
    assert not invented, "code lines not found in README/docs:\n" + "\n".join(invented)


# ---------- honesty guards ----------

@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_github_links_are_placeholders(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    assert "github.com" not in text.lower()
    for a in (n for n in dom(page).walk() if n.tag == "a"):
        if "github" in a.text().lower():
            assert a.attrs.get("href") == "#", "GitHub link must be a # placeholder"


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_no_testimonials_logos_or_pypi_claims(page: Path) -> None:
    lowered = page.read_text(encoding="utf-8").lower()
    for phrase in ("testimonial", "trusted by", "our customers", "logo-cloud", "soc 2", "uptime"):
        assert phrase not in lowered, phrase
    assert not re.search(r"pip install agentfold\b", lowered), "agentfold is not on PyPI"


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_pages_use_the_built_css_not_a_cdn(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    assert 'href="assets/css/site.css"' in text
    assert "cdn." not in text and "tailwindcss/browser" not in text


# ---------- the brief's homepage structure ----------

HOMEPAGE_SECTIONS = [
    ("hero", "Your AI infrastructure should be as intelligent as your AI."),
    ("problem", "AI adoption is scaling. Inference inefficiency scales with it."),
    ("architecture", "One optimisation layer. Multiple ways to eliminate wasted compute."),
    ("routing", "Don't spend full-model compute on every request."),
    ("compile", "Stop paying repeatedly for the same context."),
    ("observability", "Know exactly where your inference budget goes."),
    ("evaluation", "Optimisation without evaluation is just guesswork."),
    ("governance", "Set the rules for how your AI applications spend."),
    ("benchmarks", "We publish the trade-offs, not just the savings."),
    ("developers", "Integrate without rebuilding your AI stack."),
    ("get-started", "Build smarter AI systems. Spend compute more intelligently."),
]


def test_homepage_sections_follow_the_brief_in_order() -> None:
    root = dom(INDEX)
    sections = [n for n in root.walk() if n.tag == "section" and n.attrs.get("id")]
    assert [s.attrs["id"] for s in sections] == [sid for sid, _ in HOMEPAGE_SECTIONS]
    for section, (sid, headline) in zip(sections, HOMEPAGE_SECTIONS, strict=True):
        heading = next(n for n in section.walk() if n.tag in ("h1", "h2"))
        assert heading.text().replace("’", "'") == headline, sid


# ---------- phase 4 pages ----------

AGENTFOLD = ROOT / "agentfold"
BENCH_PAGE = SITE / "benchmarks.html"
DOCS_PAGE = SITE / "docs.html"
PLATFORM_PAGE = SITE / "platform.html"


def phase8_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    split = ""
    for line in ROUTE_P8_MD.read_text(encoding="utf-8").splitlines():
        cells = [_clean(c) for c in line.strip().strip("|").split("|")]
        if len(cells) != 5 or not line.startswith("|") or cells[1] in ("strategy", "---"):
            continue
        if cells[0]:
            split = cells[0].split()[0].lower()
        kind = "binary" if cells[1].startswith("binary") else "calibrated"
        rows[f"{split}-{kind}"] = {"quality": cells[2], "cost": cells[3], "full_rate": cells[4]}
    return rows


def test_phase8_doc_parses_four_rows() -> None:
    assert set(phase8_rows()) == {"test-binary", "test-calibrated", "full-binary", "full-calibrated"}


def test_benchmarks_page_carries_every_table() -> None:
    root = dom(BENCH_PAGE)
    rows = [n for n in root.walk() if n.tag == "tr"]
    assert {r.attrs["data-workflow"] for r in rows if "data-workflow" in r.attrs} == set(verdict_rows())
    assert {r.attrs["data-strategy"] for r in rows if "data-strategy" in r.attrs} == set(route_rows())
    assert {r.attrs["data-p8"] for r in rows if "data-p8" in r.attrs} == set(phase8_rows())


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_phase8_rows_match_doc(page: Path) -> None:
    rows = phase8_rows()
    for tr in (n for n in dom(page).walk() if n.tag == "tr" and "data-p8" in n.attrs):
        for name in ("quality", "cost", "full_rate"):
            assert field(tr, name) == rows[tr.attrs["data-p8"]][name], (tr.attrs["data-p8"], name)


def test_platform_page_states_each_pillar_status() -> None:
    root = dom(PLATFORM_PAGE)
    expected = {"routing": "live", "compile": "live", "observability": "partial",
                "evaluation": "partial", "governance": "partial"}
    for pillar_id, status in expected.items():
        node = next((n for n in root.walk() if n.attrs.get("id") == pillar_id), None)
        assert node is not None, pillar_id
        assert node.attrs.get("data-status") == status, pillar_id


def _cli_sources() -> str:
    files = [AGENTFOLD / "cli.py", AGENTFOLD / "gateway" / "__main__.py", AGENTFOLD / "gateway" / "dashboard.py",
             AGENTFOLD / "mcp_server.py", ROOT / "tests" / "conftest.py"]
    return "\n".join(f.read_text(encoding="utf-8") for f in files)


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_cli_flags_named_on_pages_exist(page: Path) -> None:
    src = _cli_sources()
    flags = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", dom(page).text()))
    missing = sorted(f for f in flags if f'"{f}"' not in src)
    assert not missing, f"flags not defined by any agentfold CLI: {missing}"


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.name)
def test_env_vars_named_on_pages_exist(page: Path) -> None:
    code = "\n".join(f.read_text(encoding="utf-8") for f in AGENTFOLD.rglob("*.py"))
    deploy = (ROOT / "docs" / "gateway_deploy.md").read_text(encoding="utf-8")
    names = set(re.findall(r"\b(?:GATEWAY|AGENTFOLD|ANTHROPIC|OPENAI|GEMINI)_[A-Z_]+\b", dom(page).text()))
    missing = sorted(n for n in names if n not in code and n not in deploy)
    assert not missing, f"environment variables not used by agentfold: {missing}"


def test_docs_config_keys_exist_in_gateway_config() -> None:
    config = (AGENTFOLD / "gateway" / "config.py").read_text(encoding="utf-8")
    keys = [n.text() for n in dom(DOCS_PAGE).walk() if "data-config-key" in n.attrs]
    assert len(keys) >= 10, "expected the per-route and per-key knobs to be documented"
    missing = sorted(k for k in keys if f'"{k}"' not in config and f"{k}:" not in config)
    assert not missing, f"config keys not in agentfold/gateway/config.py: {missing}"
