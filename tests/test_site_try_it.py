"""get-started.html: the "Try it" entries (Colab, the Space, MCP).

The site links nowhere external until a link is confirmed (its own rule), and a
bare "#" is reserved for the GitHub placeholder. So until the release the Colab and
Space entries show plain text, not a link, and carry their destination in
``data-release-url`` for the release step to turn into a real button.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend" / "site" / "get-started.html"


def _html() -> str:
    return PAGE.read_text(encoding="utf-8")


def _section() -> str:
    m = re.search(r'<section id="try-it".*?</section>', _html(), re.S)
    assert m, 'get-started.html needs a <section id="try-it">'
    return m.group(0)


def _entry(name: str) -> str:
    m = re.search(rf'<article[^>]*data-try="{name}".*?</article>', _section(), re.S)
    assert m, f"no Try-it entry for {name}"
    return m.group(0)


def test_try_it_has_colab_space_and_mcp() -> None:
    for name in ("colab", "space", "mcp"):
        _entry(name)


def test_hero_points_to_try_it() -> None:
    assert 'href="#try-it"' in _html()


def test_colab_entry_names_the_real_notebook_for_release() -> None:
    entry = _entry("colab")
    m = re.search(r'data-release-url="([^"]+)"', entry)
    assert m, "the Colab entry needs data-release-url"
    assert "<a " not in entry  # no live link before the release
    assert "opens with the 0.3.0 release" in entry
    target = m.group(1)
    assert target.startswith("https://colab.research.google.com/github/")
    notebook = target.split("/blob/main/", 1)[1]
    assert (ROOT / notebook).is_file(), f"Colab link points at a missing notebook: {notebook}"


def test_space_entry_waits_for_deployment() -> None:
    entry = _entry("space")
    assert 'data-release-url="' in entry and "<a " not in entry
    assert "opens with the 0.3.0 release" in entry
    assert "bundled example" in entry  # says plainly that it demos only the examples


def test_mcp_entry_shows_the_print_config_command() -> None:
    entry = _entry("mcp")
    assert "agentfold-mcp --print-config" in entry
    assert "inside your project" in entry  # the one thing people get wrong


def test_not_on_pypi_notice_stays_until_the_release_is_confirmed() -> None:
    assert "Not on PyPI yet" in _html()
