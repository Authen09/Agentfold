"""Pytest configuration: gate real-API tests behind --live.

Tests marked ``@pytest.mark.live`` hit a real provider and cost money. They are
skipped unless the suite is run with ``pytest --live``.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.live against real LLM providers (costs money)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--live"):
        return
    skip_live = pytest.mark.skip(reason="needs --live to run against a real provider")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
