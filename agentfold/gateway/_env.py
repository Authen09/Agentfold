"""Minimal .env loader for the gateway's live entry points (launcher, measure, live test).

Dependency-free: parses ``KEY=VALUE`` lines and sets them in the environment
only when not already set (an exported value wins). Secrets are never printed or
logged here — the provider reads ``ANTHROPIC_API_KEY`` from the environment.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Load ``KEY=VALUE`` pairs from ``path`` into ``os.environ`` (setdefault)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
