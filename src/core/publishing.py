"""The setting for publishing price data: publishing.json at the repo root.

    {"kalshi_prices": true}

Off, missing or unreadable all mean "do not publish". Finished picks skipped
that way are published by the next run with it on. Price snapshots taken while
it is off stay in the private data repo and are not copied back.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def prices_published(root=ROOT) -> bool:
    try:
        cfg = json.loads((Path(root) / "publishing.json").read_text(encoding="utf-8-sig"))
        return cfg["kalshi_prices"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False
