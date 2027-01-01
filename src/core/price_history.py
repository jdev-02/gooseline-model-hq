"""Use the private data repo's price history for a live run.

  python -m src.core.price_history ../pricedata data

Live runs price from the API; this history is only their fallback. So nothing
here fails a run, and the copy happens only when the private history reads
cleanly and is newer than the one already in place.
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def newest(db) -> str:
    """Latest snapshot time in db, or "" when it cannot be read."""
    if not Path(db).is_file():
        return ""
    try:
        con = sqlite3.connect(db)
        try:
            return con.execute("SELECT MAX(ts_utc) FROM snapshots").fetchone()[0] or ""
        finally:
            con.close()
    except sqlite3.Error:
        return ""


def use(private, data, now=None) -> list[str]:
    """Copy private history over `data` when newer; return warnings."""
    private, data = Path(private), Path(data)
    last = newest(private / "kalshi_prices.db")
    if not last:
        return ["no readable private price history; using the public copy"]
    warnings = []
    if last > newest(data / "kalshi_prices.db"):
        data.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(private / "kalshi_prices.db", data / "kalshi_prices.db")
        for gz in (private / "kalshi_archive").glob("*.db.gz"):
            (data / "kalshi_archive").mkdir(exist_ok=True)
            shutil.copyfile(gz, data / "kalshi_archive" / gz.name)
    now = now or datetime.now(timezone.utc)
    if now - datetime.fromisoformat(last) > timedelta(days=1):
        warnings.append(f"private price history is more than a day old (last: {last})")
    return warnings


if __name__ == "__main__":
    for w in use(sys.argv[1], sys.argv[2]):
        print(f"::warning::{w}")
