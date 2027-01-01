"""One Kalshi snapshot for NFL + MLB series (Task Scheduler friendly).

  uv run python ops/kalshi_snapshot.py            # one snapshot, exit
  uv run python ops/kalshi_snapshot.py --loop 15  # every 15 minutes
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.kalshi import append_snapshots, snapshot, DEFAULT_SERIES  # noqa: E402
from src.core.publishing import prices_published  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="data/kalshi_prices.db")
ap.add_argument("--private-dir", default=None,
                help="checkout of the private data repo. It always gets the snapshot; "
                     "--db gets it only when publishing.json allows")
ap.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
ap.add_argument("--loop", type=float, default=None, help="minutes between snapshots")
args = ap.parse_args()


def once() -> int:
    if not args.private_dir:
        return snapshot(args.db, args.series)
    # Fetch once, then add to each database on its own, so a bad private
    # copy cannot stop the public one.
    with tempfile.TemporaryDirectory() as td:
        fresh = Path(td) / "fresh.db"
        n = snapshot(fresh, args.series)
        saved = False
        private = Path(args.private_dir)
        try:
            append_snapshots(fresh, private / "kalshi_prices.db")
            saved = True
        except Exception as e:
            print(f"::error::private snapshot not saved ({type(e).__name__})")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
                fh.write(f"private_saved={str(saved).lower()}\n")
        if prices_published():
            append_snapshots(fresh, args.db)
        elif not saved:
            sys.exit("nowhere to write: private save failed and publishing is off")
    return n


while True:
    n = once()
    if args.loop is None:
        sys.exit(0 if n > 0 else 1)
    time.sleep(args.loop * 60)
