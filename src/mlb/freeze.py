"""Freeze the live MLB configs for the forward record.

The forward record counts a pick only if the rules that produced it were
frozen (docs/methodology.md, "Forward record"). data/mlb/config_freeze.json records
the sha256 of each live config file plus the edge bar, and one combined hash.
The rundown stamps the combined hash of what it actually loaded onto every
logged row (`config_hash`), so a bet counts only when its row's hash equals
the manifest's. Changing any config changes the hash; bets from then on stop
counting until the manifest is deliberately updated, which restarts the count.

  uv run python -m src.mlb.freeze            # print live hashes vs the manifest
  uv run python -m src.mlb.freeze --write    # (re)freeze: rewrite the manifest

Line endings are normalized before hashing, so a Windows checkout and the
Linux CI runner agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from src.mlb.compile import DATA

MANIFEST = DATA / "config_freeze.json"
CONFIG_FILES = ("model_config.json", "kalman_params.json", "totals_config.json")
EDGE_BAR = 0.04   # the flag bar the rundown and the site use (labels.THRESH)


def file_hash(path: Path) -> str:
    b = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def file_hashes(data_dir: Path = DATA) -> dict:
    return {name: file_hash(Path(data_dir) / name) for name in CONFIG_FILES}


def combine(files: dict, edge_bar: float) -> str:
    lines = [f"{k}:{files[k]}" for k in sorted(files)] + [f"edge_bar:{float(edge_bar)!r}"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def config_hash(data_dir: Path = DATA, edge_bar: float = EDGE_BAR) -> str:
    """Combined hash of the configs the rundown is about to use."""
    return combine(file_hashes(data_dir), edge_bar)


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(Path(path).read_text())


def write_manifest(path: Path = MANIFEST, data_dir: Path = DATA,
                   window_start: str | None = None) -> dict:
    files = file_hashes(data_dir)
    m = {
        "frozen_on": date.today().isoformat(),
        "window_start": window_start,
        "edge_bar": EDGE_BAR,
        "files": files,
        "config_hash": combine(files, EDGE_BAR),
        "note": ("Picks count in the forward record only when their logged "
                 "config_hash equals config_hash here and their date is on or "
                 "after window_start. Rewriting this file restarts the count."),
    }
    Path(path).write_text(json.dumps(m, indent=2) + "\n")
    return m


def counts(row_hash, row_date, manifest: dict) -> bool:
    """Does one logged pick count in the forward record?"""
    if not isinstance(row_hash, str) or row_hash != manifest.get("config_hash"):
        return False
    start = manifest.get("window_start")
    if not start:
        return False
    return str(row_date)[:10] >= str(start)[:10]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--window-start", default=None)
    a = ap.parse_args()
    if a.write:
        m = write_manifest(window_start=a.window_start)
        print(json.dumps(m, indent=2))
        return
    live = file_hashes()
    m = load_manifest() if MANIFEST.exists() else {"files": {}}
    for k, v in live.items():
        print(f"{k:22s} {'ok' if m['files'].get(k) == v else 'CHANGED'}  {v[:16]}")
    print(f"combined {config_hash()}  manifest {m.get('config_hash')}  "
          f"window_start {m.get('window_start')}")


if __name__ == "__main__":
    main()
