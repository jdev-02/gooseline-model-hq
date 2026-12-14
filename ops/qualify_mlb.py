"""Qualifying-bar report for each MLB market.

  uv run python -m ops.qualify_mlb            # counted bets only (frozen config, window open)
  uv run python -m ops.qualify_mlb --pilot    # every forward bet, marked as not counting
  uv run python -m ops.qualify_mlb --pilot --no-fetch   # closing quotes from the cache only

Forward bets come from src/mlb/forward.py (latest run strictly before first
pitch, read with the site's flag rule). Closing quotes come from Kalshi's public 1-minute
candles (src/core/kalshi.closing_quotes), cached in data/kalshi_close_cache.csv.
The bar itself is src/core/qualify.evaluate; the rule is written out in
docs/methodology.md, "Qualifying bar".

Writes figures/mlb/qualify_report.txt and figures/mlb/qualify_bets.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import qualify  # noqa: E402
from src.core.kalshi import CLOSE_CACHE, closing_quotes  # noqa: E402
from src.core.kalshi_archive import history  # noqa: E402
from src.mlb import forward  # noqa: E402
from src.mlb.compile import DATA  # noqa: E402
from src.mlb.freeze import MANIFEST, load_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_TXT = ROOT / "figures" / "mlb" / "qualify_report.txt"
OUT_CSV = ROOT / "figures" / "mlb" / "qualify_bets.csv"
MARKETS = ["ML", "SPREAD", "FAVNO", "TOTAL"]


def _pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"


def _c(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.2f}c"


def market_lines(name, b):
    if not len(b):
        return [name, "  no bets", "  FAIL (" + ", ".join(qualify.CHECKS) + ")"]
    r = qualify.evaluate(b)
    verdict = "PASS" if r["pass"] else "FAIL (" + ", ".join(qualify.failed(r)) + ")"
    return [
        f"{name}",
        f"  bets {r['n']} of {qualify.MIN_BETS} needed, {r['first']} to {r['last']} "
        f"(3-month span: {'yes' if r['size_months'] else 'no'})",
        f"  ROI after fees {_pct(r['roi'])} against a threshold of "
        f"{_pct(r['roi_threshold'])}; recent half {_pct(r['recent_roi'])} on {r['recent_n']}",
        f"  CLV mean {_c(r['clv_mean'])}, 95% lower end {_c(r['clv_lb'])}, "
        f"coverage {r['clv_n']}/{r['n']}",
        f"  info: ROI 90% lower bound {_pct(r['roi_lb90_info'])}; "
        f"rolling last {qualify.ROLLING_STOP} ROI {_pct(r['rolling_roi_info'])}",
        f"  {verdict}",
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="include bets that do not count (before the freeze or window)")
    ap.add_argument("--no-fetch", action="store_true",
                    help="use cached closing quotes only")
    ap.add_argument("--sleep", type=float, default=0.25)
    a = ap.parse_args(argv)

    log = pd.read_csv(DATA / "narrative" / "log.csv", low_memory=False)
    games = pd.read_csv(DATA / "games.csv", low_memory=False,
                        usecols=["game_pk", "gameday", "game_datetime_utc", "game_number",
                                 "played", "result", "home_score", "away_score"])
    manifest = load_manifest() if MANIFEST.exists() else {}
    bets, stats = forward.build_bets(log, games, manifest)

    # Since 2026-12-14 ops/paper_trade.py reads the same pregame runs with the
    # same flag rule, so the paper record and the forward set should agree.
    paper = pd.read_csv(DATA / "paper_trades.csv")
    pkeys = set(zip(paper["game_pk"].astype(int), paper["pick"].astype(str)))
    fkeys = (set(zip(bets["game_pk"].astype(int), bets["pick"].astype(str)))
             if len(bets) else set())
    agree = len(pkeys & fkeys)

    counted = bets[bets["counts"]] if len(bets) else bets
    use = bets if a.pilot else counted
    if len(use):
        idx = forward.ticker_index({s: history(s, "ticker, event_ticker")
                                    for s in ("KXMLBGAME", "KXMLBSPREAD", "KXMLBTOTAL")})
        use = forward.attach_tickers(use, idx)
        reqs = [(s, t, st.to_pydatetime()) for s, t, st in
                use.loc[use["ticker"].notna(), ["series", "ticker", "start_utc"]]
                .drop_duplicates().itertuples(index=False)]
        quotes = closing_quotes(reqs, CLOSE_CACHE, fetch=not a.no_fetch, sleep=a.sleep)
        use = forward.add_clv(use, quotes)

    head = []
    if a.pilot:
        head += ["PILOT 2026, does not count toward the bar.",
                 "Every forward bet is included; none was made under the frozen config.", ""]
    head += [
        "MLB qualifying-bar report",
        f"manifest config_hash {manifest.get('config_hash')}, "
        f"window_start {manifest.get('window_start')}",
        f"bets in this report {len(use)}; counting toward the bar {len(counted)}",
        "",
        "Forward-bet filter (src/mlb/forward.py):",
        f"  log rows {stats['log_rows']}, of which logged at or after first pitch "
        f"{stats['post_start_rows']}",
        f"  games with no run before first pitch {stats['games_no_pregame_run']} "
        f"of {stats['games_logged']}",
        f"  paper record and forward bets agree on {agree} bets "
        f"(paper {len(pkeys)}, forward {len(fkeys)})",
        f"  flags dropped by the site's flag rule (kept by the old >= 0.04 rule): "
        f"{stats['flags_dropped_strict_bar']}",
    ]
    if len(use):
        cov = use["clv"].notna()
        stale = use.loc[cov, "close_mins_before"]
        head += [
            f"  tickers found {int(use['ticker'].notna().sum())}/{len(use)}; "
            f"closing quotes {int(cov.sum())}/{len(use)}"
            + (f", quote age at first pitch median {stale.median():.0f} min, "
               f"max {stale.max():.0f} min" if len(stale) else ""),
        ]
    head.append("")
    body = []
    for m in MARKETS:
        b = use[use["kind"] == m] if len(use) else use
        body += market_lines(f"MLB {m.lower() if m != 'ML' else 'moneyline'}", b) + [""]
    if len(use):
        for side in ("OVER", "UNDER"):
            b = use[(use["kind"] == "TOTAL") & use["market"].str.startswith(side)]
            body += market_lines(f"info only: MLB totals, {side.lower()}s", b) + [""]
    text = "\n".join(head + body)
    print(text)
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text(text + "\n")
    if len(use):
        cols = ["date", "game_pk", "kind", "market", "pick", "side", "ticker", "run_utc",
                "start_utc", "mins_before_start", "ask", "p_model", "edge", "won", "fee",
                "stake", "pnl", "close_cost", "close_mins_before", "clv", "config_hash",
                "counts"]
        use[cols].to_csv(OUT_CSV, index=False)


if __name__ == "__main__":
    main()
