"""The forward record for MLB: picks made before first pitch, under locked settings.

A forward bet is one the system flagged and logged, with its price, before
the game started. The latest run strictly BEFORE the scheduled first pitch
(games.csv game_datetime_utc) is the one that counts, and a game with no such
run contributes nothing. Since 2026-12-14 ops/paper_trade.py picks MLB runs
with pregame_runs too; before that it kept the last run whenever it ran, so 7
of the 335 trades in 2026 came from runs logged after first pitch.

Flags are read with the same function paper_trade.py uses
(src/core/flags.extract_flags, strict=True), which is the site's flag rule:
the HIGH VALUE verdict for moneylines, a logged edge > 0.04 with a call for
the other markets. Every flag counts, whatever the market's tier that day:
the tier is computed from this same record, so filtering on it would be
circular.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.flags import extract_flags
from src.core.kalshi import (MLB_ALIASES, kalshi_fee, mlb_event_key, mlb_spread_key,
                             mlb_total_key)
from src.mlb.freeze import EDGE_BAR, counts

STAKE = 1.0   # one flat unit per pick: the record is read in units
SERIES = {"ML": "KXMLBGAME", "SPREAD": "KXMLBSPREAD", "FAVNO": "KXMLBSPREAD",
          "TOTAL": "KXMLBTOTAL"}
_PARSERS = {"KXMLBGAME": mlb_event_key, "KXMLBSPREAD": mlb_spread_key,
            "KXMLBTOTAL": mlb_total_key}


def _utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")


def _prep(log):
    log = log.copy()
    log["run_utc"] = _utc(log["run_ts"])
    return log.rename(columns={c: c.replace(".", "_") for c in log.columns if "." in c})


def pregame_runs(log: pd.DataFrame, games: pd.DataFrame):
    """Latest logged run per game_pk strictly before scheduled first pitch.

    Returns (runs, stats): runs has the log columns (dots -> underscores) plus
    run_utc and start_utc; stats counts what was excluded."""
    log = _prep(log)
    start = games.set_index("game_pk")["game_datetime_utc"].pipe(_utc)
    log["game_pk"] = log["game_pk"].astype(int)
    log["start_utc"] = log["game_pk"].map(start)
    known = log["start_utc"].notna() & log["run_utc"].notna()
    pre = log[known & (log["run_utc"] < log["start_utc"])]
    runs = pre.sort_values("run_utc", kind="stable").drop_duplicates("game_pk", keep="last")
    games_logged = set(log.loc[known, "game_pk"])
    stats = {
        "log_rows": int(len(log)),
        "post_start_rows": int((known & (log["run_utc"] >= log["start_utc"])).sum()),
        "games_logged": len(games_logged),
        "games_no_pregame_run": len(games_logged - set(runs["game_pk"])),
        "rows_no_start_time": int((~known).sum()),
    }
    return runs.reset_index(drop=True), stats


def _contract(market, pick, home, away):
    """-> (kind, series, contract key, side) for one flag.

    side is YES or NO; the cost of a NO is 1 minus the contract's YES bid.
    Keys match the parse callbacks in src/core/kalshi.py."""
    if market == "ML":
        return "ML", SERIES["ML"], pick, "YES"
    if market == "SPREAD":                       # "TEX -1.5" or "TEX +1.5"
        team, line = pick.split()
        if line.startswith("-"):
            return "SPREAD", SERIES["SPREAD"], f"{team}:{line[1:]}", "YES"
        opp = away if team == home else home
        return "SPREAD", SERIES["SPREAD"], f"{opp}:{line[1:]}", "NO"
    if market == "FAVNO":                        # "TEX NO -1.5"
        team, _, line = pick.split()
        return "FAVNO", SERIES["FAVNO"], f"{team}:{line.lstrip('-')}", "NO"
    direction, line = market.split()             # "OVER 8.5" / "UNDER 8.5"
    return "TOTAL", SERIES["TOTAL"], f"{float(line):g}", "YES" if direction == "OVER" else "NO"


def build_bets(log: pd.DataFrame, games: pd.DataFrame, manifest: dict | None = None,
               min_edge: float = EDGE_BAR, stake: float = STAKE):
    """Forward bets from the narrative log, one row per flag, settled games only.

    Returns (bets, stats)."""
    runs, stats = pregame_runs(log, games)
    g = games.set_index("game_pk")
    rows, loose = [], 0
    for r in runs.itertuples(index=False):
        pk = int(r.game_pk)
        if pk not in g.index or not bool(g.loc[pk, "played"]):
            continue
        result = float(g.loc[pk, "result"])
        total = float(g.loc[pk, "home_score"] + g.loc[pk, "away_score"])
        strict = extract_flags(r, pk, result, total, min_edge, strict=True)
        loose += len(extract_flags(r, pk, result, total, min_edge, strict=False)) - len(strict)
        for b in strict:
            kind, series, key, side = _contract(b["market"], b["pick"], r.home, r.away)
            b.update(kind=kind, series=series, contract_key=key, side=side,
                     home=r.home, away=r.away, run_utc=r.run_utc, start_utc=r.start_utc,
                     gameday=str(g.loc[pk, "gameday"])[:10],
                     game_number=int(g.loc[pk, "game_number"]),
                     config_hash=getattr(r, "config_hash", np.nan))
            rows.append(b)
    stats["flags_dropped_strict_bar"] = int(loose)
    if not rows:
        return pd.DataFrame(), stats
    t = pd.DataFrame(rows)
    t["mins_before_start"] = (t["start_utc"] - t["run_utc"]).dt.total_seconds() / 60
    t["fee"] = t["ask"].clip(0.01, 0.99).map(kalshi_fee)
    t["cost_per_contract"] = t["ask"] + t["fee"]
    t["stake"] = stake
    t["contracts"] = t["stake"] / t["cost_per_contract"]
    t["pnl"] = np.where(t["won"], t["contracts"] - t["stake"], -t["stake"]).round(2)
    m = manifest or {}
    t["counts"] = [counts(h, d, m) for h, d in zip(t["config_hash"], t["date"])]
    return t, stats


def ticker_index(history_frames: dict) -> dict:
    """{series: {(date, away, home, game_no): {contract key: ticker}}} from
    snapshot history (src/core/kalshi_archive.history)."""
    idx = {}
    for series, h in history_frames.items():
        parse = _PARSERS[series]
        out = idx.setdefault(series, {})
        if h is None or not len(h):
            continue
        for ev, tk in h[["event_ticker", "ticker"]].drop_duplicates().itertuples(index=False):
            p = parse(ev or "", tk or "")
            if p:
                out.setdefault(p[0], {})[p[1]] = tk
    return idx


def _lookup(events, date, away, home, game_number):
    for a in MLB_ALIASES.get(away, [away]):
        for h in MLB_ALIASES.get(home, [home]):
            ev = events.get((str(date), a, h, game_number))
            if ev:
                return ev, a, h
    return None, away, home


def attach_tickers(bets: pd.DataFrame, idx: dict) -> pd.DataFrame:
    """Add the Kalshi market ticker for each bet (NaN when not found)."""
    out = []
    for b in bets.itertuples(index=False):
        ev, a, h = _lookup(idx.get(b.series, {}), b.gameday, b.away, b.home, b.game_number)
        if ev is None:
            out.append(np.nan)
            continue
        key = b.contract_key
        if b.series == "KXMLBGAME":
            key = a if key == b.away else h if key == b.home else key
        elif b.series == "KXMLBSPREAD":
            team, line = key.split(":")
            team = a if team == b.away else h if team == b.home else team
            key = f"{team}:{line}"
        out.append(ev.get(key, np.nan))
    bets = bets.copy()
    bets["ticker"] = out
    return bets


def add_clv(bets: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Join closing quotes (src/core/kalshi.closing_quotes) and compute CLV in
    cents on the side bought: close cost minus entry cost."""
    from src.core.metrics import clv
    q = quotes.copy()
    q["start_utc"] = _utc(q["start_utc"])
    b = bets.merge(q[["ticker", "start_utc", "yes_bid", "yes_ask", "mins_before"]],
                   on=["ticker", "start_utc"], how="left")
    close_cost = np.where(b["side"] == "YES", b["yes_ask"], 1 - b["yes_bid"])
    b["close_cost"] = close_cost
    b["clv"] = clv(b["ask"], b["close_cost"])
    b = b.rename(columns={"mins_before": "close_mins_before"})
    return b
