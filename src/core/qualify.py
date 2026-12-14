"""The qualifying bar: when has a market proven it makes money?

Approved by Jon on 2026-12-13 (#133). Betting stays personal until a market
passes; only then is moving it into the business evaluated. The bar is judged
per market (one sport and one bet kind, e.g. MLB totals), on forward bets
only. docs/methodology.md, "Qualifying bar", is the written rule; this module
is the arithmetic, with no I/O.

A market qualifies only when all of these hold:
  1. forward     every bet was flagged by the system and logged with its price
                 before the game started (the caller builds that set; see
                 src/mlb/forward.py).
  2. frozen      every bet came from the frozen config (the caller filters on
                 the config hash; see src/mlb/freeze.py).
  3. size        at least MIN_BETS settled bets, spanning at least MIN_MONTHS
                 calendar months.
  4. profit      ROI after fees >= ROI_K / sqrt(N), and the most recent half
                 of the bets is profitable too.
  5. close       mean closing-line value is positive and the lower end of its
                 95% interval is above 0.
After a pass: re-check monthly, and stop if ROI over the last ROLLING_STOP
bets goes negative.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MIN_BETS = 400
MIN_MONTHS = 3
ROI_K = 1.4          # ROI threshold is ROI_K / sqrt(N): about +7% at 400 bets
CLV_Z = 1.96         # lower end of the 95% interval on mean CLV
ROLLING_STOP = 200
ROI_INFO_Z = 1.2816  # one-sided 90%, reported for information only
CHECKS = ("size_bets", "size_months", "roi_bar", "recent_half", "clv_bar")


def recent_half(dates) -> pd.Series:
    """Boolean mask: rows dated on or after the middle distinct date.

    The same cut src/mlb/labels.market_record uses for the tier rule, so the
    bar's "recent half" and the card's "recent half" never disagree."""
    dates = pd.Series(dates)
    uniq = sorted(dates.unique())
    if not uniq:
        return pd.Series(False, index=dates.index)
    cut = uniq[len(uniq) // 2]
    return dates >= cut


def clv(entry_cost, close_cost):
    """Closing-line value in cents on the side bought.

    Both costs are the price of the side actually bought, before fees: a YES
    side's cost is the YES ask; a NO side's cost is 1 minus the YES bid.
    Positive means the bet got a better price than the market closed at."""
    return 100.0 * (np.asarray(close_cost, dtype=float) - np.asarray(entry_cost, dtype=float))


def roi_threshold(n: int) -> float:
    return ROI_K / math.sqrt(n) if n > 0 else math.inf


def _months_ok(dates) -> bool:
    d = pd.to_datetime(pd.Series(dates))
    if d.empty:
        return False
    return d.max() >= d.min() + pd.DateOffset(months=MIN_MONTHS)


def evaluate(bets: pd.DataFrame) -> dict:
    """bets: one row per settled forward bet with columns
    date, stake, pnl, and optionally clv (cents; NaN where no closing quote).

    Returns the five checkable conditions (3 to 5 here; 1 and 2 are enforced
    by whoever builds `bets`) as named booleans plus `pass`, and the numbers
    behind them."""
    b = bets.copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values("date", kind="stable").reset_index(drop=True)
    n = int(len(b))
    staked = float(b["stake"].sum()) if n else 0.0
    roi = float(b["pnl"].sum() / staked) if staked else float("nan")
    thr = roi_threshold(n)

    rec = b[recent_half(b["date"]).values] if n else b
    rec_staked = float(rec["stake"].sum()) if len(rec) else 0.0
    recent_roi = float(rec["pnl"].sum() / rec_staked) if rec_staked else float("nan")

    c = b["clv"].astype(float).dropna() if "clv" in b else pd.Series(dtype=float)
    clv_n = int(len(c))
    clv_mean = float(c.mean()) if clv_n else float("nan")
    clv_sd = float(c.std(ddof=1)) if clv_n > 1 else float("nan")
    clv_lb = clv_mean - CLV_Z * clv_sd / math.sqrt(clv_n) if clv_n > 1 else float("nan")

    r = (b["pnl"] / b["stake"]).astype(float) if n else pd.Series(dtype=float)
    roi_lb90 = (float(r.mean() - ROI_INFO_Z * r.std(ddof=1) / math.sqrt(n))
                if n > 1 else float("nan"))
    last = b.tail(ROLLING_STOP)
    rolling_roi = (float(last["pnl"].sum() / last["stake"].sum())
                   if n >= ROLLING_STOP and last["stake"].sum() else float("nan"))

    checks = {
        "size_bets": n >= MIN_BETS,
        "size_months": _months_ok(b["date"]),
        "roi_bar": bool(n and np.isfinite(roi) and roi >= thr),
        "recent_half": bool(np.isfinite(recent_roi) and recent_roi > 0),
        "clv_bar": bool(clv_n > 1 and clv_mean > 0 and clv_lb > 0),
    }
    return {
        **checks,
        "pass": all(checks.values()),
        "n": n,
        "first": b["date"].min().date().isoformat() if n else None,
        "last": b["date"].max().date().isoformat() if n else None,
        "roi": roi,
        "roi_threshold": thr,
        "recent_n": int(len(rec)),
        "recent_roi": recent_roi,
        "clv_n": clv_n,
        "clv_coverage": clv_n / n if n else float("nan"),
        "clv_mean": clv_mean,
        "clv_lb": clv_lb,
        "roi_lb90_info": roi_lb90,
        "rolling_roi_info": rolling_roi,
        "stop_info": bool(np.isfinite(rolling_roi) and rolling_roi < 0),
    }


def failed(result: dict) -> list[str]:
    return [k for k in CHECKS
            if not result[k]]
