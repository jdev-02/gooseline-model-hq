"""The qualifying bar's arithmetic. Synthetic data only; each condition is
made to fail on its own edge case while the others hold."""
import numpy as np
import pandas as pd
import pytest

from src.core import qualify
from src.core.qualify import clv, evaluate, failed, recent_half, roi_threshold


def _bets(n=400, roi=0.10, months=4, clv_mean=2.0, clv_spread=1.0, start="2027-04-01"):
    """n flat $15 bets spread evenly over `months` months. Per-bet returns
    alternate around `roi` so the total ROI is exactly `roi` (n even)."""
    days = int(months * 31)
    dates = pd.Timestamp(start) + pd.to_timedelta(np.linspace(0, days, n).round(), unit="D")
    swing = np.where(np.arange(n) % 2 == 0, 0.5, -0.5)
    stake = np.full(n, 15.0)
    return pd.DataFrame({"date": dates, "stake": stake, "pnl": stake * (roi + swing),
                         "clv": clv_mean + clv_spread * np.where(np.arange(n) % 2 == 0, 1, -1)})


def test_clean_set_passes():
    r = evaluate(_bets())
    assert r["pass"], failed(r)
    assert r["n"] == 400 and r["clv_coverage"] == 1.0


def test_threshold_is_1_4_over_root_n():
    assert roi_threshold(400) == pytest.approx(0.07)
    assert roi_threshold(800) == pytest.approx(1.4 / np.sqrt(800))
    assert roi_threshold(0) == np.inf


def test_399_bets_fails_on_size_only():
    r = evaluate(_bets(n=400).iloc[:399])
    assert r["n"] == 399
    assert failed(r) == ["size_bets"]


def test_short_span_fails_on_months_only():
    r = evaluate(_bets(months=2.5))
    assert failed(r) == ["size_months"]


def test_roi_just_below_threshold_fails_just_above_passes():
    thr = roi_threshold(400)
    assert failed(evaluate(_bets(roi=thr - 1e-4))) == ["roi_bar"]
    assert evaluate(_bets(roi=thr + 1e-4))["pass"]


def test_negative_recent_half_fails():
    b = _bets(roi=0.10)
    rec = recent_half(b["date"]).values
    # Move profit from the recent half to the early half; total ROI unchanged.
    b.loc[rec, "pnl"] -= 15 * 0.40
    b.loc[~rec, "pnl"] += 15 * 0.40 * rec.sum() / (~rec).sum()
    r = evaluate(b)
    assert r["roi"] == pytest.approx(0.10)
    assert r["recent_roi"] < 0
    assert failed(r) == ["recent_half"]


def test_clv_lower_bound_at_or_below_zero_fails():
    r = evaluate(_bets(clv_mean=0.1, clv_spread=5.0))
    assert r["clv_mean"] > 0 and r["clv_lb"] <= 0
    assert failed(r) == ["clv_bar"]
    assert failed(evaluate(_bets(clv_mean=-1.0))) == ["clv_bar"]


def test_missing_closing_quotes_are_coverage_not_zero():
    b = _bets()
    b.loc[::4, "clv"] = np.nan
    r = evaluate(b)
    assert r["clv_n"] == 300 and r["clv_coverage"] == 0.75
    assert r["clv_mean"] == pytest.approx(np.nanmean(b["clv"]))  # NaN skipped, not zero


def test_rolling_stop_is_reported_not_a_condition():
    b = _bets(roi=0.20)
    b.loc[b.index[-200:], "pnl"] = -15.0
    b.loc[b.index[:-200], "pnl"] += 15 * 0.60
    r = evaluate(b)
    assert r["stop_info"] and r["rolling_roi_info"] < 0
    assert "rolling" not in " ".join(failed(r))


def test_clv_sign_on_the_side_bought():
    # Bought YES at 40c, market closed asking 45c: 5 cents better than close.
    assert clv(0.40, 0.45) == pytest.approx(5.0)
    # Bought NO at 60c; close YES bid 0.42, so the NO closed costing 58c: -2c.
    assert clv(0.60, 1 - 0.42) == pytest.approx(-2.0)


def test_recent_half_matches_the_tier_rule_cut():
    """labels.market_record now calls recent_half; check it against the
    cut it used before (sorted distinct dates, middle one, on or after)."""
    rng = np.random.default_rng(3)
    dates = pd.Series(rng.choice(pd.date_range("2026-08-29", "2026-09-27").strftime("%Y-%m-%d"), 300))
    uniq = sorted(dates.unique())
    old = dates >= uniq[len(uniq) // 2]
    assert (recent_half(dates) == old).all()


def test_constants_match_the_approved_bar():
    assert (qualify.MIN_BETS, qualify.MIN_MONTHS, qualify.ROI_K, qualify.CLV_Z,
            qualify.ROLLING_STOP) == (400, 3, 1.4, 1.96, 200)
    r = evaluate(_bets())
    assert all(isinstance(r[k], bool) for k in qualify.CHECKS)
