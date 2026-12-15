"""The site's flag rule as src/core/flags.extract_flags reads it (strict=True).

Moneylines follow the verdict, because rundown.verdict_for decides HIGH VALUE
on the unrounded edge while the log keeps it rounded to 3 decimals. Run line,
favorite no-cover and totals follow the logged edge, strictly above the bar,
as labels.spread_flag and totals_flag read it. strict=False is the old >= rule
the NFL paper record still uses. Synthetic rows, no I/O."""
from types import SimpleNamespace

import numpy as np

from src.core.flags import extract_flags

BAR = 0.04


def _r(**kw):
    base = dict(date="2026-09-20", away="BOS", home="NYY", p_home=0.60,
                mkt_home=0.50, mkt_away=0.52, edge=np.nan, verdict="",
                price_age_min=0.0,
                spread_edge=np.nan, spread_call="", spread_price=np.nan, spread_p=np.nan,
                favno_edge=np.nan, favno_call="", favno_price=np.nan, favno_p=np.nan,
                total_edge=np.nan, total_call="", p_over_8_5=0.55,
                mkt_over_8_5=0.50, mkt_under_8_5=np.nan)
    base.update(kw)
    return SimpleNamespace(**base)


def _markets(r, strict=True):
    return [b["market"] for b in extract_flags(r, 1, 3.0, 9.0, BAR, strict=strict)]


def test_ml_high_value_at_a_rounded_040_counts():
    assert _markets(_r(edge=0.040, verdict="HIGH VALUE &mdash; NYY")) == ["ML"]


def test_ml_cautious_at_040_does_not_count():
    assert _markets(_r(edge=0.040, verdict="CAUTIOUS &mdash; NYY")) == []


def test_ml_stale_never_counts():
    assert _markets(_r(edge=0.09, verdict="STALE &mdash; NYY")) == []
    assert _markets(_r(edge=0.09, verdict="STALE &mdash; NYY"), strict=False) == []


def test_ml_legacy_candidate_label_counts():
    assert _markets(_r(edge=0.055, verdict="CANDIDATE NYY")) == ["ML"]


def test_ml_edge_stays_a_floor():
    assert _markets(_r(edge=0.039, verdict="HIGH VALUE &mdash; NYY")) == []


def test_total_needs_more_than_040_logged():
    call = dict(total_call="OVER 8.5")
    assert _markets(_r(total_edge=0.040, **call)) == []
    assert _markets(_r(total_edge=0.041, **call)) == ["OVER 8.5"]


def test_spread_needs_more_than_040_logged():
    call = dict(spread_call="NYY -1.5", spread_price=0.40, spread_p=0.45)
    assert _markets(_r(spread_edge=0.040, **call)) == []
    assert _markets(_r(spread_edge=0.041, **call)) == ["SPREAD"]


def test_no_edge_call_never_counts():
    assert _markets(_r(total_edge=0.09, total_call="no edge (best OVER 8.5)")) == []


def test_loose_rule_is_still_greater_or_equal():
    r = _r(edge=0.040, verdict="CAUTIOUS &mdash; NYY", total_edge=0.040, total_call="OVER 8.5")
    assert _markets(r, strict=False) == ["ML", "OVER 8.5"]
