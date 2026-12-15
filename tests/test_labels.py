"""The flag helpers and the tier-rule hook. The real tier rule is not part of
this repository; these tests use a stand-in rule. Synthetic ledgers only."""
import pandas as pd
import pytest

from src.mlb import labels


class StandIn:
    """A fixed word per market, so the plumbing can be tested on its own."""

    def __init__(self, words):
        self.words = words

    def action(self, kind):
        return self.words.get(kind, "pass")

    def why_not(self, kind):
        return f"stand-in reason for {kind}"

    def word(self, tier):
        return {"bet": "WORD-A", "small": "WORD-B"}.get(tier, "PASS")

    def unit(self, tier):
        return ""

    def size_note(self, kind, tier, record, why):
        return ""

    def start_note(self):
        return ""

    def intro_html(self):
        return ""


@pytest.fixture(autouse=True)
def _reset_rule():
    yield
    labels.set_tier_rule(None)


def _ledger(tmp_path, monkeypatch, rows):
    p = tmp_path / "paper_trades.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    monkeypatch.setattr(labels, "DATA", tmp_path)
    return p


def _rows(market, n, pnl_each, start="2026-08-01"):
    dates = pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d")
    return [dict(date=d, market=market, stake=1.0, pnl=pnl_each, won=int(pnl_each > 0))
            for d in dates]


def _row(total_call="OVER 9.5", total_edge=0.06, verdict="HIGH VALUE &mdash; SF", edge=0.05,
         spread_call="SF -1.5", spread_edge=0.05):
    return dict(home="STL", away="SF", verdict=verdict, edge=edge, mkt_home=0.62, mkt_away=0.39,
                spread_call=spread_call, spread_edge=spread_edge, total_call=total_call,
                total_edge=total_edge)


def test_without_a_rule_every_market_is_pass(tmp_path, monkeypatch):
    _ledger(tmp_path, monkeypatch, _rows("TOTAL", 500, 0.5))
    assert not labels.has_tier_rule()
    assert labels.action("TOTAL") == "pass"
    assert labels.tier_for(_row()) == "pass"
    assert labels.label_for(_row()) == "PASS"
    assert labels.ranked([_row()]) == []
    assert labels.unit("bet") == ""


def test_flags_do_not_depend_on_the_rule():
    kinds = [f[0] for f in labels.market_flags(_row())]
    assert kinds == ["ML", "SPREAD", "TOTAL"]
    assert labels.market_flags(_row(total_call="no edge (best OVER 9.5)", spread_call="",
                                    verdict="NO VALUE")) == []


def test_installed_rule_sets_the_word_and_the_label():
    labels.set_tier_rule(StandIn({"TOTAL": "small"}))
    assert labels.has_tier_rule()
    assert labels.tier_for(_row()) == "small"
    assert labels.label_for(_row()) == "WORD-B · Over 9.5 runs"
    labels.set_tier_rule(None)
    assert labels.tier_for(_row()) == "pass"


def test_headline_prefers_the_higher_word_then_fixed_order():
    labels.set_tier_rule(StandIn({"TOTAL": "small"}))
    h = labels.headline(_row())
    assert h[0] == "TOTAL" and h[1] == "small"
    labels.set_tier_rule(StandIn({}))
    assert labels.headline(_row())[0] == "ML"


def test_late_season_over_is_capped_one_word_but_under_is_not():
    labels.set_tier_rule(StandIn({"TOTAL": "bet"}))
    over_late = _row(total_call="OVER 9.5")
    over_late["days_before_season_end"] = 5
    under_late = _row(total_call="UNDER 8.5")
    under_late["days_before_season_end"] = 5
    over_early = _row(total_call="OVER 9.5")
    over_early["days_before_season_end"] = 30
    assert labels.tier_for(over_late) == "small"
    assert labels.tier_for(under_late) == "bet"
    assert labels.tier_for(over_early) == "bet"
    assert "last 14 days" in labels.totals_why(over_late, "Over 9.5 runs")
    assert labels.totals_why(under_late, "Under 8.5 runs") == "stand-in reason for TOTAL"
    labels.set_tier_rule(StandIn({"TOTAL": "small"}))
    assert labels.tier_for(over_late) == "pass"


def test_ranked_orders_by_word_then_market_return_then_edge(tmp_path, monkeypatch):
    _ledger(tmp_path, monkeypatch, _rows("TOTAL", 30, 0.05) + _rows("SPREAD", 30, 0.2))
    labels.set_tier_rule(StandIn({"TOTAL": "bet", "SPREAD": "small"}))
    a = _row(total_edge=0.05, spread_edge=0.09)
    b = _row(total_edge=0.08, spread_edge=0.05)
    kinds = [(f[0], f[1], f[3]) for _, f in labels.ranked([a, b])]
    assert kinds[:2] == [("TOTAL", "bet", 0.08), ("TOTAL", "bet", 0.05)]
    assert kinds[2:] == [("SPREAD", "small", 0.09), ("SPREAD", "small", 0.05)]


def test_record_uses_the_shared_recent_half(tmp_path, monkeypatch):
    rows = _rows("TOTAL", 60, 0.5) + _rows("TOTAL", 40, -0.2, start="2026-10-01")
    _ledger(tmp_path, monkeypatch, rows)
    r = labels.market_record("TOTAL")
    assert r["n"] == 100 and r["roi"] > 0 and r["recent_roi"] < 0
