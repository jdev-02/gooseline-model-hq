"""Forward-bet selection for the qualifying bar: only a run logged before
first pitch counts, doubleheaders stay separate, the 4% bar is strict, and the
contract and closing-price side match what was bought. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from src.mlb import forward


def _games():
    # A doubleheader: same teams, same day, games 1 and 2.
    return pd.DataFrame([
        dict(game_pk=1, gameday="2026-09-20", game_datetime_utc="2026-09-20T17:00:00Z",
             game_number=1, played=True, result=3.0, home_score=5, away_score=2),
        dict(game_pk=2, gameday="2026-09-20", game_datetime_utc="2026-09-20T21:00:00Z",
             game_number=2, played=True, result=-1.0, home_score=3, away_score=4),
        dict(game_pk=3, gameday="2026-09-21", game_datetime_utc="2026-09-21T17:00:00Z",
             game_number=1, played=True, result=2.0, home_score=6, away_score=4),
    ])


def _row(pk, run_ts, edge=0.05, mkt_home=0.50, **kw):
    base = {"date": "2026-09-20", "game_pk": pk, "away": "BOS", "home": "NYY",
            "p_home": 0.60, "mkt_home": mkt_home, "mkt_away": 0.52, "edge": edge,
            "verdict": "HIGH VALUE &mdash; NYY", "price_age_min": 0.0, "run_ts": run_ts,
            "spread_edge": np.nan, "spread_call": "", "spread_price": np.nan, "spread_p": np.nan,
            "favno_edge": np.nan, "favno_call": "", "favno_price": np.nan, "favno_p": np.nan,
            "total_edge": np.nan, "total_call": "", "p_over_8.5": np.nan,
            "mkt_over_8.5": np.nan, "mkt_under_8.5": np.nan, "config_hash": "abc"}
    base.update(kw)
    return base


def test_run_after_first_pitch_never_counts_and_latest_pregame_run_wins():
    log = pd.DataFrame([
        _row(1, "2026-09-20T14:00:00+00:00", mkt_home=0.48),
        _row(1, "2026-09-20T16:59:00+00:00", mkt_home=0.50),   # last one before 17:00
        _row(1, "2026-09-20T17:01:00+00:00", mkt_home=0.30),   # one minute after first pitch
    ])
    bets, stats = forward.build_bets(log, _games())
    assert len(bets) == 1
    assert bets.iloc[0]["ask"] == 0.50
    assert stats["post_start_rows"] == 1
    assert bets.iloc[0]["mins_before_start"] == pytest.approx(1.0)


def test_game_with_only_post_start_runs_contributes_nothing():
    log = pd.DataFrame([_row(1, "2026-09-20T18:00:00+00:00")])
    bets, stats = forward.build_bets(log, _games())
    assert bets.empty
    assert stats["games_no_pregame_run"] == 1


def test_doubleheader_games_are_kept_separate():
    log = pd.DataFrame([
        _row(1, "2026-09-20T15:00:00+00:00"),
        _row(2, "2026-09-20T15:00:00+00:00", mkt_home=0.45),
        _row(2, "2026-09-20T20:00:00+00:00", mkt_home=0.47),   # after game 1 started, before game 2
    ])
    bets, _ = forward.build_bets(log, _games())
    assert sorted(bets["game_pk"]) == [1, 2]
    g2 = bets[bets["game_pk"] == 2].iloc[0]
    assert g2["ask"] == 0.47 and g2["game_number"] == 2
    # NYY lost game 2 (result -1), won game 1.
    assert bets.set_index("game_pk").loc[1, "won"] and not g2["won"]


def test_moneyline_follows_the_site_verdict_not_the_rounded_edge():
    # A logged 0.040 with HIGH VALUE was > 0.04 before rounding: a site flag.
    # The same 0.040 with CAUTIOUS was not.
    log = pd.DataFrame([_row(1, "2026-09-20T15:00:00+00:00", edge=0.04),
                        _row(3, "2026-09-21T15:00:00+00:00", edge=0.04, date="2026-09-21",
                             verdict="CAUTIOUS &mdash; NYY")])
    bets, stats = forward.build_bets(log, _games())
    assert list(bets["game_pk"]) == [1]
    assert stats["flags_dropped_strict_bar"] == 1


def test_contract_and_side_for_each_kind():
    c = forward._contract
    assert c("ML", "NYY", "NYY", "BOS") == ("ML", "KXMLBGAME", "NYY", "YES")
    assert c("SPREAD", "NYY -1.5", "NYY", "BOS") == ("SPREAD", "KXMLBSPREAD", "NYY:1.5", "YES")
    # +1.5 is the NO of the opponent's "wins by over 1.5".
    assert c("SPREAD", "NYY +1.5", "NYY", "BOS") == ("SPREAD", "KXMLBSPREAD", "BOS:1.5", "NO")
    assert c("FAVNO", "NYY NO -1.5", "NYY", "BOS") == ("FAVNO", "KXMLBSPREAD", "NYY:1.5", "NO")
    assert c("OVER 8.5", "OVER 8.5", "NYY", "BOS") == ("TOTAL", "KXMLBTOTAL", "8.5", "YES")
    assert c("UNDER 8.5", "UNDER 8.5", "NYY", "BOS") == ("TOTAL", "KXMLBTOTAL", "8.5", "NO")


def test_counts_needs_frozen_hash_and_open_window():
    log = pd.DataFrame([_row(1, "2026-09-20T15:00:00+00:00"),
                        _row(3, "2026-09-21T15:00:00+00:00", date="2026-09-21",
                             config_hash="other")])
    games = _games()
    open_ = {"config_hash": "abc", "window_start": "2026-09-01"}
    bets, _ = forward.build_bets(log, games, open_)
    assert bets.set_index("game_pk")["counts"].to_dict() == {1: True, 3: False}
    closed = {"config_hash": "abc", "window_start": None}
    assert not forward.build_bets(log, games, closed)[0]["counts"].any()
    later = {"config_hash": "abc", "window_start": "2026-09-21"}
    assert not forward.build_bets(log, games, later)[0]["counts"].any()


def test_tickers_and_closing_cost_use_the_side_bought():
    log = pd.DataFrame([_row(1, "2026-09-20T15:00:00+00:00",
                             total_edge=0.08, total_call="UNDER 8.5", **{
                                 "p_over_8.5": 0.40, "mkt_under_8.5": 0.52})])
    bets, _ = forward.build_bets(log, _games())
    hist = {
        "KXMLBGAME": pd.DataFrame({"event_ticker": ["KXMLBGAME-26SEP201300BOSNYYG1"] * 2,
                                   "ticker": ["KXMLBGAME-26SEP201300BOSNYYG1-NYY",
                                              "KXMLBGAME-26SEP201300BOSNYYG1-BOS"]}),
        "KXMLBSPREAD": pd.DataFrame(columns=["event_ticker", "ticker"]),
        "KXMLBTOTAL": pd.DataFrame({"event_ticker": ["KXMLBTOTAL-26SEP201300BOSNYYG1"],
                                    "ticker": ["KXMLBTOTAL-26SEP201300BOSNYYG1-9"]}),
    }
    bets = forward.attach_tickers(bets, forward.ticker_index(hist))
    t = bets.set_index("kind")["ticker"].to_dict()
    assert t == {"ML": "KXMLBGAME-26SEP201300BOSNYYG1-NYY",
                 "TOTAL": "KXMLBTOTAL-26SEP201300BOSNYYG1-9"}
    quotes = pd.DataFrame({"ticker": list(t.values()),
                           "start_utc": ["2026-09-20T17:00:00+00:00"] * 2,
                           "yes_bid": [0.53, 0.44], "yes_ask": [0.55, 0.46],
                           "mins_before": [0.0, 1.0]})
    out = forward.add_clv(bets, quotes).set_index("kind")
    # ML: bought YES at 0.50, closed asking 0.55 -> +5c.
    assert out.loc["ML", "clv"] == pytest.approx(5.0)
    # UNDER: bought NO at 0.52; close NO cost is 1 - 0.44 = 0.56 -> +4c.
    assert out.loc["TOTAL", "close_cost"] == pytest.approx(0.56)
    assert out.loc["TOTAL", "clv"] == pytest.approx(4.0)
