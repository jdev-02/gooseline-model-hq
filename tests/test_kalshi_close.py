"""Closing quotes from Kalshi's 1-minute candles. Offline: the HTTP session
is a fake."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.core import kalshi

START = datetime(2026, 9, 20, 17, 0, tzinfo=timezone.utc)
T0 = int(START.timestamp())


def _live(end, bid, ask):
    return {"end_period_ts": end, "yes_bid": {"close_dollars": f"{bid:.4f}"},
            "yes_ask": {"close_dollars": f"{ask:.4f}"}}


def _hist(end, bid, ask):
    return {"end_period_ts": end, "yes_bid": {"close": f"{bid:.4f}"},
            "yes_ask": {"close": f"{ask:.4f}"}}


class _Resp:
    def __init__(self, status, payload=None):
        self.status_code, self._p = status, payload or {}

    def json(self):
        return self._p


class _Session:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        for frag, resp in self.routes.items():
            if frag in url:
                return resp
        return _Resp(404)


def test_parse_close_takes_last_candle_at_or_before_start():
    candles = [_live(T0 - 120, 0.40, 0.42), _live(T0 - 60, 0.41, 0.43),
               _live(T0, 0.44, 0.46), _live(T0 + 60, 0.90, 0.92)]
    q = kalshi.parse_close(candles, T0)
    assert (q["yes_bid"], q["yes_ask"], q["mins_before"]) == (0.44, 0.46, 0.0)


def test_parse_close_reads_historical_format_and_skips_one_sided():
    candles = [_hist(T0 - 300, 0.50, 0.52), {"end_period_ts": T0 - 60, "yes_bid": {},
                                            "yes_ask": {"close": "0.60"}}]
    q = kalshi.parse_close(candles, T0)
    assert (q["yes_bid"], q["yes_ask"], q["mins_before"]) == (0.50, 0.52, 5.0)
    assert kalshi.parse_close([], T0) is None


def test_falls_back_to_the_historical_endpoint(monkeypatch):
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    s = _Session({"/historical/markets/T1/candlesticks":
                  _Resp(200, {"candlesticks": [_hist(T0 - 60, 0.30, 0.33)]})})
    q = kalshi.closing_quote("KXMLBGAME", "T1", START, session=s)
    assert q["source"] == "historical" and q["yes_ask"] == 0.33
    assert "/series/KXMLBGAME/markets/T1/candlesticks" in s.calls[0]


def test_no_candles_anywhere_is_none(monkeypatch):
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    assert kalshi.closing_quote("KXMLBGAME", "T9", START, session=_Session({})) is None


def test_closing_quotes_caches_and_does_not_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    s = _Session({"/series/KXMLBGAME/markets/T1/candlesticks":
                  _Resp(200, {"candlesticks": [_live(T0 - 60, 0.30, 0.33)]})})
    cache = tmp_path / "close.csv"
    reqs = [("KXMLBGAME", "T1", START), ("KXMLBGAME", "T2", START)]
    out = kalshi.closing_quotes(reqs, cache, session=s, sleep=0)
    assert len(out) == 2 and cache.exists()
    got = out.set_index("ticker")
    assert got.loc["T1", "yes_ask"] == 0.33 and got.loc["T2", "source"] == "none"
    n_calls = len(s.calls)
    again = kalshi.closing_quotes(reqs, cache, session=s, sleep=0)
    assert len(s.calls) == n_calls and len(again) == 2
    # fetch=False never touches the network.
    kalshi.closing_quotes([("KXMLBGAME", "T3", START)], cache, fetch=False,
                          session=_Session({}))
    assert len(pd.read_csv(cache)) == 2
