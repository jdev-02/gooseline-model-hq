import argparse
import sqlite3
import time
import sys
from datetime import datetime, timezone

import requests

BASE = "https://external-api.kalshi.com/trade-api/v2"
# Every host that serves the same read-only trade API, tried in order. One
# host down should cost a retry, not the day's prices. KALSHI_FALLBACK_BASE
# lets a deployment add a proxy without a code change.
import os as _os
BASES = [b for b in (BASE, "https://api.elections.kalshi.com/trade-api/v2",
                     _os.environ.get("KALSHI_FALLBACK_BASE")) if b]
DEFAULT_SERIES = ["KXNFLGAME", "KXNFLSPREAD", "KXNFLTOTAL",
                  "KXMLBGAME", "KXMLBSPREAD", "KXMLBTOTAL"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    ts_utc TEXT NOT NULL,
    ticker TEXT NOT NULL,
    event_ticker TEXT,
    series_ticker TEXT,
    title TEXT,
    yes_bid REAL,
    yes_ask REAL,
    last_price REAL,
    volume REAL,
    open_interest REAL,
    status TEXT,
    yes_sub_title TEXT,
    floor_strike TEXT
);
CREATE INDEX IF NOT EXISTS idx_snap_ticker_ts ON snapshots (ticker, ts_utc);
"""


def get_json(session, path, params=None, retries=3):
    """Round-robin over BASES: each attempt uses the next host, so a dead
    primary is skipped on the second try rather than retried three times."""
    for attempt in range(retries * len(BASES)):
        base = BASES[attempt % len(BASES)]
        try:
            r = session.get(base + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == retries * len(BASES) - 1:
                raise
            print(f"  retry {attempt + 1} ({base}) after error: {e}", file=sys.stderr)
            time.sleep(min(2 ** (attempt // len(BASES)), 8))


def price(market, dollars_key, cents_key):
    v = market.get(dollars_key)
    if v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
    v = market.get(cents_key)
    return None if v is None else float(v) / 100.0


def fetch_series_markets(session, series_ticker, status="open"):
    markets, cursor = [], None
    while True:
        params = {"series_ticker": series_ticker, "limit": 200}
        if status:
            params["status"] = status
        if cursor:
            params["cursor"] = cursor
        data = get_json(session, "/markets", params)
        markets.extend(data.get("markets", []))
        cursor = data.get("cursor")
        if not cursor:
            return markets


def _open_snapshots(db_path):
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    for col in ("yes_sub_title TEXT", "floor_strike TEXT"):
        try:
            con.execute(f"ALTER TABLE snapshots ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass
    return con


def append_snapshots(src, dst):
    """Add every row of src's snapshots table to dst's."""
    s = sqlite3.connect(src)
    cur = s.execute("SELECT * FROM snapshots")
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    s.close()
    con = _open_snapshots(dst)
    try:
        con.executemany(f"INSERT INTO snapshots ({', '.join(cols)}) "
                        f"VALUES ({', '.join('?' * len(cols))})", rows)
        con.commit()
    finally:
        con.close()


def snapshot(db_path, series_list):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session = requests.Session()
    con = _open_snapshots(db_path)
    total = 0
    for series in series_list:
        try:
            markets = fetch_series_markets(session, series)
        except Exception as e:
            print(f"[{ts}] {series}: FAILED ({e})", file=sys.stderr)
            continue
        rows = [(
            ts,
            m.get("ticker"),
            m.get("event_ticker"),
            series,
            m.get("title"),
            price(m, "yes_bid_dollars", "yes_bid"),
            price(m, "yes_ask_dollars", "yes_ask"),
            price(m, "last_price_dollars", "last_price"),
            float(m["volume_fp"]) if m.get("volume_fp") is not None
            else m.get("volume"),
            float(m["open_interest_fp"]) if m.get("open_interest_fp") is not None
            else m.get("open_interest"),
            m.get("status"),
            m.get("yes_sub_title") or m.get("subtitle"),
            None if m.get("floor_strike") is None else str(m.get("floor_strike")),
        ) for m in markets]
        con.executemany(
            "INSERT INTO snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        total += len(rows)
        print(f"[{ts}] {series}: {len(rows)} markets logged")
    con.commit()
    con.close()
    return total


CANDIDATE_SERIES = ["KXNFLGAME", "KXNFLSPREAD", "KXNFLTOTAL", "KXNFLPOINTS",
                    "KXMLBGAME", "KXMLBSPREAD", "KXMLBTOTAL", "KXMLBRUNLINE",
                    "KXNFLTOTALPOINTS", "KXNFLMARGIN", "KXNFLPROP"]


def discover(candidates=None):
    session = requests.Session()
    candidates = candidates or CANDIDATE_SERIES
    found = []
    for series in candidates:
        counts = {}
        cursor = None
        try:
            while True:
                params = {"series_ticker": series, "limit": 200}
                if cursor:
                    params["cursor"] = cursor
                data = get_json(session, "/markets", params)
                for m in data.get("markets", []):
                    counts[m.get("status", "?")] = counts.get(m.get("status", "?"), 0) + 1
                cursor = data.get("cursor")
                if not cursor:
                    break
        except Exception as e:
            print(f"  {series}: error ({e})")
            continue
        if counts:
            found.append(series)
            print(f"  {series}: {counts}")
        else:
            print(f"  {series}: no markets (series likely does not exist)")
    print("\nSeries with any markets:", found or "none")
    print("If open counts are zero everywhere, markets simply have not opened "
          "yet; keep the scheduled logger running and it will catch them.")
    return found


# ---------------------------------------------------------------------------
# Shared price + ticker helpers (used by the NFL and MLB rundowns)
# ---------------------------------------------------------------------------
import os
import re


def kalshi_fee(p):
    return 0.07 * p * (1 - p)


def latest_prices(db_path, series_ticker, parse_event):
    """Latest snapshot per market for one series, grouped by parsed event.

    parse_event(event_ticker, market_ticker) -> (event_key, team) or None.
    Returns {event_key: {team: {"bid","ask","last"}}}.
    """
    if not db_path or not os.path.exists(db_path):
        return {}
    con = sqlite3.connect(db_path)
    rows = con.execute("""
        SELECT ticker, event_ticker, yes_bid, yes_ask, last_price
        FROM snapshots WHERE series_ticker=?
        AND ts_utc = (SELECT MAX(ts_utc) FROM snapshots s2
                      WHERE s2.ticker = snapshots.ticker)""",
                       (series_ticker,)).fetchall()
    con.close()
    prices = {}
    for ticker, event, bid, ask, last in rows:
        parsed = parse_event(event or "", ticker)
        if not parsed:
            continue
        key, team = parsed
        prices.setdefault(key, {})[team] = {"bid": bid, "ask": ask, "last": last}
    return prices


def live_prices(series_ticker, parse_event, status="open"):
    """Fetch prices straight from Kalshi right now, bypassing the snapshot log.

    A logged price goes stale fast: MLB moneylines move hardest in the hour
    before first pitch, which is exactly when a rundown is read. Same return
    shape as latest_prices(), plus an 'asof' UTC timestamp on every quote.
    """
    from datetime import datetime, timezone
    session = requests.Session()
    ts = datetime.now(timezone.utc)
    try:
        markets = fetch_series_markets(session, series_ticker, status=status)
    except Exception as e:
        print(f"live price fetch failed ({e}); falling back to the snapshot log",
              file=sys.stderr)
        return {}
    prices = {}
    for m in markets:
        parsed = parse_event(m.get("event_ticker") or "", m.get("ticker") or "")
        if not parsed:
            continue
        key, team = parsed
        prices.setdefault(key, {})[team] = {
            "bid": price(m, "yes_bid_dollars", "yes_bid"),
            "ask": price(m, "yes_ask_dollars", "yes_ask"),
            "last": price(m, "last_price_dollars", "last_price"),
            "asof": ts,
        }
    return prices


def latest_snapshot_ts(db_path):
    if not db_path or not os.path.exists(db_path):
        return None
    con = sqlite3.connect(db_path)
    ts = con.execute("SELECT MAX(ts_utc) FROM snapshots").fetchone()[0]
    con.close()
    return ts


MLB_TEAMS = frozenset([
    "ATH", "AZ", "ATL", "BAL", "BOS", "CHC", "CWS", "CIN", "CLE", "COL", "DET",
    "HOU", "KC", "LAA", "LAD", "MIA", "MIL", "MIN", "NYM", "NYY", "PHI", "PIT",
    "SD", "SF", "SEA", "STL", "TB", "TEX", "TOR", "WSH", "OAK"])
# StatsAPI and Kalshi agree on abbreviations today; these aliases exist for
# Retrosheet / Baseball-Reference style codes if that source is ever added.
MLB_ALIASES = {"AZ": ["AZ", "ARI"], "CWS": ["CWS", "CHW"], "WSH": ["WSH", "WAS"],
               "KC": ["KC", "KCR"], "SD": ["SD", "SDP"], "SF": ["SF", "SFG"],
               "TB": ["TB", "TBR"], "ATH": ["ATH", "OAK"], "LAD": ["LAD", "LA"]}
MLB_EVENT_RE = re.compile(
    r"^KXMLBGAME-(\d{2}[A-Z]{3}\d{2})(\d{4})([A-Z]+?)(?:G(\d))?$")
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def split_mlb_pair(pair, market_suffix=None):
    """Split 'HOUNYY' -> ('HOU', 'NYY'). Team codes are 2-3 chars, so
    'AZSF', 'CWSMIN', 'KCTOR', 'SDTB' are ambiguous for a naive split; the
    market ticker's trailing team ('...-NYY') disambiguates when given."""
    if market_suffix:
        s = market_suffix
        if pair.endswith(s) and pair[:-len(s)] in MLB_TEAMS:
            return pair[:-len(s)], s
        if pair.startswith(s) and pair[len(s):] in MLB_TEAMS:
            return s, pair[len(s):]
    cands = [(pair[:k], pair[k:]) for k in (2, 3)
             if pair[:k] in MLB_TEAMS and pair[k:] in MLB_TEAMS]
    return cands[0] if len(cands) == 1 else None


def parse_mlb_event(event_ticker, market_ticker=None):
    """-> {"date": "YYYY-MM-DD", "time_et": "1905", "away", "home",
            "game_number"} or None."""
    m = MLB_EVENT_RE.match(event_ticker or "")
    if not m:
        return None
    d, hhmm, pair, gnum = m.groups()
    suffix = market_ticker.rsplit("-", 1)[-1] if market_ticker else None
    teams = split_mlb_pair(pair, suffix)
    if not teams:
        return None
    date = f"20{d[:2]}-{_MONTHS[d[2:5]]:02d}-{d[5:]}"
    return {"date": date, "time_et": hhmm, "away": teams[0], "home": teams[1],
            "game_number": int(gnum) if gnum else 1}


def mlb_event_key(event_ticker, market_ticker):
    """parse_event callback for latest_prices()."""
    ev = parse_mlb_event(event_ticker, market_ticker)
    if not ev:
        return None
    team = market_ticker.rsplit("-", 1)[-1]
    return (ev["date"], ev["away"], ev["home"], ev["game_number"]), team


MLB_SPREAD_RE = re.compile(
    r"^KXMLBSPREAD-(\d{2}[A-Z]{3}\d{2})(\d{4})([A-Z]+?)(?:G(\d))?$")
NFL_SPREAD_RE = re.compile(r"^KXNFLSPREAD-(\d{2}[A-Z]{3}\d{2})([A-Z]+)$")
_SPREAD_SUFFIX = re.compile(r"^([A-Z]+?)(\d+)$")


def _spread_sub(market_ticker):
    """'...-TEX2' -> ('TEX', '1.5'): the team and the 'wins by over' line."""
    m = _SPREAD_SUFFIX.match((market_ticker or "").rsplit("-", 1)[-1])
    if not m:
        return None
    return m.group(1), f"{int(m.group(2)) - 0.5:g}"


def mlb_spread_key(event_ticker, market_ticker):
    """parse_event callback for KXMLBSPREAD ("Texas wins by over 1.5 runs").

    {(date, away, home, game_no): {"TEX:1.5": {bid, ask}, "BOS:1.5": ...}}.
    Betting a side at +1.5 is the NO of the other team's -1.5 contract, so
    its cost is 1 minus that contract's YES bid; both quotes are kept."""
    m = MLB_SPREAD_RE.match(event_ticker or "")
    if not m:
        return None
    d, hhmm, pair, gnum = m.groups()
    sub = _spread_sub(market_ticker)
    if not sub:
        return None
    teams = split_mlb_pair(pair, sub[0])
    if not teams:
        return None
    date = f"20{d[:2]}-{_MONTHS[d[2:5]]:02d}-{d[5:]}"
    return (date, teams[0], teams[1], int(gnum) if gnum else 1), f"{sub[0]}:{sub[1]}"


def nfl_spread_key(event_ticker, market_ticker):
    """parse_event callback for KXNFLSPREAD; keyed by the raw pair string the
    NFL rundown already uses for moneylines ('NYGLAR')."""
    m = NFL_SPREAD_RE.match(event_ticker or "")
    if not m:
        return None
    sub = _spread_sub(market_ticker)
    if not sub:
        return None
    return m.group(2), f"{sub[0]}:{sub[1]}"


def spread_sides(quotes, home, away, line, p_home_cover, p_away_cover):
    """Price the four ways to bet one spread line, given the two 'wins by
    over' quotes and the model's two cover probabilities.

    Returns [(call, p_model, cost), ...]. A -line side costs its own YES ask;
    a +line side is the NO of the opponent's -line contract and costs 1
    minus that contract's YES bid."""
    qh = (quotes or {}).get(f"{home}:{line:g}") or {}
    qa = (quotes or {}).get(f"{away}:{line:g}") or {}
    out = []
    if qh.get("ask") is not None:
        out.append((f"{home} -{line:g}", p_home_cover, float(qh["ask"])))
    if qa.get("ask") is not None:
        out.append((f"{away} -{line:g}", p_away_cover, float(qa["ask"])))
    if qa.get("bid") is not None:
        out.append((f"{home} +{line:g}", 1 - p_away_cover, 1 - float(qa["bid"])))
    if qh.get("bid") is not None:
        out.append((f"{away} +{line:g}", 1 - p_home_cover, 1 - float(qh["bid"])))
    return out


MLB_TOTAL_RE = re.compile(
    r"^KXMLBTOTAL-(\d{2}[A-Z]{3}\d{2})(\d{4})([A-Z]+?)(?:G(\d))?$")


def mlb_total_key(event_ticker, market_ticker):
    """parse_event callback for the KXMLBTOTAL ladder.

    Groups by game and keys each rung by its floor strike, so the caller sees
    {(date, away, home, game_no): {"8.5": {...}, "7.5": {...}}}. The rung is
    the trailing integer of the market ticker: '...-9' is the 8.5 line, i.e.
    nine runs or more.
    """
    m = MLB_TOTAL_RE.match(event_ticker or "")
    if not m:
        return None
    d, hhmm, pair, gnum = m.groups()
    rung = (market_ticker or "").rsplit("-", 1)[-1]
    try:
        strike = float(int(rung)) - 0.5
    except (TypeError, ValueError):
        return None
    teams = split_mlb_pair(pair)
    if not teams:
        return None
    date = f"20{d[:2]}-{_MONTHS[d[2:5]]:02d}-{d[5:]}"
    key = (date, teams[0], teams[1], int(gnum) if gnum else 1)
    return key, f"{strike:g}"


def match_mlb_event(prices, date, away, home, game_number=1):
    for a in MLB_ALIASES.get(away, [away]):
        for h in MLB_ALIASES.get(home, [home]):
            ev = prices.get((str(date), a, h, game_number))
            if ev:
                return {(away if k == a else home if k == h else k): v
                        for k, v in ev.items()}
    return None


# ---------------------------------------------------------------------------
# Closing quotes (the forward record's closing-line value)
# ---------------------------------------------------------------------------
# Snapshots land about every two hours, too coarse for a closing price. Kalshi
# serves 1-minute candles for any market after the fact: recent markets under
# /series/{s}/markets/{t}/candlesticks, and markets settled before Kalshi's
# historical cutoff under /historical/markets/{t}/candlesticks. Public, no
# credentials. Both checked 2026-12-13 on a 2026 MLB and a 2026 NFL market.
from pathlib import Path as _Path

CLOSE_CACHE = _Path(__file__).resolve().parents[2] / "data" / "kalshi_close_cache.csv"
CLOSE_COLS = ["ticker", "start_utc", "yes_bid", "yes_ask", "candle_utc",
              "mins_before", "source", "fetched_utc"]


def _candle_field(candle, side):
    """yes_bid / yes_ask close from either candle format: the live endpoint
    uses 'close_dollars', the historical one 'close'. None if absent."""
    q = candle.get(side) or {}
    for k in ("close_dollars", "close"):
        v = q.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def parse_close(candles, start_ts):
    """Last 1-minute candle ending at or before start_ts that carries a
    two-sided quote. -> dict(yes_bid, yes_ask, candle_ts, mins_before) or None."""
    best = None
    for c in candles or []:
        end = c.get("end_period_ts")
        if end is None or int(end) > int(start_ts):
            continue
        bid, ask = _candle_field(c, "yes_bid"), _candle_field(c, "yes_ask")
        if bid is None or ask is None:
            continue
        if best is None or int(end) > best["candle_ts"]:
            best = {"yes_bid": bid, "yes_ask": ask, "candle_ts": int(end),
                    "mins_before": (int(start_ts) - int(end)) / 60.0}
    return best


def closing_quote(series, ticker, start_utc, session=None, window_min=60, retries=3):
    """The market's last two-sided quote at or before start_utc (a tz-aware
    datetime). -> dict(yes_bid, yes_ask, candle_utc, mins_before, source) or
    None when Kalshi has no candles for it."""
    session = session or requests.Session()
    end_ts = int(start_utc.timestamp())
    params = {"start_ts": end_ts - window_min * 60, "end_ts": end_ts, "period_interval": 1}
    paths = [("live", f"/series/{series}/markets/{ticker}/candlesticks"),
             ("historical", f"/historical/markets/{ticker}/candlesticks")]
    for source, path in paths:
        for attempt in range(retries):
            try:
                r = session.get(BASE + path, params=params, timeout=30)
            except requests.RequestException:
                time.sleep(1 + attempt)
                continue
            if r.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code == 404:
                break
            if r.status_code != 200:
                time.sleep(1 + attempt)
                continue
            q = parse_close(r.json().get("candlesticks", []), end_ts)
            if q is None:
                break
            return {"yes_bid": q["yes_bid"], "yes_ask": q["yes_ask"],
                    "candle_utc": datetime.fromtimestamp(q["candle_ts"], timezone.utc)
                    .isoformat(timespec="seconds"),
                    "mins_before": q["mins_before"], "source": source}
    return None


def closing_quotes(requests_, cache_path=CLOSE_CACHE, fetch=True, sleep=0.25, session=None):
    """requests_: iterable of (series, ticker, start_utc). Returns a DataFrame
    with CLOSE_COLS for every request that has a quote, reading the cache
    first and appending new fetches to it. A ticker Kalshi has no candles
    for is cached with blank quotes so it is not fetched again."""
    import pandas as pd
    cache_path = _Path(cache_path)
    cache = (pd.read_csv(cache_path, dtype={"ticker": str, "start_utc": str})
             if cache_path.exists() else pd.DataFrame(columns=CLOSE_COLS))
    have = set(zip(cache["ticker"], cache["start_utc"]))
    new = []
    if fetch:
        session = session or requests.Session()
        for series, ticker, start in requests_:
            key = (ticker, start.isoformat(timespec="seconds"))
            if key in have:
                continue
            have.add(key)
            q = closing_quote(series, ticker, start, session=session)
            new.append({"ticker": ticker, "start_utc": key[1],
                        **(q or {"yes_bid": None, "yes_ask": None, "candle_utc": None,
                                 "mins_before": None, "source": "none"}),
                        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            time.sleep(sleep)
    if new:
        cache = pd.concat([cache, pd.DataFrame(new, columns=CLOSE_COLS)], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(cache_path, index=False)
    return cache


def main():
    ap = argparse.ArgumentParser(description="Kalshi NFL/MLB market price logger")
    ap.add_argument("--db", default="kalshi_prices.db")
    ap.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
    ap.add_argument("--interval-min", type=float, default=10.0)
    ap.add_argument("--once", action="store_true",
                    help="take one snapshot and exit (use with Task Scheduler)")
    ap.add_argument("--discover", nargs="*", default=None, metavar="SERIES",
                    help="probe candidate series tickers (default list if none "
                         "given), report market counts by status, then exit")
    args = ap.parse_args()

    if args.discover is not None:
        discover(args.discover or None)
        return

    if args.once:
        n = snapshot(args.db, args.series)
        sys.exit(0 if n > 0 else 1)

    print(f"Logging {args.series} to {args.db} every {args.interval_min} min. "
          "Ctrl+C to stop.")
    while True:
        try:
            snapshot(args.db, args.series)
        except Exception as e:
            print(f"snapshot failed: {e}", file=sys.stderr)
        time.sleep(args.interval_min * 60)


if __name__ == "__main__":
    main()
