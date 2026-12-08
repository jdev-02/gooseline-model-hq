"""Game-window weather for NFL games, from Open-Meteo, for the weather layer (#26).

Training and serving read the same source, so the layer never learns from one
instrument and is then fed by another:

  archive   archive-api.open-meteo.com, models=era5. Reanalysis, 2010 on,
            about five days behind real time.
  forecast  api.open-meteo.com, models=ecmwf_ifs025. Same family and grid.

games.csv carries stadium-reported temp and wind, but whole stretches are
missing (2022 weeks 1-9, most of 2026) and it has no precipitation. It is kept
as a check on the coordinates and the kickoff-time code, not as the source.

The window: kickoff, floored to the hour H in UTC. Temperature and wind speed
are instants, averaged over H..H+3. Precipitation and gusts describe the hour
that ends at their timestamp, so H+1..H+3 is the game.

Only outdoor stadiums are fetched. Domes and retractable roofs are neutral in
the layer, because a retractable roof's status is not known until after the
game, and neutral-site games (London, Mexico City, ...) are skipped.

Weather data by Open-Meteo.com (CC BY 4.0).

  uv run python -m src.nfl.weather backfill     # resumable; appends new games
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
STADIUMS = ROOT / "data" / "nfl" / "stadiums.csv"
OUT = ROOT / "data" / "nfl" / "game_weather.csv"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_MODEL = "era5"
FORECAST_MODEL = "ecmwf_ifs025"
HOURLY = ("temperature_2m", "precipitation", "wind_speed_10m", "wind_gusts_10m")
ARCHIVE_LAG_DAYS = 6
COLUMNS = ["game_id", "source", "model", "kick_utc", "temp", "wind", "gust", "precip_mm"]


def load_stadiums(path=STADIUMS):
    return pd.read_csv(path).set_index("stadium_id")


def kickoff_utc(gameday, gametime):
    """Kickoff as a UTC instant. nflverse gametime is Eastern local time."""
    gt = gametime if isinstance(gametime, str) and gametime else "13:00"
    day = pd.Timestamp(gameday).strftime("%Y-%m-%d")
    return pd.Timestamp(f"{day} {gt}").tz_localize("America/New_York").tz_convert("UTC")


def outdoor_games(games, stadiums):
    """Rows played at a known outdoor home stadium. Neutral sites are dropped."""
    g = games
    if "location" in g.columns:
        g = g[g["location"].fillna("Home") != "Neutral"]
    return g[g["stadium_id"].map(stadiums["roof_type"]) == "outdoor"]


def game_window(hourly, kick):
    """Temp, wind, gust and precipitation over the game, or None if the source
    has nothing for these hours yet (archive lag, beyond the forecast range)."""
    h0 = pd.Timestamp(kick).tz_convert("UTC").tz_localize(None).floor("h")
    one = pd.Timedelta(hours=1)
    inst = hourly.loc[h0:h0 + 3 * one]
    acc = hourly.loc[h0 + one:h0 + 3 * one]
    if (len(inst) < 4 or len(acc) < 3 or inst["temperature_2m"].isna().any()
            or acc["precipitation"].isna().any()):
        return None
    return {"temp": round(float(inst["temperature_2m"].mean()), 1),
            "wind": round(float(inst["wind_speed_10m"].mean()), 1),
            "gust": round(float(acc["wind_gusts_10m"].max()), 1)
            if acc["wind_gusts_10m"].notna().any() else np.nan,
            "precip_mm": round(float(acc["precipitation"].sum()), 2)}


def _get(session, url, params, retries=4, timeout=60):
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * (10 if r.status_code == 429 else 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} after error: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"gave up on {url}")


def fetch_hourly(coords, start, end, kind, session=None):
    """One request for every (lat, lon) in `coords`; a frame per location, in
    order, indexed by naive-UTC hour."""
    url, model = ((ARCHIVE_URL, ARCHIVE_MODEL) if kind == "archive"
                  else (FORECAST_URL, FORECAST_MODEL))
    params = {
        "latitude": ",".join(f"{lat:.4f}" for lat, _ in coords),
        "longitude": ",".join(f"{lon:.4f}" for _, lon in coords),
        "hourly": ",".join(HOURLY), "models": model,
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "timezone": "GMT", "start_date": str(start), "end_date": str(end),
    }
    payload = _get(session or requests.Session(), url, params)
    if isinstance(payload, dict):
        payload = [payload]
    frames = []
    for block in payload:
        h = block.get("hourly") or {}
        idx = pd.to_datetime(h.get("time", []))
        frames.append(pd.DataFrame(
            {k: pd.Series(h.get(k) or [None] * len(idx), dtype=float).values for k in HOURLY},
            index=idx))
    return frames


def weather_for_games(games, kind, stadiums=None, session=None, pause=0.0):
    """One row per outdoor game in `games` that the source can cover.

    One request per gameday, across that day's stadiums. `kind` is "archive"
    or "forecast". Games with no data for their hours yet are left out, so the
    caller can tell "no reading" from "a calm, dry day".
    """
    stadiums = load_stadiums() if stadiums is None else stadiums
    g = outdoor_games(games, stadiums).copy()
    if g.empty:
        return pd.DataFrame(columns=COLUMNS)
    g["gameday"] = pd.to_datetime(g["gameday"])
    g["kick"] = [kickoff_utc(d, t) for d, t in zip(g["gameday"], g.get("gametime", [None] * len(g)))]
    model = ARCHIVE_MODEL if kind == "archive" else FORECAST_MODEL
    rows = []
    for _, grp in g.groupby(g["gameday"].dt.date, sort=True):
        sids = sorted(grp["stadium_id"].unique())
        start = grp["kick"].min().date()
        end = (grp["kick"].max() + pd.Timedelta(hours=4)).date()
        frames = fetch_hourly([(stadiums.at[s, "lat"], stadiums.at[s, "lon"]) for s in sids],
                              start, end, kind, session)
        by = dict(zip(sids, frames))
        for r in grp.itertuples(index=False):
            w = game_window(by[r.stadium_id], r.kick)
            if w is None:
                continue
            rows.append({"game_id": r.game_id, "source": kind, "model": model,
                         "kick_utc": r.kick.isoformat(), **w})
        if pause:
            time.sleep(pause)
    return pd.DataFrame(rows, columns=COLUMNS)


def backfill(games_path=ROOT / "data" / "nfl" / "games.csv", out=OUT, first_season=2010,
             lag_days=ARCHIVE_LAG_DAYS, session=None, chunk=25, pause=1.0):
    """Archive weather for every played regular-season outdoor game not yet in
    `out`. Writes every `chunk` gamedays, so an interrupted run resumes."""
    out = Path(out)
    games = pd.read_csv(games_path, low_memory=False)
    games = games[(games["season"] >= first_season) & (games["game_type"] == "REG")
                  & games["result"].notna()].copy()
    games["gameday"] = pd.to_datetime(games["gameday"])
    cutoff = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=lag_days)
    games = games[games["gameday"] <= cutoff]
    have = set(pd.read_csv(out)["game_id"]) if out.exists() else set()
    todo = outdoor_games(games[~games["game_id"].isin(have)], load_stadiums())
    days = sorted(todo["gameday"].dt.date.unique())
    print(f"weather backfill: {len(todo)} outdoor games over {len(days)} gamedays to fetch",
          file=sys.stderr)
    session = session or requests.Session()
    added = 0
    for i in range(0, len(days), chunk):
        part = todo[todo["gameday"].dt.date.isin(days[i:i + chunk])]
        rows = weather_for_games(part, "archive", session=session, pause=pause)
        if len(rows):
            prev = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
            both = pd.concat([prev, rows], ignore_index=True)
            both = both.drop_duplicates("game_id", keep="last").sort_values(["kick_utc", "game_id"])
            both.to_csv(out, index=False)
            added += len(rows)
        print(f"  {min(i + chunk, len(days))}/{len(days)} gamedays, {added} games written",
              file=sys.stderr)
    return added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--first-season", type=int, default=2010)
    b.add_argument("--latest-season", action="store_true",
                   help="only the newest season in games.csv (the daily job)")
    b.add_argument("--pause", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "backfill":
        first = a.first_season
        if a.latest_season:
            first = int(pd.read_csv(ROOT / "data" / "nfl" / "games.csv", usecols=["season"])["season"].max())
        backfill(first_season=first, pause=a.pause)
