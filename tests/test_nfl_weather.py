"""NFL weather: the ported weather_columns() and the guarantee that the margin
model never sees it. Cases follow upstream's test_pace_weather.py."""
import numpy as np
import pandas as pd

from src.nfl.features import (NEUTRAL_TEMP, NEUTRAL_WIND, ROOF_MIN_GAMES,
                              build_features, indoor_flags, weather_columns)


def frame(n=4, roof="outdoors", temp=60.0, wind=8.0, month=9):
    return pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)],
        "roof": [roof] * n,
        "gameday": [pd.Timestamp(2024, month, 1 + 7 * i) for i in range(n)],
        "result": [3.0] * n,
        "temp": [temp] * n,
        "wind": [wind] * n,
    })


def test_dome_gets_neutral_weather():
    t, w = weather_columns(frame(roof="dome", temp=20.0, wind=30.0))
    assert (t == NEUTRAL_TEMP).all() and (w == NEUTRAL_WIND).all()


def test_closed_roof_is_neutral_but_open_is_outdoors():
    df = frame(temp=40.0, wind=15.0)
    df.loc[0, "roof"] = "closed"
    df.loc[1, "roof"] = "open"
    t, w = weather_columns(df)
    assert t[0] == NEUTRAL_TEMP and w[0] == NEUTRAL_WIND
    assert t[1] == 40.0 and w[1] == 15.0


def test_outdoor_reading_used_as_given():
    t, w = weather_columns(frame(temp=28.0, wind=19.0))
    assert (t == 28.0).all() and (w == 19.0).all()


def test_unknown_outdoor_falls_back_to_same_month_median():
    df = frame(temp=60.0, wind=8.0)
    df.loc[df.index[-1], ["temp", "wind", "result"]] = np.nan
    t, w = weather_columns(df)
    assert t[-1] == 60.0 and w[-1] == 8.0


def test_month_median_uses_played_games_only():
    """An unplayed game's own (forecast-like) reading never feeds the median."""
    df = frame(n=3, temp=60.0, wind=8.0)
    df.loc[2, ["result"]] = np.nan
    df.loc[2, ["temp", "wind"]] = [5.0, 40.0]      # unplayed, but has a value
    df.loc[3] = ["g3", "outdoors", pd.Timestamp(2024, 9, 29), np.nan, np.nan, np.nan]
    t, w = weather_columns(df)
    assert t[3] == 60.0 and w[3] == 8.0


def test_override_wins_and_touches_only_its_game():
    df = frame(temp=60.0, wind=8.0)
    t, w = weather_columns(df, override={"g3": {"temp": 12, "wind": 26}})
    assert t[3] == 12 and w[3] == 26
    assert t[0] == 60.0 and w[0] == 8.0


def test_frame_without_weather_columns_is_finite():
    bare = pd.DataFrame({"game_id": ["g"], "roof": ["outdoors"],
                         "gameday": [pd.Timestamp("2024-12-01")], "result": [3.0]})
    t, w = weather_columns(bare)
    assert np.isfinite(t).all() and np.isfinite(w).all()


def test_build_features_does_not_add_weather_to_the_margin_frame():
    """The margin model's inputs must not change: weather lives in the layer."""
    games = pd.DataFrame({
        "game_id": ["a", "b"], "season": [2024, 2024], "week": [1, 2],
        "gameday": pd.to_datetime(["2024-09-08", "2024-09-15"]),
        "home_team": ["KC", "BAL"], "away_team": ["BAL", "KC"],
        "result": [3.0, -7.0], "roof": ["outdoors", "dome"],
        "temp": [80.0, np.nan], "wind": [5.0, np.nan],
        "home_qb_id": ["q1", "q2"], "away_qb_id": ["q2", "q1"],
        "home_rest": [7, 7], "away_rest": [7, 7], "div_game": [0, 0],
    })
    out = build_features(games)
    assert not {"game_temp", "game_wind"} & set(out.columns)
    assert list(out["indoor"]) == [0, 1]



# ---- indoor flag for a blank (retractable, not yet played) roof ----

def roof_history(stadium, covered, n=ROOF_MIN_GAMES):
    """n completed games at one stadium, `covered` of them under a roof."""
    return pd.DataFrame({
        "stadium_id": [stadium] * n,
        "gameday": [pd.Timestamp("2024-09-01") + pd.Timedelta(days=7 * i) for i in range(n)],
        "roof": ["closed"] * covered + ["open"] * (n - covered),
        "result": [3.0] * n,
    })


def unplayed(stadium, day="2025-12-01"):
    return pd.DataFrame({"stadium_id": [stadium], "gameday": [pd.Timestamp(day)],
                         "roof": [np.nan], "result": [np.nan]})


def test_blank_roof_takes_the_stadiums_record():
    n = ROOF_MIN_GAMES
    df = pd.concat([roof_history("SHUT", n - 1), roof_history("OPEN", 1),
                    unplayed("SHUT"), unplayed("OPEN")], ignore_index=True)
    flags = indoor_flags(df)
    assert flags.iloc[-2] == 1 and flags.iloc[-1] == 0


def test_blank_roof_with_thin_history_stays_outdoors():
    df = pd.concat([roof_history("NEW", ROOF_MIN_GAMES - 1, n=ROOF_MIN_GAMES - 1),
                    unplayed("NEW")], ignore_index=True)
    assert indoor_flags(df).iloc[-1] == 0


def test_blank_roof_uses_only_earlier_games():
    # The history sits after the unplayed game, so none of it may count.
    df = pd.concat([unplayed("SHUT", day="2024-08-01"),
                    roof_history("SHUT", ROOF_MIN_GAMES)], ignore_index=True)
    assert indoor_flags(df).iloc[0] == 0


def test_known_roofs_are_untouched_by_the_inference():
    df = pd.concat([roof_history("SHUT", ROOF_MIN_GAMES), unplayed("SHUT")],
                   ignore_index=True)
    df.loc[0, "roof"] = "dome"
    df.loc[1, "roof"] = "outdoors"
    df.loc[2, "roof"] = "open"
    flags = indoor_flags(df)
    expected = df["roof"].isin(["dome", "closed"]).astype(int)
    assert (flags.iloc[:-1] == expected.iloc[:-1]).all()
    assert flags.iloc[-1] == 1


def test_frame_without_stadium_id_keeps_blank_roofs_outdoors():
    df = pd.DataFrame({"gameday": [pd.Timestamp("2025-01-01")], "roof": [np.nan],
                       "result": [np.nan]})
    assert indoor_flags(df).iloc[0] == 0

# ---- Open-Meteo game-window weather (src/nfl/weather.py); no network ----
import pytest  # noqa: E402

from src.nfl import weather as wx  # noqa: E402


def stadiums():
    return pd.DataFrame({"stadium_id": ["OUT1", "OUT2", "DOME", "RETR"],
                         "lat": [40.0, 41.0, 42.0, 43.0], "lon": [-74.0, -75.0, -76.0, -77.0],
                         "roof_type": ["outdoor", "outdoor", "dome", "retractable"]}
                        ).set_index("stadium_id")


def test_kickoff_is_eastern_converted_to_utc_across_dst():
    assert wx.kickoff_utc("2024-09-08", "13:00").isoformat() == "2024-09-08T17:00:00+00:00"
    assert wx.kickoff_utc("2024-12-08", "13:00").isoformat() == "2024-12-08T18:00:00+00:00"
    # A Sunday-night December game ends on Monday in UTC.
    assert wx.kickoff_utc("2024-12-08", "20:20").isoformat() == "2024-12-09T01:20:00+00:00"
    assert wx.kickoff_utc("2024-12-08", None).hour == 18     # missing time -> 13:00 ET


def hourly(start, n, temp=40.0, precip=0.0, wind=10.0, gust=20.0):
    idx = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame({"temperature_2m": temp, "precipitation": precip,
                         "wind_speed_10m": wind, "wind_gusts_10m": gust}, index=idx)


def test_game_window_instants_and_accumulations():
    h = hourly("2024-12-08 12:00", 12)
    h["temperature_2m"] = np.arange(12, dtype=float)           # 12:00 -> 0 ... 23:00 -> 11
    h["precipitation"] = np.arange(12, dtype=float) / 10
    h["wind_gusts_10m"] = np.arange(12, dtype=float)
    w = wx.game_window(h, pd.Timestamp("2024-12-08 18:20", tz="UTC"))
    assert w["temp"] == pytest.approx((6 + 7 + 8 + 9) / 4)     # instants H..H+3
    assert w["precip_mm"] == pytest.approx(0.7 + 0.8 + 0.9)    # hours ending H+1..H+3
    assert w["gust"] == 9.0


def test_game_window_none_when_source_has_no_data_yet():
    h = hourly("2024-12-08 12:00", 12)
    h.loc[h.index >= "2024-12-08 19:00", "precipitation"] = np.nan
    assert wx.game_window(h, pd.Timestamp("2024-12-08 18:00", tz="UTC")) is None
    assert wx.game_window(hourly("2024-12-08 00:00", 3), pd.Timestamp("2024-12-08 18:00", tz="UTC")) is None


class FakeSession:
    """Answers Open-Meteo-shaped JSON and records what was asked."""
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params)))
        lats = params["latitude"].split(",")
        idx = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
        blocks = []
        for k, _ in enumerate(lats):
            n = len(idx)
            blocks.append({"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx],
                                      "temperature_2m": [30.0 + k] * n, "precipitation": [0.5 * k] * n,
                                      "wind_speed_10m": [5.0] * n, "wind_gusts_10m": [9.0] * n}})

        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self_inner): return blocks if len(blocks) > 1 else blocks[0]
        return R()


def test_weather_for_games_batches_a_gameday_and_skips_covered_and_neutral():
    games = pd.DataFrame({
        "game_id": ["a", "b", "c", "d", "e"],
        "gameday": ["2024-12-08"] * 4 + ["2024-12-09"],
        "gametime": ["13:00", "20:20", "13:00", "13:00", "20:15"],
        "stadium_id": ["OUT1", "OUT2", "DOME", "RETR", "OUT1"],
        "location": ["Home", "Home", "Home", "Home", "Neutral"],
    })
    s = FakeSession()
    out = wx.weather_for_games(games, "archive", stadiums=stadiums(), session=s)
    assert list(out["game_id"]) == ["a", "b"]                    # dome, retractable, neutral skipped
    assert len(s.calls) == 1                                     # one request for the gameday
    url, p = s.calls[0]
    assert url == wx.ARCHIVE_URL and p["models"] == "era5"
    assert p["latitude"] == "40.0000,41.0000"
    assert p["end_date"] == "2024-12-09"                         # the night game runs past midnight UTC
    by = out.set_index("game_id")
    assert by.at["a", "temp"] == 30.0 and by.at["b", "temp"] == 31.0   # replies matched in order
    assert by.at["a", "precip_mm"] == 0.0 and by.at["b", "precip_mm"] == 1.5


def test_forecast_uses_the_ecmwf_model():
    games = pd.DataFrame({"game_id": ["a"], "gameday": ["2024-12-08"], "gametime": ["13:00"],
                          "stadium_id": ["OUT1"], "location": ["Home"]})
    s = FakeSession()
    wx.weather_for_games(games, "forecast", stadiums=stadiums(), session=s)
    assert s.calls[0][0] == wx.FORECAST_URL and s.calls[0][1]["models"] == "ecmwf_ifs025"


def test_every_home_stadium_2010_2026_has_coordinates_and_a_roof_type():
    # Capped at 2026 so a new stadium in a later nflverse refresh cannot fail the
    # daily run's test gate; an unknown stadium_id simply gets no weather.
    g = pd.read_csv("data/nfl/games.csv", low_memory=False)
    g = g[g["season"].between(2010, 2026) & (g["game_type"] == "REG") & (g["location"] != "Neutral")]
    st = wx.load_stadiums()
    missing = set(g["stadium_id"]) - set(st.index)
    assert not missing, f"stadiums.csv lacks {sorted(missing)}"
    assert st["roof_type"].isin(["outdoor", "dome", "retractable"]).all()
    assert st["lat"].between(24, 49).all() and st["lon"].between(-125, -66).all()
    # A stadium whose games.csv history is all dome/closed must not be called outdoor.
    covered = g.groupby("stadium_id")["roof"].agg(lambda r: r.isin(["dome", "closed"]).mean())
    assert not (st.loc[covered[covered > 0.9].index, "roof_type"] == "outdoor").any()
