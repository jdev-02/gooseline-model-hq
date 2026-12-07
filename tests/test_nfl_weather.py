"""NFL weather: the ported weather_columns() and the guarantee that the margin
model never sees it. Cases follow upstream's test_pace_weather.py."""
import numpy as np
import pandas as pd

from src.nfl.features import (NEUTRAL_TEMP, NEUTRAL_WIND, build_features,
                              weather_columns)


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
