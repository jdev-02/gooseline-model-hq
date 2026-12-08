"""The weather layer's inputs and arithmetic, on synthetic data (no network)."""
import numpy as np
import pandas as pd
import pytest

from src.nfl import prep_pbp


def test_style_rows_from_play_by_play(tmp_path):
    """Air yards average over attempts that have them; giveaways count
    fumbles and interceptions per play; the defence's row mirrors the offence."""
    plays = pd.DataFrame({
        "game_id": ["2024_01_A_B"] * 5,
        "season_type": ["REG"] * 5,
        "posteam": ["A", "A", "A", "A", "B"],
        "defteam": ["B", "B", "B", "B", "A"],
        "epa": [0.1, -0.2, 0.3, 0.0, 0.5],
        "pass": [1, 1, 1, 0, 1],
        "rush": [0, 0, 0, 1, 0],
        "pass_attempt": [1, 1, 1, 0, 1],
        "air_yards": [10.0, 20.0, np.nan, np.nan, 4.0],   # third pass: a sack, no air yards
        "pass_oe": [10.0, 20.0, 30.0, -40.0, 5.0],
        "fumble": [0, 1, 0, 0, 0],
        "interception": [0, 0, 1, 0, 0],
    })
    plays.to_parquet(tmp_path / "pbp_2024.parquet")
    st = prep_pbp.season_team_game_style(2024, pbp_dir=str(tmp_path)).set_index("team")
    assert st.at["A", "off_air_ypa"] == pytest.approx(15.0)
    assert st.at["A", "off_pass_oe"] == pytest.approx(5.0)
    assert st.at["A", "off_giveaway"] == pytest.approx(2 / 4)
    assert st.at["B", "def_takeaway"] == pytest.approx(2 / 4)     # B's defence took them
    assert st.at["B", "def_air_ypa"] == pytest.approx(15.0)       # and allowed A's air yards
    assert st.at["A", "def_air_ypa"] == pytest.approx(4.0)


# ---- the layer itself (src/nfl/weather_layer.py) ----
from src.nfl import weather_layer as wl  # noqa: E402


def style_rows(game_id, home, away, home_air=8.0, away_air=8.0):
    base = dict(def_air_ypa=8.0, off_pass_oe=0.0, off_giveaway=0.03, def_takeaway=0.03)
    return [dict(game_id=game_id, team=home, off_air_ypa=home_air, **base),
            dict(game_id=game_id, team=away, off_air_ypa=away_air, **base)]


def test_style_edges_read_state_before_the_game():
    frame = pd.DataFrame({"game_id": ["2012_01_A_B", "2012_02_A_B"], "season": [2012, 2012],
                          "home_team": ["A", "A"], "away_team": ["B", "B"], "result": [3.0, np.nan]})
    style = pd.DataFrame(style_rows("2012_01_A_B", "A", "B", home_air=20.0, away_air=8.0)
                         + style_rows("2012_02_A_B", "A", "B", home_air=99.0, away_air=8.0))
    e = wl.style_edges(frame, style)
    # Same starting value for every team, and game 1's own stats are not visible to game 1.
    assert e["air_edge"].iloc[0] == pytest.approx(0.0)
    # After game 1, A's offence has moved toward 20; game 2's 99 is never read.
    decay = 0.5 ** (1 / wl.STYLE_HALF_LIFE)
    init = style[style.game_id.str.startswith("2012_")]["off_air_ypa"].mean()
    a_off = decay * init + (1 - decay) * 20.0
    b_off = decay * init + (1 - decay) * 8.0
    assert e["air_edge"].iloc[1] == pytest.approx(a_off - b_off)


def stadiums():
    return pd.DataFrame({"stadium_id": ["OUT", "DOME", "RETR"], "lat": [40.0, 41.0, 42.0],
                         "lon": [-74.0, -75.0, -76.0],
                         "roof_type": ["outdoor", "dome", "retractable"]}).set_index("stadium_id")


def weather_frame():
    return pd.DataFrame({
        "game_id": ["played_out", "dome", "retr_next", "next_fc", "next_nofc", "london"],
        "gameday": pd.to_datetime(["2024-12-01"] * 2 + ["2024-12-15"] * 3 + ["2024-12-15"]),
        "result": [3.0, 7.0, np.nan, np.nan, np.nan, np.nan],
        "stadium_id": ["OUT", "DOME", "RETR", "OUT", "OUT", "OUT"],
        "location": ["Home"] * 5 + ["Neutral"],
        "roof": ["outdoors", "dome", np.nan, "outdoors", "outdoors", "outdoors"],
        "off_rush_diff": [0.1] * 6, "def_rush_diff": [-0.1] * 6,
    })


def test_game_weather_sources_and_neutral_roofs():
    f = weather_frame()
    arch = pd.DataFrame({"game_id": ["played_out"], "temp": [30.0], "wind": [15.0],
                         "gust": [25.0], "precip_mm": [4.0]})
    fc = pd.DataFrame({"game_id": ["next_fc", "retr_next"], "temp": [25.0, 10.0], "wind": [20.0, 30.0],
                       "gust": [35.0, 40.0], "precip_mm": [2.0, 9.0]})
    w = wl.game_weather(f, arch, fc, stadiums=stadiums()).set_index(f["game_id"])
    assert w.at["played_out", "wx_src"] == "archive" and w.at["played_out", "temp"] == 30.0
    assert w.at["next_fc", "wx_src"] == "forecast" and w.at["next_fc", "precip_mm"] == 2.0
    # A retractable roof is neutral even with a forecast for its city.
    for g in ("dome", "retr_next"):
        assert w.at[g, "wx_src"] == "indoor"
        assert (w.at[g, "temp"], w.at[g, "wind"], w.at[g, "precip_mm"]) == (70.0, 0.0, 0.0)
    assert w.at["london", "wx_src"] == "neutral_site" and w.at["london", "precip_mm"] == 0.0
    # No forecast: month-median temp/wind from archive readings, rain unknown.
    assert w.at["next_nofc", "wx_src"] == "climatology"
    assert w.at["next_nofc", "temp"] == 30.0 and pd.isna(w.at["next_nofc", "precip_mm"])


def test_terms_are_zero_under_a_roof_and_rain_unknown_is_zero():
    f = weather_frame()
    arch = pd.DataFrame({"game_id": ["played_out"], "temp": [30.0], "wind": [15.0],
                         "gust": [25.0], "precip_mm": [4.0]})
    w = wl.game_weather(f, arch, None, stadiums=stadiums())
    edges = pd.DataFrame({"air_edge": 2.0, "passoe_edge": 5.0, "giveaway_edge": 0.01}, index=f.index)
    X = wl.term_matrix(f, w, edges).set_index(f["game_id"])
    assert (X.loc[["dome", "retr_next", "london"]] == 0).all().all()
    assert X.at["next_nofc", "rain_x_run"] == 0 and X.at["next_nofc", "rain_x_ball"] == 0
    assert X.at["played_out", "rain_x_run"] == pytest.approx(np.log1p(4.0) * 0.2)
    assert X.at["played_out", "cold_x_pass"] == pytest.approx(4.0 * 5.0)


def test_fit_recovers_a_planted_effect_and_inactive_terms_are_exactly_zero():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 4)), columns=wl.TERMS)
    r = 1.5 * X["rain_x_run"] + rng.normal(scale=13, size=3000)
    c = wl.fit(X, r)
    assert c["rain_x_run"] == pytest.approx(1.5, abs=0.6)
    c2 = wl.fit(X, r, active=["rain_x_run"])
    assert c2["wind_x_air"] == 0.0 and c2["cold_x_pass"] == 0.0 and c2["rain_x_ball"] == 0.0


def test_fit_gamma_recovers_planted_variance_scaling():
    rng = np.random.default_rng(1)
    w = rng.uniform(0, 2, 20000)
    z = rng.normal(size=20000) * np.exp(0.3 * w)
    assert wl.fit_gamma(w, z) == pytest.approx(0.3, abs=0.03)
    assert wl.fit_gamma(w, rng.normal(size=20000)) == pytest.approx(0.0, abs=0.03)


def test_adjust_leaves_the_base_alone():
    mu, sigma = np.array([3.0, -2.0]), np.array([13.0, 13.5])
    mu0, s0 = mu.copy(), sigma.copy()
    X = pd.DataFrame([[1.0, 0, 0, 0], [0, 0, 0, 0]], columns=wl.TERMS)
    zero = wl.adjust(mu, sigma, X, dict.fromkeys(wl.TERMS, 0.0))
    assert np.array_equal(zero["p_adj"], zero["p_base"])
    res = wl.adjust(mu, sigma, X, {"rain_x_run": 2.0})
    assert np.array_equal(mu, mu0) and np.array_equal(sigma, s0)
    assert res["p_adj"][0] > res["p_base"][0] and res["c_rain_x_run"][0] > 0
    assert res["p_adj"][1] == res["p_base"][1]


def test_live_adjust_never_raises():
    assert wl.live_adjust(pd.DataFrame({"x": [1]}), [0], [1.0], [13.0]) is None


def test_describe_always_shows_the_base():
    rec = {"wx_src": "forecast", "wx_temp": 41.0, "wx_wind": 18.0, "wx_precip": 3.0,
           "p_home": 0.529, "p_home_wx": 0.541, "wx_c_rain_x_run": 1.2,
           "wx_c_wind_x_air": 0.0, "wx_c_cold_x_pass": -0.01, "wx_c_rain_x_ball": 0.0}
    s = wl.describe(rec, "Commanders", "Giants")
    assert "52.9%" in s and "54.1%" in s
    assert "rain and the run game: 1.2 percentage points toward the Commanders" in s
    assert "Open-Meteo" in s and "0.12 inches of rain" in s
    rec0 = dict(rec, p_home_wx=0.529, wx_c_rain_x_run=0.0)
    s0 = wl.describe(rec0, "Commanders", "Giants")
    assert "win chance for the Commanders stays at 52.9%" in s0
    clim = wl.describe(dict(rec0, wx_src="climatology", wx_precip=float("nan")), "Commanders", "Giants")
    assert clim.startswith("No forecast yet") and "rain" not in clim
    assert "roof" in wl.describe({"wx_src": "indoor"}, "Lions", "Packers")
