"""The game card's weather line, rendered the way the site really builds it:
rundown records go through a DataFrame and back out with to_dict("records"),
so a missing reading arrives as NaN, and a rundown without the layer has no
wx_* columns at all. None of this may break the card or print "nan"."""
import numpy as np
import pandas as pd

from src.site.nfl_site import game_card

BASE = {"date": "2026-12-07", "home": "SEA", "away": "DAL", "mu": 1.2, "sigma": 13.7,
        "p_home": 0.535, "verdict": "NO VALUE at current price", "mkt_home": 0.72,
        "mkt_away": 0.29, "edge": 0.0, "spread_line": 6.5, "spread_rung": 6.5,
        "spread_call": "no edge", "spread_edge": None, "kick_iso": "2026-12-08T01:15:00+00:00"}
ZERO = {"wx_c_rain_x_run": 0.0, "wx_c_wind_x_air": 0.0, "wx_c_cold_x_pass": 0.0,
        "wx_c_rain_x_ball": 0.0, "p_home_wx": 0.535, "mu_wx_delta": 0.0, "sigma_wx_mult": 1.0}


def cards(recs):
    """Same round trip as build_site: records -> DataFrame -> records."""
    return [game_card(r) for r in pd.DataFrame(recs).to_dict("records")]


def test_weather_line_on_card_each_source():
    recs = [
        dict(BASE, **ZERO, wx_src="forecast", wx_temp=50.0, wx_wind=12.0, wx_gust=26.0, wx_precip=0.43),
        dict(BASE, **ZERO, wx_src="indoor", wx_temp=70.0, wx_wind=0.0, wx_gust=None, wx_precip=None),
        dict(BASE, **ZERO, wx_src="neutral_site", wx_temp=np.nan, wx_wind=np.nan, wx_gust=None, wx_precip=None),
        dict(BASE, **ZERO, wx_src="climatology", wx_temp=38.0, wx_wind=9.0, wx_gust=None, wx_precip=None),
        dict(BASE, **ZERO, wx_src="forecast", wx_temp=np.nan, wx_wind=np.nan, wx_gust=None, wx_precip=None),
    ]
    out = cards(recs)
    assert 'class="gap wx"' in out[0] and "50°F" in out[0] and "stays at 53.5%" in out[0]
    assert "has a roof" in out[1]
    assert "neutral-site" in out[2]
    assert "No forecast yet" in out[3] and "rain" not in out[3].split('class="gap wx"')[1].split("</div>")[0]
    assert "Game-time forecast (Open-Meteo)." in out[4]
    for html in out:
        assert "nan" not in html.lower()


def test_card_without_weather_layer():
    """If the layer failed (live_adjust returned None) the rundown has no wx_*
    columns; the card must render exactly as before, with no weather line."""
    html = cards([dict(BASE)])[0]
    assert "Model line" in html and 'class="gap wx"' not in html


def test_weather_text_is_escaped():
    html = cards([dict(BASE, **ZERO, wx_src="forecast", wx_temp=50.0, wx_wind=12.0,
                       wx_gust=None, wx_precip=0.0)])[0]
    line = html.split('class="gap wx">')[1].split("</div>")[0]
    assert "<" not in line and "no rain" in line
