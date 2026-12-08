"""The weather human layer (issue #26): an adjustment that sits ON TOP of the
margin model and never inside it.

The margin model says P(margin | team ratings). Weather does not add points to
a team. It changes the kind of game that gets played, and helps whichever team
is built for that game. So weather enters here only as an interaction with a
matchup trait. The base model's mu, sigma and p_home are inputs and are never
modified; the rundown shows both.

Pre-registered on 2026-12-07, before any result was seen:

  rain_x_run   log1p(precip mm) x rushing edge
               (off_rush_diff - def_rush_diff, already in the margin frame)
  wind_x_air   wind mph x deep-passing edge: air yards per attempt of a side's
               offence plus what the opposing defence allows, home minus away
  cold_x_pass  max(0, 70F - temp) / 10 x pass-heavy edge (pass rate over
               expected, home minus away)
  rain_x_ball  log1p(precip mm) x giveaway edge: fumbles + INTs per play of a
               side's offence plus the opposing defence's takeaways

Natural units, no intercept and nothing standardised, so a covered roof, or a
dry, calm, 70-degree day, contributes exactly zero. Coefficients come from OLS
on (actual margin - the deep ensemble's walk-forward mu). A term that does not
earn its place on the tuning seasons gets weight zero; the selection, the sigma
test and the grades against the market are in ops/backtest_nfl_weather_layer.py,
which writes the frozen live coefficients to data/nfl/weather_layer.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.nfl.features import FRANCHISE_MAP, NEUTRAL_TEMP, weather_columns
from src.nfl.weather import OUT as GAME_WEATHER, load_stadiums

ROOT = Path(__file__).resolve().parents[2]
STYLE_PATH = ROOT / "data" / "nfl" / "team_game_style.csv"
LAYER_PATH = ROOT / "data" / "nfl" / "weather_layer.json"
STYLE_COLS = ["off_air_ypa", "def_air_ypa", "off_pass_oe", "off_giveaway", "def_takeaway"]
STYLE_HALF_LIFE = 8
TERMS = ["rain_x_run", "wind_x_air", "cold_x_pass", "rain_x_ball"]
# Plain-English names for the game card; a lay reader never sees the term ids.
LABELS = {"rain_x_run": "rain and the run game", "wind_x_air": "wind and deep passing",
          "cold_x_pass": "cold and pass-heavy offenses", "rain_x_ball": "rain and ball security"}


# ---- matchup traits -------------------------------------------------------

def load_style(path=STYLE_PATH):
    s = pd.read_csv(path)
    s["team"] = s["team"].replace(FRANCHISE_MAP)
    return s


def style_edges(frame, style, half_life=STYLE_HALF_LIFE):
    """Home-minus-away style edges per game, from each team's state BEFORE the
    game (no leakage). An 8-game EWMA carried across seasons, like the margin
    model's EPA features. Every team starts at the same value, so the first
    weeks of the first season say "level"; the layer trains from 2012 on."""
    decay = 0.5 ** (1.0 / half_life)
    first = str(int(frame["season"].min()))
    seed = style[style["game_id"].str.startswith(first + "_")]
    init = (seed if len(seed) else style)[STYLE_COLS].mean().to_dict()
    lookup = {(r.game_id, r.team): r for r in style.itertuples(index=False)}
    state = {}
    n = len(frame)
    air, passoe, give = np.empty(n), np.empty(n), np.empty(n)
    for i, row in enumerate(frame.itertuples(index=False)):
        hs = state.setdefault(row.home_team, dict(init))
        as_ = state.setdefault(row.away_team, dict(init))
        air[i] = (hs["off_air_ypa"] + as_["def_air_ypa"]) - (as_["off_air_ypa"] + hs["def_air_ypa"])
        passoe[i] = hs["off_pass_oe"] - as_["off_pass_oe"]
        give[i] = (hs["off_giveaway"] + as_["def_takeaway"]) - (as_["off_giveaway"] + hs["def_takeaway"])
        if pd.isna(row.result):
            continue
        for team, st in ((row.home_team, hs), (row.away_team, as_)):
            obs = lookup.get((row.game_id, team))
            if obs is None:
                continue
            for c in STYLE_COLS:
                v = getattr(obs, c)
                if pd.notna(v):
                    st[c] = decay * st[c] + (1 - decay) * float(v)
    return pd.DataFrame({"air_edge": air, "passoe_edge": passoe, "giveaway_edge": give},
                        index=frame.index)


# ---- weather as the layer sees it -----------------------------------------

def _by_game(rows):
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=["temp", "wind", "gust", "precip_mm"])
    return rows.drop_duplicates("game_id", keep="last").set_index("game_id")


def game_weather(frame, archive=None, forecast=None, stadiums=None):
    """Per-row temp, wind, gust, precip_mm and where they came from (wx_src).

    indoor        dome or retractable roof: 70F, calm, dry. A retractable
                  roof's status is unknown until after the game, so it is
                  neutral in training and live alike.
    neutral_site  London, Mexico City...: not fetched, neutral.
    forecast      an unplayed outdoor game with an Open-Meteo forecast.
    archive       a played outdoor game with ERA5 reanalysis.
    climatology   outdoor, but neither: temp and wind fall back through
                  weather_columns to the same-month median of archive
                  readings; rain and gusts are unknown, so those terms are 0.
    """
    st = load_stadiums() if stadiums is None else stadiums
    roof = frame["stadium_id"].map(st["roof_type"])
    neutral = (frame["location"].fillna("Home").eq("Neutral") if "location" in frame.columns
               else pd.Series(False, index=frame.index))
    outdoor = roof.eq("outdoor") & ~neutral
    arch, fc = _by_game(archive), _by_game(forecast)
    gid = frame["game_id"]
    has_fc = outdoor & gid.isin(fc.index) & frame["result"].isna()
    has_arch = outdoor & gid.isin(arch.index) & ~has_fc

    # Archive readings go into the frame's temp/wind, so the month medians
    # weather_columns falls back on come from the same source as training.
    w = pd.DataFrame({"game_id": gid, "gameday": frame["gameday"], "result": frame["result"],
                      "roof": np.where(outdoor, "outdoors", "closed"),
                      "temp": gid.map(arch["temp"]).where(has_arch),
                      "wind": gid.map(arch["wind"]).where(has_arch)}, index=frame.index)
    override = {}
    for g in gid[has_fc]:
        r = fc.loc[g]
        o = {k: float(r[k]) for k in ("temp", "wind") if pd.notna(r[k]) and np.isfinite(r[k])}
        if o:
            override[g] = o
    temp, wind = weather_columns(w, override=override)

    src = np.select([neutral, ~outdoor, has_fc, has_arch],
                    ["neutral_site", "indoor", "forecast", "archive"], "climatology")
    gust = gid.map(fc["gust"]).where(has_fc).fillna(gid.map(arch["gust"]).where(has_arch))
    precip = gid.map(fc["precip_mm"]).where(has_fc).fillna(gid.map(arch["precip_mm"]).where(has_arch))
    covered = ~outdoor
    return pd.DataFrame({"temp": temp, "wind": wind,
                         "gust": gust.where(~covered, 0.0).astype(float),
                         "precip_mm": precip.where(~covered, 0.0).astype(float),
                         "wx_src": src}, index=frame.index)


def term_matrix(frame, weather, edges, wind_var="wind"):
    """The four interaction terms, in natural units. Unknown rain or gusts
    (climatology rows) enter as 0, never as a guess."""
    rain = np.log1p(weather["precip_mm"].clip(lower=0).fillna(0.0))
    windv = weather[wind_var].fillna(0.0)
    cold = np.maximum(0.0, NEUTRAL_TEMP - weather["temp"]) / 10.0
    rush = frame["off_rush_diff"] - frame["def_rush_diff"]
    X = pd.DataFrame({
        "rain_x_run": rain * rush,
        "wind_x_air": windv * edges["air_edge"],
        "cold_x_pass": cold * edges["passoe_edge"],
        "rain_x_ball": rain * edges["giveaway_edge"],
    }, index=frame.index)
    return X.fillna(0.0)


# ---- fit and apply ----------------------------------------------------------

def fit(X, resid, active=TERMS):
    """OLS with no intercept on the active terms. Inactive terms are exactly 0."""
    coefs = dict.fromkeys(TERMS, 0.0)
    active = list(active)
    if active:
        b, *_ = np.linalg.lstsq(np.asarray(X[active], dtype=float),
                                np.asarray(resid, dtype=float), rcond=None)
        coefs.update({t: float(v) for t, v in zip(active, b)})
    return coefs


def fit_gamma(w, z):
    """Maximum-likelihood gamma for resid ~ N(0, (sigma * exp(gamma * w))^2),
    with z = resid / sigma. Not a regression of log r^2, which would push
    E[log chi2_1] = -1.27 into the slope."""
    from scipy.optimize import minimize_scalar
    w, z = np.asarray(w, float), np.asarray(z, float)
    nll = lambda g: float(np.sum(g * w + 0.5 * z ** 2 * np.exp(-2 * g * w)))  # noqa: E731
    return float(minimize_scalar(nll, bounds=(-2, 2), method="bounded").x)


def adjust(mu, sigma, X, coefs, gamma=0.0, w=None):
    """Base inputs in, base and adjusted out. Contributions are in percentage
    points of home win probability, one term at a time (they need not sum to
    the total, because the normal CDF is not linear)."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    c = np.array([coefs.get(t, 0.0) for t in TERMS])
    parts = np.asarray(X[TERMS], dtype=float) * c
    delta = parts.sum(axis=1)
    mult = np.exp(gamma * np.asarray(w, float)) if (w is not None and gamma) else np.ones_like(mu)
    p_base = norm.cdf(mu / sigma)
    out = {"mu_delta": delta, "sigma_mult": mult, "p_base": p_base,
           "p_adj": norm.cdf((mu + delta) / (sigma * mult))}
    for k, t in enumerate(TERMS):
        out[f"c_{t}"] = 100 * (norm.cdf((mu + parts[:, k]) / sigma) - p_base)
    return out


# ---- live -------------------------------------------------------------------

def load_layer(path=LAYER_PATH):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def live_adjust(frame, upcoming_index, mu, sigma, session=None, cfg=None):
    """Everything rundown() logs and shows for its upcoming rows, as a frame
    aligned to them. Fetches the forecast. Never raises: on any failure the
    rundown carries on with the base model alone."""
    try:
        from src.nfl.weather import weather_for_games
        cfg = cfg if cfg is not None else (load_layer() or {})
        coefs = cfg.get("coefs", {})
        sig = cfg.get("sigma") or {}
        edges = style_edges(frame, load_style())
        archive = pd.read_csv(GAME_WEATHER) if GAME_WEATHER.exists() else None
        try:
            forecast = weather_for_games(frame.loc[upcoming_index], "forecast", session=session)
        except Exception as e:  # network: fall back to climatology, say so
            print(f"weather layer: forecast unavailable ({e})", file=sys.stderr)
            forecast = None
        wx = game_weather(frame, archive, forecast)
        X = term_matrix(frame, wx, edges, cfg.get("wind_var", "wind")).loc[upcoming_index]
        wu = wx.loc[upcoming_index]
        wvar = sig.get("var")
        w = np.log1p(wu["precip_mm"].fillna(0)) if wvar == "rain" else (
            wu["wind"] if wvar == "wind" else None)
        res = adjust(mu, sigma, X, coefs, float(sig.get("gamma", 0.0)), w)
        out = pd.DataFrame({
            "p_home_wx": res["p_adj"], "mu_wx_delta": res["mu_delta"],
            "sigma_wx_mult": res["sigma_mult"], "wx_src": wu["wx_src"].values,
            "wx_temp": wu["temp"].values, "wx_wind": wu["wind"].values,
            "wx_gust": wu["gust"].values, "wx_precip": wu["precip_mm"].values,
            **{f"wx_c_{t}": res[f"c_{t}"] for t in TERMS},
        }, index=upcoming_index)
        out["coef_version"] = cfg.get("coef_version", "none")
        return out
    except Exception as e:
        print(f"weather layer: skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return None


def describe(rec, home, away):
    """One plain line for the game card, for a reader who knows football but
    not the model. Our own win chance is always shown, with or without the
    weather; the weather figure never replaces it."""
    src = rec.get("wx_src")
    if src in (None, "") or (isinstance(src, float) and np.isnan(src)):
        return None
    if src == "indoor":
        return "Weather: this stadium has a roof, so weather does not change our win chance."
    if src == "neutral_site":
        return ("Weather: neutral-site games are left out of our weather testing, "
                "so weather does not change our win chance.")
    # A reading can be missing (a forecast without wind, a month with no
    # history); leave it out rather than print "nan".
    t, wd = rec.get("wx_temp"), rec.get("wx_wind")
    bits = ([f"{t:.0f}°F"] if t is not None and not pd.isna(t) else []) + \
           ([f"wind {wd:.0f} mph"] if wd is not None and not pd.isna(wd) else [])
    pr = rec.get("wx_precip")
    if pr is not None and not pd.isna(pr):
        inches = pr / 25.4
        bits.append(f"{inches:.2f} inches of rain during the game" if pr >= 0.1 else "no rain")
    if src == "forecast":
        head = "Game-time forecast (Open-Meteo)" + (": " + ", ".join(bits) if bits else "") + "."
    else:
        head = ("No forecast yet. Typical outdoor NFL weather for the game's month (Open-Meteo)"
                + (": " + ", ".join(bits) if bits else "") + ".")
    pb, pa = rec.get("p_home"), rec.get("p_home_wx")
    if pb is None or pa is None or pd.isna(pa):
        return head
    terms = [(LABELS[t], rec.get(f"wx_c_{t}", 0.0)) for t in TERMS]
    terms = [(lab, v) for lab, v in terms if v is not None and not pd.isna(v) and abs(v) >= 0.05]
    if not terms:
        return head + (f" Weather has shown no measurable effect in our testing, so our "
                       f"win chance for the {home} stays at {pb * 100:.1f}%.")
    # Each effect is named with the team it helps, in percentage points of
    # win chance (not points on the scoreboard).
    named = "; ".join(f"{lab}: {abs(v):.1f} percentage points toward the {home if v > 0 else away}"
                      for lab, v in terms)
    return head + (f" Adding the forecast, our win chance for the {home} moves from "
                   f"{pb * 100:.1f}% to {pa * 100:.1f}% ({named}).")
