"""Does weather, entered as matchup interactions, improve on the margin model,
and does it beat the market? The test for issue #26.

  uv run python ops/backtest_nfl_weather_layer.py margins   # once; ~30 min, cached
  uv run python ops/backtest_nfl_weather_layer.py run       # gates, selection, grades

Stage 1 caches the residual source: the deep ensemble the live site uses,
walked forward week by week (2012-2026), sigma scaled by RECAL_SCALE exactly as
rundown() does. Ridge residuals would be the cheap choice and the wrong one:
the ensemble sees `indoor` and can learn outdoor-by-matchup effects the ridge
cannot, so a layer fitted on ridge residuals would double-count them when
applied to the ensemble's mu.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.nfl.rundown as rd  # noqa: E402
from src.core.walkforward import walk_forward  # noqa: E402

MARGINS = Path("data/nfl/wf_ensemble_margins.csv")
FIRST, TUNE_LAST, HOLD_LAST = 2012, 2021, 2025


def ensemble_margins(df, seasons, path=MARGINS):
    """Walk-forward ensemble mu/sigma per game, cached per season (resumable)."""
    from src.core.ensemble import DeepEnsemble
    fac = lambda: DeepEnsemble(n_members=5, hidden=16, weight_decay=1e-2, epochs=200, seed=0)  # noqa: E731
    have = pd.read_csv(path) if path.exists() else pd.DataFrame()
    seasons = list(seasons)
    # Finished seasons never change; the season in progress grows weekly, so
    # it is always recomputed.
    done = set(have["season"]) - {max(seasons)} if len(have) else set()
    if len(have):
        have = have[have["season"].isin(done)]
    for s in seasons:
        if s in done:
            continue
        t = time.time()
        p = walk_forward(df, rd.V3_COLS, s, half_life_seasons=rd.DECAY_HL,
                         model_factory=fac, refit_every=1, min_train=100)
        p["sigma"] = rd.RECAL_SCALE * p["sigma"]
        p = p[["game_id", "season", "week", "home_team", "away_team", "y", "mu", "sigma"]]
        have = pd.concat([have, p], ignore_index=True)
        # The file is public: only finished games (y known) are written, so it
        # never carries the model's margin for a game not yet played.
        have[have["y"].notna()].to_csv(path, index=False, float_format="%.6g")
        print(f"  {s}: {len(p)} games, {time.time() - t:.0f}s", file=sys.stderr)
    return have


# ---------------------------------------------------------------------------
# Stage 2. Everything below was fixed before any result was seen (2026-12-07):
# tuning = walk-forward over 2014-2021 (training from 2012), holdout = 2022-2025
# untouched until the selection is frozen, live = 2026 against Kalshi asks.
# ---------------------------------------------------------------------------
from scipy.stats import norm  # noqa: E402

import src.nfl.weather_layer as wl  # noqa: E402
from src.core.models import gaussian_nll  # noqa: E402
from src.nfl.weather import OUT as GAME_WEATHER  # noqa: E402
from ops.backtest_nfl_ml import implied, decimal, paper  # noqa: E402

TUNE = (2014, TUNE_LAST)
HOLD = (TUNE_LAST + 1, HOLD_LAST)
EDGE = 0.04                 # the live rule's threshold, unchanged
JUICE = 1.909               # -110, as nfl_site.SPREAD_JUICE
B = 2000
RNG = np.random.default_rng(20261207)


def assemble(frame, margins):
    """One row per played game with the ensemble's walk-forward mu/sigma, the
    weather, the four terms (and the gust variant), and the Vegas close."""
    edges = wl.style_edges(frame, wl.load_style())
    wx = wl.game_weather(frame, pd.read_csv(GAME_WEATHER), None)
    xw = wl.term_matrix(frame, wx, edges, "wind")
    xg = wl.term_matrix(frame, wx, edges, "gust")["wind_x_air"].rename("gust_x_air")
    cols = ["game_id", "season", "week", "gameday", "home_team", "away_team",
            "spread_line", "home_moneyline", "away_moneyline", "y"]
    d = frame[cols].join(wx).join(xw).join(xg)
    d = d.merge(margins[["game_id", "mu", "sigma"]], on="game_id", how="inner")
    clim = d["y"].notna() & d["wx_src"].eq("climatology")
    if clim.any():
        print(f"  dropped {int(clim.sum())} played outdoor games with no archive weather")
    d = d[d["y"].notna() & ~clim].reset_index(drop=True)
    d["r"] = d["y"] - d["mu"]
    d["key"] = d["season"] * 100 + d["week"]
    ml = d[["home_moneyline", "away_moneyline"]].notna().all(axis=1)
    ih = d.loc[ml, "home_moneyline"].map(implied)
    ia = d.loc[ml, "away_moneyline"].map(implied)
    d.loc[ml, "mkt_home"] = ih / (ih + ia)
    d.loc[ml, "dec_home"] = d.loc[ml, "home_moneyline"].map(decimal)
    d.loc[ml, "dec_away"] = d.loc[ml, "away_moneyline"].map(decimal)
    return d


def X_of(d, wind_var):
    X = d[wl.TERMS].copy()
    if wind_var == "gust":
        X["wind_x_air"] = d["gust_x_air"]
    return X


def in_range(d, lo_hi):
    return d["season"].between(*lo_hi).values


def wf_delta(d, X, active, mask, resid=None):
    """Walk-forward: for each week in `mask`, OLS on every earlier row."""
    out = np.zeros(len(d))
    if not active:
        return out
    A, r, key = X[list(active)].values, (d["r"].values if resid is None else resid), d["key"].values
    for k in np.unique(key[mask]):
        tr, te = key < k, mask & (key == k)
        b, *_ = np.linalg.lstsq(A[tr], r[tr], rcond=None)
        out[te] = A[te] @ b
    return out


def wf_sigma_mult(d, w, delta, mask):
    out = np.ones(len(d))
    z = (d["r"].values - delta) / d["sigma"].values
    key = d["key"].values
    for k in np.unique(key[mask]):
        tr, te = key < k, mask & (key == k)
        out[te] = np.exp(wl.fit_gamma(w[tr], z[tr]) * w[te])
    return out


def nll(d, delta=0.0, mult=1.0):
    return gaussian_nll(d["y"].values, d["mu"].values + delta, d["sigma"].values * mult)


def boot(diff, key):
    """Mean of a per-game difference with a 95% CI from resampling weeks."""
    g = pd.DataFrame({"d": diff, "k": key}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = RNG.integers(0, len(s), size=(B, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def fmt(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def select(d, label="ensemble"):
    """Wind variable, then drop-one gating on the tuning seasons."""
    m = in_range(d, TUNE)
    base = nll(d)[m]
    res = {"n_tune": int(m.sum()), "n_tune_outdoor": int((m & d["wx_src"].eq("archive").values).sum())}
    full = {}
    for wv in ("wind", "gust"):
        full[wv] = wf_delta(d, X_of(d, wv), wl.TERMS, m)
        res[f"full_{wv}_vs_base"] = boot(base - nll(d, full[wv])[m], d["key"].values[m])
    wind_var = min(("wind", "gust"), key=lambda wv: nll(d, full[wv])[m].mean())
    X = X_of(d, wind_var)
    nf = nll(d, full[wind_var])[m]
    keep, drop1, single = [], {}, {}
    for t in wl.TERMS:
        others = [u for u in wl.TERMS if u != t]
        drop1[t] = boot(nll(d, wf_delta(d, X, others, m))[m] - nf, d["key"].values[m])
        single[t] = boot(base - nll(d, wf_delta(d, X, [t], m))[m], d["key"].values[m])
        if drop1[t][1] > 0:
            keep.append(t)
    print(f"\n[{label}] tuning {TUNE[0]}-{TUNE[1]}: {res['n_tune']} games "
          f"({res['n_tune_outdoor']} outdoor with archive weather). Gaussian NLL, + = better")
    for wv in ("wind", "gust"):
        print(f"  all four ({wv:<4}) vs base      {fmt(res[f'full_{wv}_vs_base'])}")
    print(f"  wind variable chosen: {wind_var}")
    for t in wl.TERMS:
        print(f"  {t:<12} alone vs base {fmt(single[t])}   drop-one cost {fmt(drop1[t])}"
              f"   {'KEEP' if t in keep else 'weight 0'}")
    res.update(wind_var=wind_var, active=keep,
               drop1={t: list(v) for t, v in drop1.items()},
               single={t: list(v) for t, v in single.items()})
    return res


def sigma_test(d, wind_var, active):
    m = in_range(d, TUNE)
    X = X_of(d, wind_var)
    delta = wf_delta(d, X, active, m)
    n0 = nll(d, delta)[m]
    out, best = {}, None
    ws = {"rain": np.log1p(d["precip_mm"].fillna(0).clip(lower=0)).values,
          "wind": d["wind"].fillna(0).values}
    print("\n  sigma test, sigma * exp(gamma * w), max likelihood, walk-forward:")
    for name, w in ws.items():
        mult = wf_sigma_mult(d, w, delta, m)
        t = boot(n0 - nll(d, delta, mult)[m], d["key"].values[m])
        tr = d["season"].values <= TUNE[1]
        g = wl.fit_gamma(w[tr], (d["r"].values[tr] - delta[tr]) / d["sigma"].values[tr])
        out[name] = {"nll_gain": list(t), "gamma_through_tune": g}
        passed = t[1] > 0
        print(f"    w = {name:<4}  gamma {g:+.4f}  NLL gain {fmt(t)}  {'PASS' if passed else 'no'}")
        if passed and (best is None or t[0] > out[best]["nll_gain"][0]):
            best = name
    return best, out


def market_gate(d, wind_var):
    """Does the Vegas line already price these terms? Regress (y - spread_line)
    on them over the tuning seasons, CIs by resampling weeks."""
    m = in_range(d, (FIRST, TUNE_LAST)) & d["spread_line"].notna().values
    X = X_of(d, wind_var).values[m]
    out = {}
    for name, resid in (("vs Vegas line", (d["y"] - d["spread_line"]).values[m]),
                        ("vs ensemble mu", d["r"].values[m])):
        b, *_ = np.linalg.lstsq(X, resid, rcond=None)
        keys = d["key"].values[m]
        uk = np.unique(keys)
        pos = {k: np.where(keys == k)[0] for k in uk}
        bs = []
        for _ in range(500):
            rows = np.concatenate([pos[k] for k in RNG.choice(uk, len(uk))])
            bb, *_ = np.linalg.lstsq(X[rows], resid[rows], rcond=None)
            bs.append(bb)
        lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
        out[name] = {t: [float(b[i]), float(lo[i]), float(hi[i])] for i, t in enumerate(wl.TERMS)}
    print(f"\nMarket gate, {FIRST}-{TUNE_LAST}: OLS of the residual on the terms "
          f"(points of margin per unit; 95% CI by week)")
    for t in wl.TERMS:
        a, b_ = out["vs Vegas line"][t], out["vs ensemble mu"][t]
        print(f"  {t:<12} vs Vegas {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]   "
              f"vs model {b_[0]:+.3f} [{b_[1]:+.3f}, {b_[2]:+.3f}]")
    return out


def ats(sub, p_cover):
    has = sub["spread_line"].notna().values & (sub["y"].values != sub["spread_line"].values)
    hc = sub["y"].values > sub["spread_line"].values
    pick_home = p_cover >= 0.5
    won = np.where(pick_home, hc, ~hc)[has]
    flag = (np.maximum(p_cover, 1 - p_cover) >= 1 / JUICE + EDGE)[has]
    pnl = np.where(won[flag], 15 * (JUICE - 1), -15.0)
    return {"picks": int(has.sum()), "pick_win": float(won.mean()) if has.any() else np.nan,
            "flag_bets": int(flag.sum()), "flag_roi": float(100 * pnl.sum() / (15 * len(pnl))) if len(pnl) else np.nan}


def grade(d, mask, delta, mult, label):
    s = d[mask].copy()
    dl, ml_ = delta[mask], mult[mask]
    s["p_base"] = norm.cdf(s["mu"] / s["sigma"])
    s["p_adj"] = norm.cdf((s["mu"] + dl) / (s["sigma"] * ml_))
    yb = (s["y"] > 0).astype(float).values
    out = {"label": label, "n": len(s),
           "n_moved": int(((np.abs(dl) > 1e-9) | (np.abs(ml_ - 1) > 1e-9)).sum())}
    out["nll_gain"] = boot(gaussian_nll(s["y"].values, s["mu"].values, s["sigma"].values)
                           - gaussian_nll(s["y"].values, s["mu"].values + dl, s["sigma"].values * ml_),
                           s["key"].values)
    hm = s["mkt_home"].notna().values
    br = lambda p: float(np.mean((p[hm] - yb[hm]) ** 2))  # noqa: E731
    ll = lambda p: float(-np.mean(yb[hm] * np.log(np.clip(p[hm], 1e-6, 1)) + (1 - yb[hm]) * np.log(np.clip(1 - p[hm], 1e-6, 1))))  # noqa: E731
    out["brier"] = {"base": br(s["p_base"].values), "adjusted": br(s["p_adj"].values), "vegas": br(s["mkt_home"].values)}
    out["logloss"] = {"base": ll(s["p_base"].values), "adjusted": ll(s["p_adj"].values), "vegas": ll(s["mkt_home"].values)}
    sm = s[hm]
    out["ml_base"] = paper(sm.assign(p_home=sm["p_base"]), EDGE)
    out["ml_adj"] = paper(sm.assign(p_home=sm["p_adj"]), EDGE)
    pcb = 1 - norm.cdf((s["spread_line"] - s["mu"]) / s["sigma"])
    pca = 1 - norm.cdf((s["spread_line"] - s["mu"] - dl) / (s["sigma"] * ml_))
    out["ats_base"], out["ats_adj"] = ats(s, np.asarray(pcb)), ats(s, np.asarray(pca))
    a_grid = np.arange(0, 1.001, 0.05)
    for k, p in (("blend_base", s["p_base"].values), ("blend_adj", s["p_adj"].values)):
        out[k] = float(min(a_grid, key=lambda a: np.mean((a * p[hm] + (1 - a) * sm["mkt_home"].values - yb[hm]) ** 2)))
    print(f"\n{label}: {out['n']} games, {out['n_moved']} where the layer moved anything")
    print(f"  NLL gain over base {fmt(out['nll_gain'])}")
    for k in ("brier", "logloss"):
        v = out[k]
        print(f"  {k:<8} base {v['base']:.4f}  adjusted {v['adjusted']:.4f}  Vegas {v['vegas']:.4f}")
    for k in ("ml_base", "ml_adj"):
        n, w, pnl, roi = out[k]
        print(f"  ML vs Vegas, edge >= 4% ({k[3:]:<4}) bets {n:>4}  win {100 * w / n if n else 0:5.1f}%  ROI {roi:+6.1f}%")
    for k in ("ats_base", "ats_adj"):
        v = out[k]
        print(f"  ATS ({k[4:]:<4}) every-game pick win {100 * v['pick_win']:.1f}% of {v['picks']}; "
              f"flagged bets {v['flag_bets']} ROI {v['flag_roi']:+.1f}% at -110")
    print(f"  best blend weight on the model vs Vegas: base {out['blend_base']:.2f}, adjusted {out['blend_adj']:.2f}")
    return out


def kalshi_2026(frame, d, X, active, sig, wind_var):
    """2026 at the decision-time Kalshi asks the rundown logged. Base = the
    logged live mu/sigma/p_home; the layer's coefficients are refit weekly on
    earlier games. Weather here is the observed archive, not the forecast the
    live layer will see, so this flatters the layer slightly."""
    log = pd.read_csv("data/nfl/rundown_log.csv")
    log = log.dropna(subset=["mkt_home", "mkt_away", "mu", "sigma"])
    log = log[pd.to_datetime(log["run_ts"], utc=True) < pd.to_datetime(log["kick_iso"], utc=True, errors="coerce")]
    log = log.sort_values("run_ts").drop_duplicates("game_id", keep="last")
    f26 = frame[frame["season"] == frame["season"].max()]
    f26 = f26.assign(lid=f26["gameday"].dt.strftime("%Y-%m-%d") + "_" + f26["away_team"] + "_" + f26["home_team"])
    j = log.merge(f26[["lid", "game_id"]], left_on="game_id", right_on="lid", suffixes=("_log", ""))
    j = j.merge(d[["game_id", "key", "y"] + wl.TERMS + ["gust_x_air", "precip_mm", "wind"]], on="game_id")
    if j.empty:
        print("\n2026 vs Kalshi: no logged prices matched played games")
        return {}
    Xd = X_of(d, wind_var)
    delta = np.zeros(len(j))
    if active:
        for k in np.unique(j["key"]):
            tr = d["key"].values < k
            b, *_ = np.linalg.lstsq(Xd[active].values[tr], d["r"].values[tr], rcond=None)
            te = (j["key"] == k).values
            delta[te] = X_of(j, wind_var)[active].values[te] @ b
    mult = np.ones(len(j))
    if sig:
        w_all = np.log1p(d["precip_mm"].fillna(0)).values if sig == "rain" else d["wind"].values
        wj = np.log1p(j["precip_mm"].fillna(0)).values if sig == "rain" else j["wind"].values
        for k in np.unique(j["key"]):
            tr = d["key"].values < k
            g = wl.fit_gamma(w_all[tr], d["r"].values[tr] / d["sigma"].values[tr])
            te = (j["key"] == k).values
            mult[te] = np.exp(g * wj[te])
    # Shift the logged p_home itself: rebuilding it from the logged mu and
    # sigma (rounded to 0.1) would move it even when the layer moves nothing.
    z0 = norm.ppf(np.clip(j["p_home"].values, 1e-6, 1 - 1e-6))
    pa = norm.cdf((z0 * j["sigma"].values + delta) / (j["sigma"].values * mult))

    def k_paper(p):
        bets = []
        for pi, r in zip(p, j.itertuples()):
            eh = pi - r.mkt_home - rd.kalshi_fee(r.mkt_home)
            ea = (1 - pi) - r.mkt_away - rd.kalshi_fee(r.mkt_away)
            if max(eh, ea) <= EDGE:
                continue
            ask, won = (r.mkt_home, r.y > 0) if eh >= ea else (r.mkt_away, r.y < 0)
            c = 15 / (ask + rd.kalshi_fee(ask))
            bets.append(c - 15 if won else -15.0)
        return len(bets), float(sum(bets)), float(100 * sum(bets) / (15 * len(bets))) if bets else 0.0

    yb = (j["y"] > 0).astype(float).values
    out = {"n": len(j), "moved": int((np.abs(delta) > 1e-9).sum()),
           "brier_base": float(np.mean((j["p_home"].values - yb) ** 2)),
           "brier_adj": float(np.mean((pa - yb) ** 2)),
           "brier_kalshi": float(np.mean((j["mkt_home"].values / (j["mkt_home"].values + j["mkt_away"].values) - yb) ** 2)),
           "base": k_paper(j["p_home"].values), "adj": k_paper(pa)}
    print(f"\n2026 vs Kalshi decision-time asks: {out['n']} played games, layer moved {out['moved']}")
    print(f"  Brier base {out['brier_base']:.4f}  adjusted {out['brier_adj']:.4f}  Kalshi {out['brier_kalshi']:.4f}")
    for k in ("base", "adj"):
        n, pnl, roi = out[k]
        print(f"  ML at Kalshi, edge > 4% after fee ({k:<4}) bets {n:>3}  P&L {pnl:+8.2f}  ROI {roi:+6.1f}%")
    return out


def ridge_residuals(frame, seasons):
    parts = [walk_forward(frame, rd.V3_COLS, s, lam=rd.LIN_LAM, half_life_seasons=rd.DECAY_HL)
             for s in seasons]
    return pd.concat(parts, ignore_index=True)


def run(frame):
    margins = pd.read_csv(MARGINS)
    d = assemble(frame, margins)
    print(f"{len(d)} played games {FIRST}-{int(d['season'].max())} with walk-forward ensemble margins")
    gate = market_gate(d, "wind")
    sel = select(d)
    wind_var, active = sel["wind_var"], sel["active"]
    sig, sig_out = sigma_test(d, wind_var, active)
    X = X_of(d, wind_var)

    # Frozen. Only now is the holdout looked at.
    hm = in_range(d, HOLD)
    delta = wf_delta(d, X, active, hm)
    mult = np.ones(len(d))
    if sig:
        w = np.log1p(d["precip_mm"].fillna(0)).values if sig == "rain" else d["wind"].values
        mult = wf_sigma_mult(d, w, delta, hm)
    hold = grade(d, hm, delta, mult, f"HOLDOUT {HOLD[0]}-{HOLD[1]}, selected layer {active or '(no terms)'}"
                 + (f", sigma on {sig}" if sig else ""))
    ref = grade(d, hm, wf_delta(d, X, wl.TERMS, hm), np.ones(len(d)),
                f"HOLDOUT {HOLD[0]}-{HOLD[1]}, all four terms (reference only, not shipped)")
    outdoor = hm & d["wx_src"].eq("archive").values
    ref_out = grade(d, outdoor, wf_delta(d, X, wl.TERMS, outdoor), np.ones(len(d)),
                    "HOLDOUT outdoor games only, all four terms (reference)")
    k26 = kalshi_2026(frame, d, X, active, sig, wind_var)

    print("\nSensitivity: the same selection on ridge residuals (history_tables' model)")
    rr = ridge_residuals(frame, range(FIRST, HOLD_LAST + 1))
    dr = d.drop(columns=["mu", "sigma", "r"]).merge(rr[["game_id", "mu", "sigma"]], on="game_id")
    dr["r"] = dr["y"] - dr["mu"]
    sel_r = select(dr, label="ridge")

    # Live coefficients, frozen for the 2026 season: every game through 2025.
    tr = d["season"].values <= HOLD_LAST
    coefs = wl.fit(X[tr], d["r"].values[tr], active)
    sigma_cfg = None
    if sig:
        w = np.log1p(d["precip_mm"].fillna(0)).values if sig == "rain" else d["wind"].values
        dl = X[active].values[tr] @ np.array([coefs[t] for t in active]) if active else 0.0
        sigma_cfg = {"var": sig, "gamma": wl.fit_gamma(w[tr], (d["r"].values[tr] - dl) / d["sigma"].values[tr])}
    cfg = {
        "coef_version": f"fit-through-{HOLD_LAST}@{pd.Timestamp.now():%Y-%m-%d}",
        "fitted_on": f"{FIRST}-{HOLD_LAST}, {int(tr.sum())} games, ensemble walk-forward residuals",
        "wind_var": wind_var, "active": active,
        "coefs": coefs, "sigma": sigma_cfg,
        "note": "Display and log only. The verdict stays on the base p_home (issue #26, Phase 1).",
        "backtest": {"selection": sel, "sigma_test": sig_out, "market_gate": gate,
                     "holdout": hold, "holdout_all_terms": ref, "holdout_outdoor_all_terms": ref_out,
                     "kalshi_2026": k26, "ridge_selection": {"active": sel_r["active"], "wind_var": sel_r["wind_var"]}},
    }
    wl.LAYER_PATH.write_text(json.dumps(cfg, indent=1, default=float) + "\n")
    print(f"\nwrote {wl.LAYER_PATH.relative_to(wl.ROOT)}: active {active or 'none'}, "
          f"coefs {({t: round(v, 4) for t, v in coefs.items() if v})}, sigma {sigma_cfg}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["margins", "run"])
    a = ap.parse_args()
    frame = rd.build_frame("data/nfl/games.csv", "data/nfl/team_game_stats.csv")
    if a.stage == "margins":
        ensemble_margins(frame, range(FIRST, int(frame["season"].max()) + 1))
    else:
        run(frame)
