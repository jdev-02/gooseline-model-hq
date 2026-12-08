"""NFL selection discipline: season Z-scores, lasso survival, linear vs ensemble gap.

Same method as ops/experiment_mlb_selection.py on the NFL margin model's
12 features (rundown.V3_COLS), graded on the linear proxy's span in
docs/baselines.md (2021-2025, weekly walk-forward, ridge lam=LIN_LAM,
season half-life DECAY_HL).

  zscore  ridge on V3_COLS vs ridge with each performance differential
          divided by its causal season SD. The deep ensemble is re-run on
          the Z set only if the ridge's NLL gain has a CI above zero
          (decided before the run: the ensemble walk-forward is the
          expensive one).
  lasso   L1 refit at the start of each season 2021-2025 and at week 9;
          which features and families survive, at the 2020-chosen alpha
          and at half and double it.
  gap     ridge vs deep ensemble (the cached walk-forward in
          data/nfl/wf_ensemble_margins.csv): does their disagreement predict
          which one is right, against outcomes and the de-vigged Vegas
          close 2021-2025, and against the Kalshi asks the rundown logged
          in 2026?

  uv run python ops/experiment_nfl_selection.py zscore|lasso|gap
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.nfl.rundown as rd  # noqa: E402
from src.core.eval import brier_score, reliability_diagram  # noqa: E402
from src.core.models import gaussian_nll  # noqa: E402
from src.core.season_scale import causal_season_scale  # noqa: E402
from src.core.selection import LassoGaussian, survival_table, family_table, boot, gap_table  # noqa: E402
from src.core.walkforward import walk_forward, evaluate, season_decay_weights  # noqa: E402
from ops.backtest_nfl_ml import implied, decimal, paper as paper_vegas  # noqa: E402

TEST = (2021, 2022, 2023, 2024, 2025)
VAL = 2020
OUT = Path("figures/nfl/selection")
MARGINS = Path("data/nfl/wf_ensemble_margins.csv")
N0 = 48             # ~3 weeks of games: weight on the prior season's SD early on
EDGE = 0.04
Z_COLS = ["kalman_diff", "pdiff_ewma_diff", "off_pass_diff", "off_rush_diff",
          "def_pass_diff", "def_rush_diff", "cpoe_diff"]
FAMILIES = {"kalman_diff": "team strength", "kalman_var": "team strength",
            "pdiff_ewma_diff": "point form",
            "off_pass_diff": "passing", "def_pass_diff": "passing", "cpoe_diff": "passing",
            "off_rush_diff": "rushing", "def_rush_diff": "rushing",
            "qb_fam_diff": "quarterback",
            "rest_diff": "context", "div_game": "context", "indoor": "context"}
RIDGE = dict(lam=rd.LIN_LAM, half_life_seasons=rd.DECAY_HL)


def frame():
    df = rd.build_frame("data/nfl/games.csv", "data/nfl/team_game_stats.csv")
    z = causal_season_scale(df, Z_COLS, season_col="season", date_col="gameday", n0=N0)
    df = pd.concat([df, z], axis=1)
    df["wk"] = df["season"] * 100 + df["week"]
    return df


def zed(cols):
    return [c + "_z" if c in Z_COLS else c for c in cols]


def grade(pr, label, embargo_pr=None):
    pr = pr[pr["y"].notna()]
    m = evaluate(pr)
    p = norm.cdf(pr["mu"] / pr["sigma"])
    y = (pr["y"].values > 0).astype(float)
    fig, rows = reliability_diagram(y, p, n_bins=10, label=label)
    plt.close(fig)
    r = {"arm": label, "n": len(pr), "nll": m["nll"], "rmse": m["rmse"], "brier": brier_score(y, p),
         "calib": max(abs(b[2] - b[3]) for b in rows if b[4] >= 50)}
    if embargo_pr is not None:
        r["nll_embargo"] = evaluate(embargo_pr[embargo_pr["y"].notna()])["nll"]
        r["embargo_pct"] = 100 * (r["nll_embargo"] - r["nll"]) / r["nll"]
    print(f"{label:<30} n {r['n']}  NLL {r['nll']:.4f}  RMSE {r['rmse']:.3f}  Brier {r['brier']:.4f}  "
          f"calib {r['calib']:.3f}" + (f"  embargo {r['embargo_pct']:+.2f}%" if embargo_pr is not None else ""))
    return r


def wf(df, cols, seasons=TEST, **kw):
    return pd.concat([walk_forward(df, cols, s, **kw) for s in seasons], ignore_index=True)


def nll_gain(df, pa, pb):
    j = pa.merge(pb, on="game_id", suffixes=("_a", "_b"))
    j = j[j["y_a"].notna()].merge(df[["game_id", "wk"]], on="game_id")
    g = gaussian_nll(j["y_a"], j["mu_a"], j["sigma_a"]) - gaussian_nll(j["y_a"], j["mu_b"], j["sigma_b"])
    return boot(g.values, j["wk"].values)


def stage_zscore(df):
    cols = rd.V3_COLS
    print(f"V3_COLS ({len(cols)}); scaled: {[c for c in cols if c in Z_COLS]}\n")
    pa, pz = wf(df, cols, **RIDGE), wf(df, zed(cols), **RIDGE)
    ra = grade(pa, "ridge, current", wf(df, cols, embargo_steps=1, **RIDGE))
    rz = grade(pz, "ridge, season Z-scored", wf(df, zed(cols), embargo_steps=1, **RIDGE))
    g, lo, hi = nll_gain(df, pa, pz)
    print(f"\nridge NLL gain per game, Z over current: {g:+.4f} [{lo:+.4f}, {hi:+.4f}] (95% CI, weeks resampled)")
    z_wins = rz["nll"] < ra["nll"] and rz["brier"] < ra["brier"]
    ok = z_wins and rz["calib"] < 0.10 and rz["embargo_pct"] <= 2.0
    print(f"Z beats current on NLL and Brier: {z_wins}; calib {rz['calib']:.3f}; "
          f"embargo {rz['embargo_pct']:+.2f}% -> {'PASS' if ok else 'FAIL'} on the ridge")
    rows = [dict(ra, nll_gain=0.0, ci=""), dict(rz, nll_gain=g, ci=f"[{lo:+.4f}, {hi:+.4f}]")]
    if lo > 0:
        from src.core.ensemble import DeepEnsemble
        fac = lambda: DeepEnsemble(n_members=5, hidden=16, weight_decay=1e-2, epochs=200, seed=0)  # noqa: E731
        print("\nridge gain CI is above zero: re-running the deep ensemble on the Z set")
        ez = wf(df, zed(cols), half_life_seasons=rd.DECAY_HL, model_factory=fac)
        ez["sigma"] = rd.RECAL_SCALE * ez["sigma"]
        ea = pd.read_csv(MARGINS)
        ea = ea[ea["season"].isin(TEST)].drop(columns="y").merge(df[["game_id", "y"]], on="game_id")
        rea, rez = grade(ea, "ensemble, current (cached)"), grade(ez, "ensemble, season Z-scored")
        ge, le, he = nll_gain(df, ea, ez)
        print(f"ensemble NLL gain, Z over current: {ge:+.4f} [{le:+.4f}, {he:+.4f}]")
        rows += [dict(rea, nll_gain=0.0, ci=""), dict(rez, nll_gain=ge, ci=f"[{le:+.4f}, {he:+.4f}]")]
    else:
        print("ridge gain CI includes zero: ensemble re-run not triggered (rule fixed before the run)")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "zscore.csv", index=False)


def pick_alpha(df, cols):
    best_a, best = None, 1e9
    for a in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        v = walk_forward(df, cols, VAL, half_life_seasons=rd.DECAY_HL, model_factory=lambda a=a: LassoGaussian(a))
        nll = evaluate(v)["nll"]
        if nll < best:
            best_a, best = a, nll
    return best_a


def stage_lasso(df):
    played = df[df["y"].notna()]
    folds = [(s, w) for s in TEST for w in (1, 9)]
    sets = {"raw": list(rd.V3_COLS), "Z": zed(rd.V3_COLS)}
    OUT.mkdir(parents=True, exist_ok=True)
    allfam = []
    for name, cols in sets.items():
        a0 = pick_alpha(df, cols)
        base_names = [c[:-2] if c.endswith("_z") else c for c in cols]
        print(f"\n[{name}] {len(cols)} features, {len(folds)} refits, alpha chosen on {VAL}: {a0}")
        for mult in (0.5, 1.0, 2.0):
            alpha = a0 * mult
            C = []
            for s, w in folds:
                tr = played[(played["season"] < s) | ((played["season"] == s) & (played["week"] < w))]
                sw = season_decay_weights(tr["season"].values, s, rd.DECAY_HL)
                C.append(LassoGaussian(alpha).fit(tr[cols].values, tr["y"].values, sample_weight=sw).coef_)
            C = np.array(C)
            st = survival_table(C, base_names, FAMILIES)
            ft = family_table(C, base_names, FAMILIES)
            if mult == 1.0:
                print(st.round(3).to_string(index=False))
                print(ft.round(3).to_string(index=False))
            else:
                kept = st.loc[st["kept_share"] > 0, "feature"].tolist()
                print(f"  alpha x{mult}: kept in any refit: {len(kept)} -> {kept}")
            st.assign(set=name, alpha=alpha).to_csv(OUT / f"lasso_survival_{name}_x{mult}.csv", index=False)
            allfam.append(ft.assign(set=name, alpha=alpha))
    pd.concat(allfam).to_csv(OUT / "lasso_families.csv", index=False)


def paper_kalshi(sub, p_col, thr=EDGE, stake=15.0):
    rows = []
    for r in sub.itertuples():
        p = getattr(r, p_col)
        eh = p - r.mkt_home - rd.kalshi_fee(r.mkt_home)
        ea = (1 - p) - r.mkt_away - rd.kalshi_fee(r.mkt_away)
        if eh >= thr:
            won, ask = r.won == 1, r.mkt_home
        elif ea >= thr:
            won, ask = r.won == 0, r.mkt_away
        else:
            continue
        cost = ask + rd.kalshi_fee(ask)
        rows.append(stake / cost - stake if won else -stake)
    return (len(rows), 100 * sum(rows) / (len(rows) * stake)) if rows else (0, float("nan"))


def by_bucket(k, fn):
    k = k.assign(q=pd.qcut(k["gap"].abs().rank(method="first"), 5, labels=False))
    rows = []
    for q in list(range(5)) + ["all"]:
        s = k if q == "all" else k[k["q"] == q]
        rows.append({"bucket": q, **fn(s)})
    return pd.DataFrame(rows)


def stage_gap(df):
    seasons = TEST + (int(df["season"].max()),)
    lin = wf(df, rd.V3_COLS, seasons=seasons, **RIDGE)
    ens = pd.read_csv(MARGINS).drop(columns="y")
    j = lin.merge(ens[["game_id", "mu", "sigma"]], on="game_id", suffixes=("_lin", "_ens"))
    j = j[j["y"].notna()].merge(df[["game_id", "wk", "gameday"]], on="game_id")
    j["p_lin"] = norm.cdf(j["mu_lin"] / j["sigma_lin"])
    j["p_ens"] = norm.cdf(j["mu_ens"] / j["sigma_ens"])
    j["gap"] = j["p_ens"] - j["p_lin"]
    j["won"] = (j["y"] > 0).astype(float)

    g = pd.read_csv("data/nfl/games.csv", low_memory=False)[["game_id", "away_moneyline", "home_moneyline"]]
    h = j[j["season"].isin(TEST)].merge(g, on="game_id").dropna(subset=["away_moneyline", "home_moneyline"])
    ih, ia = h["home_moneyline"].map(implied), h["away_moneyline"].map(implied)
    h["p_vegas"] = ih / (ih + ia)
    h["mkt_home"] = h["p_vegas"]
    h["dec_home"], h["dec_away"] = h["home_moneyline"].map(decimal), h["away_moneyline"].map(decimal)
    print(f"2021-2025 with a Vegas close ({len(h)} games): brier_diff = Brier(linear) - Brier(ensemble), "
          f"+ favours the ensemble")
    t = gap_table(h["p_ens"], h["p_lin"], h["won"], h["wk"], p_mkt=h["p_vegas"], labels=("ens", "lin"))
    print(t.round(4).to_string(index=False))
    for m in ("lin", "ens"):
        r = np.corrcoef(h["gap"].abs(), (h["y"] - h[f"mu_{m}"]).abs())[0, 1]
        print(f"  corr(|gap|, |margin error of {m}|) = {r:+.3f}")
    pv = by_bucket(h, lambda s: dict(zip(("bets_ens", "roi_ens"),
                                         [paper_vegas(s.assign(p_home=s["p_ens"]), EDGE)[i] for i in (0, 3)]))
                   | dict(zip(("bets_lin", "roi_lin"),
                              [paper_vegas(s.assign(p_home=s["p_lin"]), EDGE)[i] for i in (0, 3)])))
    print(f"\nPaper trades vs the Vegas close, edge >= {EDGE:.0%}, by |gap| quintile:")
    print(pv.round(1).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    t.merge(pv, on="bucket").assign(span="2021-2025 Vegas").to_csv(OUT / "gap_vegas.csv", index=False)

    log = pd.read_csv("data/nfl/rundown_log.csv", low_memory=False)
    log = log.dropna(subset=["mkt_home", "mkt_away"])
    log = log[pd.to_datetime(log["run_ts"], utc=True) < pd.to_datetime(log["kick_iso"], utc=True, errors="coerce")]
    log = log.sort_values("run_ts").drop_duplicates("game_id", keep="last")
    k = j[j["season"] == seasons[-1]].copy()
    k["lid"] = pd.to_datetime(k["gameday"]).dt.strftime("%Y-%m-%d") + "_" + k["away_team"] + "_" + k["home_team"]
    k = k.merge(log[["game_id", "mkt_home", "mkt_away"]].rename(columns={"game_id": "lid"}), on="lid")
    k["p_mkt"] = k["mkt_home"] / (k["mkt_home"] + k["mkt_away"])
    print(f"\n{seasons[-1]} at the logged Kalshi asks ({len(k)} games):")
    t26 = gap_table(k["p_ens"], k["p_lin"], k["won"], k["wk"], p_mkt=k["p_mkt"], labels=("ens", "lin"))
    print(t26.round(4).to_string(index=False))
    pk = by_bucket(k, lambda s: dict(zip(("bets_ens", "roi_ens"), paper_kalshi(s, "p_ens")))
                   | dict(zip(("bets_lin", "roi_lin"), paper_kalshi(s, "p_lin"))))
    print(f"\nPaper trades at the logged asks, edge >= {EDGE:.0%} after fees, by |gap| quintile:")
    print(pk.round(1).to_string(index=False))
    t26.merge(pk, on="bucket").assign(span=f"{seasons[-1]} Kalshi").to_csv(OUT / "gap_kalshi.csv", index=False)
    j.merge(k[["game_id", "mkt_home", "mkt_away", "p_mkt"]], on="game_id", how="left")[
        ["game_id", "season", "week", "home_team", "away_team", "y", "won", "mu_lin", "sigma_lin", "p_lin",
         "mu_ens", "sigma_ens", "p_ens", "gap", "mkt_home", "mkt_away", "p_mkt"]].to_csv(
        OUT / "model_gap.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["zscore", "lasso", "gap"])
    a = ap.parse_args()
    df = frame()
    print(f"{int(df['y'].notna().sum())} played games, seasons {df['season'].min()}-{df['season'].max()}\n")
    {"zscore": stage_zscore, "lasso": stage_lasso, "gap": stage_gap}[a.stage](df)


if __name__ == "__main__":
    main()
