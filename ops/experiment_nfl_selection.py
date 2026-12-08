"""NFL selection discipline: per-season scaling, lasso screening, model gap.

Pass 2, run to the design committed in docs/prereg_selection_pass2.md before
it ran. Pass 1's outputs stay in figures/nfl/selection; pass 2 writes to
figures/nfl/selection/pass2.

The NFL margin model's 12 features (rundown.V3_COLS), weekly walk-forward
over 2021-2025, the linear proxy's span in docs/baselines.md. Pass 1 fixed
the ridge at lam=LIN_LAM and half-life DECAY_HL with no recalibration; pass
2 tunes both on 2020 and chooses a recalibration scale on 2020 log loss.

  zscore  ridge on V3_COLS against ridge with each performance differential
          divided by its causal season SD. The deep ensemble is re-run on
          the scaled set only if the ridge's NLL gain has a CI above zero.
  lasso   refit survival at each season start and week 9, plus stability
          selection on week-block half-samples before each test season
  gap     ridge against the cached deep-ensemble walk-forward
          (data/nfl/wf_ensemble_margins.csv, sigma already scaled by
          RECAL_SCALE), bucketed by the two-model epistemic term, graded on
          outcomes, the de-vigged Vegas close 2021-2025, and the Kalshi asks
          the rundown logged before kickoff in 2026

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
from src.core.eval import (brier_score, binary_nll, reliability_diagram, reliability_bins,  # noqa: E402
                           expected_calibration_error, select_recal_scale)
from src.core.models import gaussian_nll  # noqa: E402
from src.core.season_scale import causal_season_scale  # noqa: E402
from src.core.selection import (LassoGaussian, survival_table, family_table, boot, gap_table,  # noqa: E402
                                stability_selection, on_grid_edge, two_model_mi)
from src.core.walkforward import walk_forward, evaluate, tune, season_decay_weights  # noqa: E402
from ops.backtest_nfl_ml import implied, decimal, paper as paper_vegas  # noqa: E402

TEST = (2021, 2022, 2023, 2024, 2025)
VAL = 2020
OUT = Path("figures/nfl/selection/pass2")
MARGINS = Path("data/nfl/wf_ensemble_margins.csv")
N0 = 48             # ~3 weeks of games: weight on the prior season's SD early on
EDGE = 0.04
CUTOFF = "2026-12-07"   # last game date in the 2026 samples, preregistered

# grids and their one-time extensions, as preregistered
LAM_GRID = [10.0, 30.0, 100.0, 300.0, 1000.0]
LAM_EXTEND = {"low": [1.0, 3.0], "high": [3000.0, 10000.0]}
HL_GRID = [1.0, 2.0, 4.0, np.inf]
HL_EXTEND = {"low": [0.1, 0.2, 0.5]}
RECAL_GRID = list(np.round(np.arange(0.700, 1.5001, 0.025), 3))
RECAL_EXTEND = {"low": list(np.round(np.arange(0.500, 0.6999, 0.025), 3)),
                "high": list(np.round(np.arange(1.525, 2.0001, 0.025), 3))}
ALPHA_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.5, 1.0, 2.0]
ALPHA_EXTEND = {"low": [1e-4, 3e-4], "high": [5.0, 10.0, 20.0]}
LASSO_HL = rd.DECAY_HL
EMBARGO_WEEKS = 1   # the NFL refits every week, so one week is one refit interval
N_BINS = 10
N_SUB = 100
PI_THR = 0.8

Z_COLS = ["kalman_diff", "pdiff_ewma_diff", "off_pass_diff", "off_rush_diff",
          "def_pass_diff", "def_rush_diff", "cpoe_diff"]
FAMILIES = {"kalman_diff": "team strength", "kalman_var": "team strength",
            "pdiff_ewma_diff": "point form",
            "off_pass_diff": "passing", "def_pass_diff": "passing", "cpoe_diff": "passing",
            "off_rush_diff": "rushing", "def_rush_diff": "rushing",
            "qb_fam_diff": "quarterback",
            "rest_diff": "context", "div_game": "context", "indoor": "context"}


def frame():
    df = rd.build_frame("data/nfl/games.csv", "data/nfl/team_game_stats.csv")
    scaled = causal_season_scale(df, Z_COLS, season_col="season", date_col="gameday", n0=N0)
    df = pd.concat([df, scaled], axis=1)
    # season-week key: the block for every bootstrap and half-sample
    df["wk"] = df["season"] * 100 + df["week"]
    return df


def zed(cols):
    scaled_cols = []
    for c in cols:
        if c in Z_COLS:
            scaled_cols.append(c + "_z")
        else:
            scaled_cols.append(c)
    return scaled_cols


def slug(label):
    return label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")


def extend_once(grid, pick, extensions):
    """The grid with one decade added on the side the pick sits on, or None
    when the pick is interior or that side has no extension."""
    edge = on_grid_edge(grid, pick)
    if edge is None or edge not in extensions:
        return None
    return sorted(grid + extensions[edge])


def tune_ridge(df, cols, label):
    """lam and half-life on 2020 margin NLL, each grid extended once if its
    pick sits on an end, as preregistered."""
    lam_grid = list(LAM_GRID)
    hl_grid = list(HL_GRID)
    best, table = tune(df, cols, VAL, lam_grid=lam_grid, half_life_grid=hl_grid)
    wider_lam = extend_once(lam_grid, best["lam"], LAM_EXTEND)
    wider_hl = extend_once(hl_grid, best["half_life_seasons"], HL_EXTEND)
    if wider_lam is not None or wider_hl is not None:
        if wider_lam is not None:
            lam_grid = wider_lam
        if wider_hl is not None:
            hl_grid = wider_hl
        best, table = tune(df, cols, VAL, lam_grid=lam_grid, half_life_grid=hl_grid)
    table.to_csv(OUT / f"tune_{slug(label)}.csv", index=False)
    lam_edge = on_grid_edge(lam_grid, best["lam"])
    # inf is the no-decay end of the half-life grid, a natural limit, not a cut-off
    hl_edge = on_grid_edge(hl_grid, best["half_life_seasons"])
    if best["half_life_seasons"] == np.inf:
        hl_edge = "no decay"
    return best, {"lam_edge": lam_edge, "hl_edge": hl_edge,
                  "lam_grid": str(lam_grid), "hl_grid": str(hl_grid)}


def fit_recal(val_pred, label):
    """Sigma scale chosen on 2020 log loss; extended once on an end pick."""
    val_pred = val_pred[val_pred["y"].notna()]
    won = (val_pred["y"].to_numpy() > 0).astype(int)
    mu = val_pred["mu"].to_numpy()
    sigma = val_pred["sigma"].to_numpy()
    grid = list(RECAL_GRID)
    scale, table = select_recal_scale(won, mu, sigma, grid)
    wider = extend_once(grid, scale, RECAL_EXTEND)
    if wider is not None:
        grid = wider
        scale, table = select_recal_scale(won, mu, sigma, grid)
    table.to_csv(OUT / f"recal_{slug(label)}.csv", index=False)
    return scale, on_grid_edge(grid, scale)


def calibration_report(won, p_home, label):
    """ECE/MCE in the hollance convention, plus the repo's decile gate with
    the thinnest qualifying decile's size and binomial SE."""
    bins = reliability_bins(p_home, won, N_BINS)
    ece, mce = expected_calibration_error(bins, len(p_home))
    fig, decile_rows = reliability_diagram(won, p_home, n_bins=N_BINS, label=label)
    fig.savefig(OUT / f"reliability_{slug(label)}.png", dpi=120)
    plt.close(fig)
    worst_dev = 0.0
    thinnest_n, thinnest_se = None, None
    for bin_index, midpoint, stated, empirical, n_games in decile_rows:
        # the repo's rule only reads deciles with enough games to judge
        if n_games < 50:
            continue
        worst_dev = max(worst_dev, abs(stated - empirical))
        if thinnest_n is None or n_games < thinnest_n:
            thinnest_n = n_games
            # SE of an observed win rate over n games, at the stated rate
            thinnest_se = float(np.sqrt(stated * (1.0 - stated) / n_games))
    return {"ece": ece, "mce": mce, "calib": worst_dev,
            "thinnest_decile_n": thinnest_n, "thinnest_decile_se": thinnest_se,
            "logloss": binary_nll(p_home, won)}


def grade(pr, label, recal, embargo_pr=None):
    """Margin NLL and RMSE, then Brier and calibration on the recalibrated
    win probability, over the played test games."""
    played = pr[pr["y"].notna() & pr["season"].isin(TEST)]
    margin_metrics = evaluate(played)
    p_home = norm.cdf(played["mu"].to_numpy() / (recal * played["sigma"].to_numpy()))
    won = (played["y"].to_numpy() > 0).astype(int)
    res = {"arm": label, "n": len(played), "recal": recal,
           "nll": margin_metrics["nll"], "rmse": margin_metrics["rmse"], "brier": brier_score(won, p_home),
           **calibration_report(won, p_home, label)}
    if embargo_pr is not None:
        embargo_played = embargo_pr[embargo_pr["y"].notna()]
        res["nll_embargo"] = evaluate(embargo_played)["nll"]
        res["embargo_pct"] = 100 * (res["nll_embargo"] - res["nll"]) / res["nll"]
    line = (f"{label:<30} n {res['n']}  recal {recal:.3f}  NLL {res['nll']:.4f}  RMSE {res['rmse']:.3f}  "
            f"Brier {res['brier']:.4f}  logloss {res['logloss']:.4f}  ECE {res['ece']:.4f}  MCE {res['mce']:.3f}  "
            f"worst decile {res['calib']:.3f} (thinnest n {res['thinnest_decile_n']}, "
            f"SE {res['thinnest_decile_se']:.3f})")
    if embargo_pr is not None:
        line += f"  embargo({EMBARGO_WEEKS}w) {res['embargo_pct']:+.3f}%"
    print(line)
    return res


def wf(df, cols, seasons=TEST, **kw):
    season_preds = []
    for s in seasons:
        season_preds.append(walk_forward(df, cols, s, **kw))
    return pd.concat(season_preds, ignore_index=True)


def fit_ridge(df, cols, label, seasons=TEST, embargo=False):
    """Tune on 2020, recalibrate on 2020, walk forward, grade 2021-2025."""
    best, edges = tune_ridge(df, cols, label)
    kw = dict(lam=best["lam"], half_life_seasons=best["half_life_seasons"])
    recal, recal_edge = fit_recal(walk_forward(df, cols, VAL, **kw), label)
    pr = wf(df, cols, seasons=seasons, **kw)
    embargo_pr = None
    if embargo:
        embargo_pr = wf(df, cols, embargo_steps=EMBARGO_WEEKS, **kw)
    print(f"{label:<30} lam {best['lam']:g} ({edges['lam_edge']}) hl {best['half_life_seasons']:g} "
          f"({edges['hl_edge']}) recal edge {recal_edge}")
    res = grade(pr, label, recal, embargo_pr)
    res.update(lam=best["lam"], half_life=best["half_life_seasons"], recal_edge=recal_edge, **edges)
    pr["p"] = norm.cdf(pr["mu"] / (recal * pr["sigma"]))
    return res, pr


def nll_gain(df, pred_a, pred_b):
    """Per-game margin NLL of a minus b over the played test games, with a
    week-block CI; positive means b assigned the outcome more density."""
    joined = pred_a.merge(pred_b, on="game_id", suffixes=("_a", "_b"))
    joined = joined[joined["y_a"].notna() & joined["season_a"].isin(TEST)]
    joined = joined.merge(df[["game_id", "wk"]], on="game_id")
    nll_a = gaussian_nll(joined["y_a"], joined["mu_a"], joined["sigma_a"])
    nll_b = gaussian_nll(joined["y_a"], joined["mu_b"], joined["sigma_b"])
    per_game_gain = np.asarray(nll_a, dtype=float) - np.asarray(nll_b, dtype=float)
    return boot(per_game_gain, joined["wk"].to_numpy())


def load_ensemble(df):
    """Cached ensemble walk-forward joined to current outcomes, with its own
    2020 recalibration on top of RECAL_SCALE (expected near 1)."""
    ens = pd.read_csv(MARGINS).drop(columns="y")
    ens = ens.merge(df[["game_id", "y"]], on="game_id")
    recal, recal_edge = fit_recal(ens[ens["season"] == VAL], "ensemble")
    print(f"ensemble (cached): extra recal on {VAL} {recal:.3f} ({recal_edge})")
    ens["p"] = norm.cdf(ens["mu"] / (recal * ens["sigma"]))
    return ens, recal


def stage_zscore(df):
    cols = rd.V3_COLS
    scaled_names = [c for c in cols if c in Z_COLS]
    print(f"V3_COLS ({len(cols)}); scaled: {scaled_names}\n")
    current, pred_current = fit_ridge(df, cols, "ridge current", embargo=True)
    scaled, pred_scaled = fit_ridge(df, zed(cols), "ridge season scaled", embargo=True)
    joined = pred_current[["game_id", "season", "week", "y", "mu", "sigma", "p"]].merge(
        pred_scaled[["game_id", "mu", "sigma", "p"]], on="game_id", suffixes=("_current", "_scaled"))
    joined.to_csv(OUT / "zscore_preds.csv", index=False)
    gain, lo, hi = nll_gain(df, pred_current, pred_scaled)
    print(f"\nridge NLL gain per game, scaled over current: {gain:+.5f} [{lo:+.5f}, {hi:+.5f}] "
          f"(95% CI, weeks resampled)")
    # pass 2 gate: the gain has to clear zero, not just the point estimate
    beats_current = bool(lo > 0)
    gate = beats_current and scaled["calib"] < 0.10 and scaled["embargo_pct"] <= 2.0
    print(f"gain CI above 0 {beats_current}; worst decile {scaled['calib']:.3f}; "
          f"embargo {scaled['embargo_pct']:+.3f}% -> GATE {'PASS' if gate else 'FAIL'}")
    print(f"ECE scaled - current: {scaled['ece'] - current['ece']:+.4f}")
    rows = [dict(current, nll_gain=0.0, gain_ci_lo=np.nan, gain_ci_hi=np.nan, gate=np.nan),
            dict(scaled, nll_gain=gain, gain_ci_lo=lo, gain_ci_hi=hi, gate=gate)]
    if lo > 0:
        from src.core.ensemble import DeepEnsemble

        def factory():
            return DeepEnsemble(n_members=5, hidden=16, weight_decay=1e-2, epochs=200, seed=0)
        print("\nridge gain CI is above zero: re-running the deep ensemble on the scaled set")
        ens_scaled = wf(df, zed(cols), half_life_seasons=rd.DECAY_HL, model_factory=factory)
        ens_scaled["sigma"] = rd.RECAL_SCALE * ens_scaled["sigma"]
        ens_current, ens_recal = load_ensemble(df)
        rows.append(grade(ens_current, "ensemble current (cached)", ens_recal))
        rows.append(grade(ens_scaled, "ensemble season scaled", ens_recal))
        gain_e, lo_e, hi_e = nll_gain(df, ens_current, ens_scaled)
        print(f"ensemble NLL gain, scaled over current: {gain_e:+.5f} [{lo_e:+.5f}, {hi_e:+.5f}]")
    else:
        print("ridge gain CI includes zero: ensemble re-run not triggered (preregistered rule)")
    pd.DataFrame(rows).to_csv(OUT / "zscore.csv", index=False)


def pick_alpha(df, cols, label):
    """Lasso alpha on 2020 margin NLL, grid extended once on an end pick."""
    def run_grid(grid):
        rows = []
        for alpha in grid:
            def factory(a=alpha):
                return LassoGaussian(a)
            val_pred = walk_forward(df, cols, VAL, half_life_seasons=LASSO_HL, model_factory=factory)
            rows.append({"alpha": alpha, "nll": evaluate(val_pred)["nll"]})
        table = pd.DataFrame(rows)
        best_row = table.loc[table["nll"].idxmin()]
        return float(best_row["alpha"]), table

    grid = list(ALPHA_GRID)
    alpha, table = run_grid(grid)
    wider = extend_once(grid, alpha, ALPHA_EXTEND)
    if wider is not None:
        grid = wider
        alpha, table = run_grid(grid)
    table.to_csv(OUT / f"alpha_{label}.csv", index=False)
    return alpha, on_grid_edge(grid, alpha)


def stage_lasso(df):
    played = df[df["y"].notna()]
    folds = []
    for s in TEST:
        for w in (1, 9):
            folds.append((s, w))
    sets = {"raw": list(rd.V3_COLS), "Z": zed(rd.V3_COLS)}
    family_rows = []
    stability_rows = []
    for name, cols in sets.items():
        base_names = [c[:-2] if c.endswith("_z") else c for c in cols]
        alpha0, alpha_edge = pick_alpha(df, cols, name)
        print(f"\n[{name}] {len(cols)} features, {len(folds)} refits, alpha chosen on {VAL}: "
              f"{alpha0:g} (edge: {alpha_edge})")

        # refit survival at half, one and two times the chosen alpha
        for mult in (0.5, 1.0, 2.0):
            alpha = alpha0 * mult
            coef_rows = []
            for s, w in folds:
                before_season = played["season"] < s
                earlier_this_season = (played["season"] == s) & (played["week"] < w)
                train = played[before_season | earlier_this_season]
                weights = season_decay_weights(train["season"].to_numpy(), s, LASSO_HL)
                model = LassoGaussian(alpha).fit(train[cols].to_numpy(), train["y"].to_numpy(),
                                                 sample_weight=weights)
                coef_rows.append(model.coef_)
            C = np.array(coef_rows)
            coef_frame = pd.DataFrame(C, columns=base_names)
            coef_frame.insert(0, "fold_week", [w for _, w in folds])
            coef_frame.insert(0, "fold_season", [s for s, _ in folds])
            coef_frame.to_csv(OUT / f"lasso_coefs_{name}_x{mult}.csv", index=False)
            surv = survival_table(C, base_names, FAMILIES)
            fam = family_table(C, base_names, FAMILIES)
            n_every = int((surv["kept_share"] == 1).sum())
            n_never = int((surv["kept_share"] == 0).sum())
            print(f"  x{mult}: alpha {alpha:g}, survive every refit {n_every}, never {n_never}")
            if mult == 1.0:
                print(surv.round(3).to_string(index=False))
                print(fam.round(3).to_string(index=False))
            surv.assign(set=name, alpha=alpha).to_csv(OUT / f"lasso_survival_{name}_x{mult}.csv", index=False)
            family_rows.append(fam.assign(set=name, alpha=alpha))

        # stability selection on everything played before each test season
        draw_frames = []
        for s in TEST:
            train = played[played["season"] < s]
            weights = season_decay_weights(train["season"].to_numpy(), s, LASSO_HL)
            result = stability_selection(train[cols].to_numpy(), train["y"].to_numpy(), train["wk"].to_numpy(),
                                         alpha0, sample_weight=weights, n_sub=N_SUB, pi_thr=PI_THR, seed=0)
            n_stable = int(result["stable"].sum())
            print(f"  stability before {s}: {result['n_blocks']} weeks, q {result['q']:.2f} of {len(cols)}, "
                  f"stable at {PI_THR}: {n_stable}, bound on false selections {result['bound']:.2f}")
            for j, feature in enumerate(base_names):
                stability_rows.append({"set": name, "season": s, "alpha": alpha0, "feature": feature,
                                       "family": FAMILIES.get(feature, "other"), "pi": result["pi"][j],
                                       "q": result["q"], "bound": result["bound"]})
            draws = pd.DataFrame(result["selected"].astype(int), columns=base_names)
            draws.insert(0, "draw", range(N_SUB))
            draws.insert(0, "season", s)
            draw_frames.append(draws)
        pd.concat(draw_frames).to_csv(OUT / f"stability_draws_{name}.csv", index=False)
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(OUT / "stability.csv", index=False)
    wide = stability.pivot_table(index=["set", "feature"], columns="season", values="pi").round(2)
    print("\nselection probability by season:")
    print(wide.to_string())
    pd.concat(family_rows).to_csv(OUT / "lasso_families.csv", index=False)


def paper_kalshi(sub, p_col, thr=EDGE, stake=15.0):
    """Flat-stake paper trades at the logged asks, edge after Kalshi fees."""
    returns = []
    for r in sub.itertuples():
        p = getattr(r, p_col)
        edge_home = p - r.mkt_home - rd.kalshi_fee(r.mkt_home)
        edge_away = (1 - p) - r.mkt_away - rd.kalshi_fee(r.mkt_away)
        if edge_home >= thr:
            won, ask = r.won == 1, r.mkt_home
        elif edge_away >= thr:
            won, ask = r.won == 0, r.mkt_away
        else:
            continue
        cost = ask + rd.kalshi_fee(ask)
        if won:
            returns.append(stake / cost - stake)
        else:
            returns.append(-stake)
    if not returns:
        return 0, float("nan")
    return len(returns), 100 * sum(returns) / (len(returns) * stake)


def paper_vegas_roi(sub, p_col):
    with_p = sub.assign(p_home=sub[p_col])
    result = paper_vegas(with_p, EDGE)
    # paper() returns (bets, ..., ..., roi %, ...); keep the count and the ROI
    return result[0], result[3]


def roi_by_fifth(games, paper_fn):
    games = games.assign(fifth=pd.qcut(games["mi"].rank(method="first"), 5, labels=False))
    rows = []
    for q in list(range(5)) + ["all"]:
        if q == "all":
            sub = games
        else:
            sub = games[games["fifth"] == q]
        bets_ens, roi_ens = paper_fn(sub, "p_ens")
        bets_lin, roi_lin = paper_fn(sub, "p_lin")
        rows.append({"bucket": q, "bets_ens": bets_ens, "roi_ens": roi_ens,
                     "bets_lin": bets_lin, "roi_lin": roi_lin})
    return pd.DataFrame(rows)


def stage_gap(df):
    last_season = int(df["season"].max())
    seasons = TEST + (last_season,)
    _, lin = fit_ridge(df, rd.V3_COLS, "ridge current", seasons=seasons)
    ens, _ = load_ensemble(df)
    j = lin[["game_id", "season", "week", "home_team", "away_team", "y", "mu", "sigma", "p"]].merge(
        ens[["game_id", "mu", "sigma", "p"]], on="game_id", suffixes=("_lin", "_ens"))
    j = j[j["y"].notna()].merge(df[["game_id", "wk", "gameday"]], on="game_id")
    # freeze the 2026 sample at the preregistered date
    j = j[pd.to_datetime(j["gameday"]) <= pd.Timestamp(CUTOFF)]
    j["gap"] = j["p_ens"] - j["p_lin"]
    j["mi"] = two_model_mi(j["p_ens"], j["p_lin"])
    j["won"] = (j["y"] > 0).astype(float)

    games = pd.read_csv("data/nfl/games.csv", low_memory=False)[["game_id", "away_moneyline", "home_moneyline"]]
    h = j[j["season"].isin(TEST)].merge(games, on="game_id").dropna(subset=["away_moneyline", "home_moneyline"])
    implied_home = h["home_moneyline"].map(implied)
    implied_away = h["away_moneyline"].map(implied)
    # implied probabilities sum to more than 1 (the vig); normalizing removes it
    h["p_vegas"] = implied_home / (implied_home + implied_away)
    h["mkt_home"] = h["p_vegas"]
    h["dec_home"] = h["home_moneyline"].map(decimal)
    h["dec_away"] = h["away_moneyline"].map(decimal)
    print(f"\n2021-2025 with a Vegas close ({len(h)} games), fifths of the two-model epistemic term (nats); "
          f"brier_diff = Brier(ridge) - Brier(ensemble), + favors the ensemble")
    t_vegas = gap_table(h["p_ens"], h["p_lin"], h["won"], h["wk"], p_mkt=h["p_vegas"],
                        labels=("ens", "lin"), by="mi")
    print(t_vegas.round(4).to_string(index=False))
    roi_vegas = roi_by_fifth(h, paper_vegas_roi)
    print(f"\nPaper trades vs the Vegas close, edge >= {EDGE:.0%}, by fifth:")
    print(roi_vegas.round(1).to_string(index=False))
    t_vegas.merge(roi_vegas, on="bucket").assign(span="2021-2025 Vegas").to_csv(OUT / "gap_vegas.csv", index=False)

    log = pd.read_csv("data/nfl/rundown_log.csv", low_memory=False)
    log = log.dropna(subset=["mkt_home", "mkt_away"])
    run_time = pd.to_datetime(log["run_ts"], utc=True)
    kickoff = pd.to_datetime(log["kick_iso"], utc=True, errors="coerce")
    log = log[run_time < kickoff]
    log = log.sort_values("run_ts").drop_duplicates("game_id", keep="last")
    k = j[j["season"] == last_season].copy()
    game_date = pd.to_datetime(k["gameday"]).dt.strftime("%Y-%m-%d")
    k["lid"] = game_date + "_" + k["away_team"] + "_" + k["home_team"]
    k = k.merge(log[["game_id", "mkt_home", "mkt_away"]].rename(columns={"game_id": "lid"}), on="lid")
    k["p_mkt"] = k["mkt_home"] / (k["mkt_home"] + k["mkt_away"])
    print(f"\n{last_season} at the logged pre-kickoff Kalshi asks ({len(k)} games):")
    t_kalshi = gap_table(k["p_ens"], k["p_lin"], k["won"], k["wk"], p_mkt=k["p_mkt"],
                         labels=("ens", "lin"), by="mi")
    print(t_kalshi.round(4).to_string(index=False))
    roi_kalshi = roi_by_fifth(k, paper_kalshi)
    print(f"\nPaper trades at the logged asks, edge >= {EDGE:.0%} after fees, by fifth:")
    print(roi_kalshi.round(1).to_string(index=False))
    t_kalshi.merge(roi_kalshi, on="bucket").assign(span=f"{last_season} Kalshi").to_csv(
        OUT / "gap_kalshi.csv", index=False)

    # calibration of both models on the same Vegas games, for P11
    won_h = h["won"].astype(int).to_numpy()
    for name in ("lin", "ens"):
        bins = reliability_bins(h[f"p_{name}"].to_numpy(), won_h, N_BINS)
        ece, mce = expected_calibration_error(bins, len(h))
        print(f"ECE on the {len(h)} Vegas games, {name}: {ece:.4f} (MCE {mce:.3f})")

    per_game = j.merge(k[["game_id", "mkt_home", "mkt_away", "p_mkt"]], on="game_id", how="left")
    per_game[["game_id", "season", "week", "home_team", "away_team", "y", "won", "mu_lin", "sigma_lin", "p_lin",
              "mu_ens", "sigma_ens", "p_ens", "gap", "mi", "mkt_home", "mkt_away", "p_mkt"]].to_csv(
        OUT / "model_gap.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["zscore", "lasso", "gap"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = frame()
    print(f"{int(df['y'].notna().sum())} played games, seasons {df['season'].min()}-{df['season'].max()}\n")
    stages = {"zscore": stage_zscore, "lasso": stage_lasso, "gap": stage_gap}
    stages[args.stage](df)


if __name__ == "__main__":
    main()
