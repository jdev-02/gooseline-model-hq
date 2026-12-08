"""MLB selection discipline: per-season scaling, lasso screening, model gap.

Pass 2, run to the design committed in docs/prereg_selection_pass2.md before
it ran. Pass 1's outputs stay in figures/mlb/selection; pass 2 writes to
figures/mlb/selection/pass2.

Same frame and frozen Kalman as ops/experiment_skill_feats.py: tune lam and
half-life on 2022, choose the recalibration scale on 2022 log loss, walk
forward 2023-2025 with refits every 7 days. run_phase0 is not used: it
rewrites the live config.

  zscore  the live feature set (data/mlb/model_config.json) against the same
          set with each performance differential divided by its causal
          season SD (src/core/season_scale.py), with the gate in the prereg
  lasso   refit survival over 28-day blocks of 2023-2025, plus stability
          selection on week-block half-samples before each test season
  gap     Tier A (live set minus the pitcher block) against the full live
          set, bucketed by the two-model epistemic term, graded on outcomes
          and on Kalshi's 2026 pre-game asks

  uv run python ops/experiment_mlb_selection.py zscore|lasso|gap
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.eval import (brier_score, binary_nll, reliability_diagram, reliability_bins,  # noqa: E402
                           expected_calibration_error, select_recal_scale)
from src.core.kalman import TeamKalman  # noqa: E402
from src.core.kalshi import kalshi_fee  # noqa: E402
from src.core.models import gaussian_nll  # noqa: E402
from src.core.season_scale import causal_season_scale  # noqa: E402
from src.core.selection import (LassoGaussian, survival_table, family_table, boot, gap_table,  # noqa: E402
                                stability_selection, on_grid_edge, two_model_mi)
from src.core.walkforward import walk_forward, evaluate, tune, season_decay_weights  # noqa: E402
from src.mlb.baselines import HomeAlwaysBaseline, EloLiteBaseline, p_home_from_dist  # noqa: E402
from src.mlb.compile import load_games, load_team_game_stats, load_pitcher_game_stats, DATA  # noqa: E402
from src.mlb.features import build_features, MLB_FEATURE_COLS, SKILL_COLS, PITCHER_COLS  # noqa: E402
from src.mlb.park import build_park_factors, park_lookup  # noqa: E402

VAL, TEST = 2022, (2023, 2024, 2025)
WF = dict(step_col="day_index", refit_every=7, min_train=2000)
OUT = Path("figures/mlb/selection/pass2")
N0 = 500            # ~3 weeks of games: weight on the prior season's SD early on
EDGE = 0.04         # paper-trade threshold after fees, gap stage
CUTOFF = "2026-12-07"   # last game date in the 2026 samples, preregistered

# grids and their one-time extensions, as preregistered
LAM_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]
LAM_EXTEND = {"low": [0.1, 0.3], "high": [300.0, 1000.0]}
HL_GRID = [2.0, 4.0, 8.0, np.inf]
HL_EXTEND = {"low": [0.2, 0.5, 1.0]}
RECAL_GRID = list(np.round(np.arange(0.700, 1.5001, 0.025), 3))
RECAL_EXTEND = {"low": list(np.round(np.arange(0.500, 0.6999, 0.025), 3)),
                "high": list(np.round(np.arange(1.525, 2.0001, 0.025), 3))}
ALPHA_GRID = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2]
ALPHA_EXTEND = {"low": [1e-5, 2e-5, 5e-5], "high": [0.1, 0.2, 0.5]}
LASSO_HL = 4.0
EMBARGO_DAYS = 7    # one refit interval, so the embargo removes a full refit's worth of games
N_BINS = 10
N_SUB = 100
PI_THR = 0.8

# performance differentials whose spread drifts with the run environment
Z_COLS = ["kalman_diff", "rd_ewma_diff", "rd_slope_diff", "pressure_diff", "lob_rate_diff",
          "late_inning_diff", "sp_fip_diff", "sp_command_diff", "sp_command_consistency_diff",
          "bp_fip_diff", "bp_workload_diff"] + SKILL_COLS
FAMILIES = {
    "kalman_diff": "team strength", "kalman_var": "team strength",
    "rd_ewma_diff": "run form", "rd_slope_diff": "run form", "late_inning_diff": "run form",
    "pressure_diff": "run form", "lob_rate_diff": "run form",
    "iso_diff": "contact and plate discipline", "off_k_diff": "contact and plate discipline",
    "sp_fip_diff": "rotation", "sp_command_diff": "rotation",
    "sp_command_consistency_diff": "rotation", "sp_rest_diff": "rotation", "sp_short_il_diff": "rotation",
    "bp_fip_diff": "bullpen", "bp_workload_diff": "bullpen",
    "pit_k_diff": "pitching skill",
    "log_park_factor": "context", "day_night": "context", "rest_diff": "context", "div_game": "context",
}


def frame():
    games = load_games(keep_unplayed=True, first_season=2015)
    park = build_park_factors(games)
    df = build_features(games, load_team_game_stats(), load_pitcher_game_stats(), park_lookup(park))
    kalman_params = json.loads((DATA / "kalman_params.json").read_text())
    df = TeamKalman(**kalman_params).run(df)
    scaled = causal_season_scale(df, Z_COLS, season_col="season", date_col="gameday", n0=N0)
    df = pd.concat([df, scaled], axis=1)
    # season-week key: the block for every bootstrap and half-sample
    iso_week = pd.to_datetime(df["gameday"]).dt.isocalendar().week.astype(int)
    df["wk"] = df["season"] * 100 + iso_week
    return df


def live_cols():
    return json.loads((DATA / "model_config.json").read_text())["feature_cols"]


def zed(cols):
    scaled_cols = []
    for c in cols:
        if c in Z_COLS:
            scaled_cols.append(c + "_z")
        else:
            scaled_cols.append(c)
    return scaled_cols


def slug(label):
    return label.lower().replace(" ", "_").replace("(", "").replace(")", "")


def extend_once(grid, pick, extensions):
    """The grid with one decade added on the side the pick sits on, or None
    when the pick is interior or that side has no extension."""
    edge = on_grid_edge(grid, pick)
    if edge is None or edge not in extensions:
        return None
    return sorted(grid + extensions[edge])


def tune_ridge(df, cols, label):
    """lam and half-life on 2022 margin NLL, each grid extended once if its
    pick sits on an end, as preregistered."""
    lam_grid = list(LAM_GRID)
    hl_grid = list(HL_GRID)
    best, table = tune(df, cols, VAL, lam_grid=lam_grid, half_life_grid=hl_grid, **WF)
    wider_lam = extend_once(lam_grid, best["lam"], LAM_EXTEND)
    wider_hl = extend_once(hl_grid, best["half_life_seasons"], HL_EXTEND)
    if wider_lam is not None or wider_hl is not None:
        if wider_lam is not None:
            lam_grid = wider_lam
        if wider_hl is not None:
            hl_grid = wider_hl
        best, table = tune(df, cols, VAL, lam_grid=lam_grid, half_life_grid=hl_grid, **WF)
    table.to_csv(OUT / f"tune_{slug(label)}.csv", index=False)
    lam_edge = on_grid_edge(lam_grid, best["lam"])
    # inf is the no-decay end of the half-life grid, a natural limit, not a cut-off
    hl_edge = on_grid_edge(hl_grid, best["half_life_seasons"])
    if best["half_life_seasons"] == np.inf:
        hl_edge = "no decay"
    return best, {"lam_edge": lam_edge, "hl_edge": hl_edge,
                  "lam_grid": str(lam_grid), "hl_grid": str(hl_grid)}


def fit_recal(val_pred, label):
    """Sigma scale chosen on 2022 log loss; extended once on an end pick."""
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


def fit_arm(df, cols, label, seasons=TEST, embargo=False):
    """Tune, recalibrate on 2022, walk forward, grade 2023-2025."""
    best, edges = tune_ridge(df, cols, label)
    kw = dict(lam=best["lam"], half_life_seasons=best["half_life_seasons"])
    val_pred = walk_forward(df, cols, VAL, **WF, **kw)
    recal, recal_edge = fit_recal(val_pred, label)
    season_preds = []
    for s in seasons:
        season_preds.append(walk_forward(df, cols, s, **WF, **kw))
    pr = pd.concat(season_preds, ignore_index=True)
    pr["p"] = p_home_from_dist(pr["mu"].to_numpy(), pr["sigma"].to_numpy(), recal)
    played = pr[pr["season"].isin(TEST) & pr["y"].notna()]
    margin_metrics = evaluate(played)
    won = (played["y"].to_numpy() > 0).astype(int)
    p_home = played["p"].to_numpy()
    res = {"arm": label, "lam": best["lam"], "half_life": best["half_life_seasons"], "recal": recal,
           "recal_edge": recal_edge, **edges,
           "nll": margin_metrics["nll"], "rmse": margin_metrics["rmse"], "brier": brier_score(won, p_home),
           **calibration_report(won, p_home, label)}
    if embargo:
        embargo_preds = []
        for s in TEST:
            embargo_preds.append(walk_forward(df, cols, s, embargo_steps=EMBARGO_DAYS, **WF, **kw))
        pe = pd.concat(embargo_preds, ignore_index=True)
        res["nll_embargo"] = evaluate(pe[pe["y"].notna()])["nll"]
        res["embargo_pct"] = 100 * (res["nll_embargo"] - res["nll"]) / res["nll"]
    line = (f"{label:<34} lam {best['lam']:g} ({edges['lam_edge']}) hl {best['half_life_seasons']:g} "
            f"({edges['hl_edge']}) recal {recal:.3f} ({recal_edge})\n"
            f"{'':<34} NLL {res['nll']:.4f}  RMSE {res['rmse']:.3f}  Brier {res['brier']:.4f}  "
            f"logloss {res['logloss']:.4f}  ECE {res['ece']:.4f}  MCE {res['mce']:.3f}  "
            f"worst decile {res['calib']:.3f} (thinnest n {res['thinnest_decile_n']}, "
            f"SE {res['thinnest_decile_se']:.3f})")
    if embargo:
        line += f"  embargo({EMBARGO_DAYS}d) {res['embargo_pct']:+.3f}%"
    print(line)
    return res, pr


def baselines(df):
    played = df[df["y"].notna()]
    out = {}
    home_rows, elo_rows = [], []
    for s in TEST:
        train = played[played["season"] < s]
        test = played[played["season"] == s]
        home_model = HomeAlwaysBaseline().fit(train)
        mu, sigma = home_model.predict_dist(test)
        home_rows.append(test[["game_id", "season", "y"]].assign(
            mu=mu, sigma=sigma, p=home_model.predict_proba_home(test)))
        elo = EloLiteBaseline().fit(train)
        # Elo gaps are built through season s and the last len(test) are this season's games
        gaps = elo.gaps_for(played[played["season"] <= s])[-len(test):]
        mu, sigma = elo.predict_dist_from_gaps(gaps)
        elo_rows.append(test[["game_id", "season", "y"]].assign(
            mu=mu, sigma=sigma, p=elo.predict_proba_from_gaps(gaps)))
    for name, rows in (("home_always", home_rows), ("elo_lite", elo_rows)):
        pr = pd.concat(rows)
        won = (pr["y"] > 0).astype(float)
        out[name] = {"nll": evaluate(pr)["nll"], "brier": brier_score(won, pr["p"])}
        print(f"{name:<34} NLL {out[name]['nll']:.4f}  Brier {out[name]['brier']:.4f}")
    return out


def stage_zscore(df):
    cols = live_cols()
    scaled_names = [c for c in cols if c in Z_COLS]
    print(f"live set: {len(cols)} columns; scaled: {scaled_names}\n")
    base = baselines(df)
    current, pred_current = fit_arm(df, cols, "current (live set)", embargo=True)
    scaled, pred_scaled = fit_arm(df, zed(cols), "season scaled", embargo=True)

    keep = ["game_id", "season", "y", "mu", "sigma", "p"]
    joined = pred_current[keep].merge(pred_scaled[["game_id", "mu", "sigma", "p"]],
                                      on="game_id", suffixes=("_current", "_scaled"))
    joined.to_csv(OUT / "zscore_preds.csv", index=False)
    played = joined[joined["y"].notna() & joined["season"].isin(TEST)]
    played = played.merge(df[["game_id", "wk"]], on="game_id")
    nll_current = gaussian_nll(played["y"], played["mu_current"], played["sigma_current"])
    nll_scaled = gaussian_nll(played["y"], played["mu_scaled"], played["sigma_scaled"])
    # positive gain means the scaled arm assigned the outcome more density
    per_game_gain = np.asarray(nll_current, dtype=float) - np.asarray(nll_scaled, dtype=float)
    gain, lo, hi = boot(per_game_gain, played["wk"].to_numpy())
    print(f"\nNLL gain per game, scaled over current: {gain:+.5f} [{lo:+.5f}, {hi:+.5f}] "
          f"(95% CI, {played['wk'].nunique()} weeks resampled)")

    nll_floor = min(base["home_always"]["nll"], base["elo_lite"]["nll"])
    brier_floor = min(base["home_always"]["brier"], base["elo_lite"]["brier"])
    rows = []
    for r in (current, scaled):
        r["beats_baselines"] = bool(r["nll"] < nll_floor and r["brier"] < brier_floor)
        r["calib_ok"] = bool(r["calib"] < 0.10)
        r["embargo_ok"] = bool(r["embargo_pct"] <= 2.0)
        rows.append(r)
    # pass 2 gate: the gain has to clear zero, not just the point estimate
    beats_current = bool(lo > 0)
    gate = scaled["beats_baselines"] and scaled["calib_ok"] and scaled["embargo_ok"] and beats_current
    print(f"scaled: baselines {scaled['beats_baselines']}, calib {scaled['calib_ok']}, "
          f"embargo {scaled['embargo_pct']:+.3f}% ({scaled['embargo_ok']}), gain CI above 0 {beats_current} "
          f"-> GATE {'PASS' if gate else 'FAIL'}")
    print(f"ECE scaled - current: {scaled['ece'] - current['ece']:+.4f}")
    table = pd.DataFrame(rows)
    table["nll_gain_vs_current"] = [0.0, gain]
    table["gain_ci_lo"] = [np.nan, lo]
    table["gain_ci_hi"] = [np.nan, hi]
    table["gate"] = [np.nan, gate]
    table.to_csv(OUT / "zscore.csv", index=False)
    base_rows = []
    for name, metrics in base.items():
        base_rows.append({"model": name, **metrics})
    pd.DataFrame(base_rows).to_csv(OUT / "baselines.csv", index=False)


def pick_alpha(df, cols, label):
    """Lasso alpha on 2022 margin NLL, grid extended once on an end pick."""
    def run_grid(grid):
        rows = []
        for alpha in grid:
            def factory(a=alpha):
                return LassoGaussian(a)
            val_pred = walk_forward(df, cols, VAL, half_life_seasons=LASSO_HL, model_factory=factory, **WF)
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


def fold_starts(played):
    starts = []
    for s in TEST:
        days = played.loc[played["season"] == s, "gameday"]
        t = days.min()
        while t <= days.max():
            starts.append((s, t))
            t += pd.Timedelta(days=28)
    return starts


def stage_lasso(df):
    played = df[df["y"].notna()].copy()
    played["gameday"] = pd.to_datetime(played["gameday"])
    folds = fold_starts(played)
    all_cols = MLB_FEATURE_COLS + SKILL_COLS
    sets = {"raw": all_cols, "Z": zed(all_cols)}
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
            for s, start in folds:
                train = played[played["gameday"] < start]
                weights = season_decay_weights(train["season"].to_numpy(), s, LASSO_HL)
                model = LassoGaussian(alpha).fit(train[cols].to_numpy(), train["y"].to_numpy(),
                                                 sample_weight=weights)
                coef_rows.append(model.coef_)
            C = np.array(coef_rows)
            coef_frame = pd.DataFrame(C, columns=base_names)
            coef_frame.insert(0, "fold_start", [str(start.date()) for _, start in folds])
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
            first_day = played.loc[played["season"] == s, "gameday"].min()
            train = played[played["gameday"] < first_day]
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


def paper(sub, p_col, thr=EDGE, stake=15.0):
    """Flat-stake paper trades at the logged asks, edge after Kalshi fees."""
    returns = []
    for r in sub.itertuples():
        p = getattr(r, p_col)
        edge_home = p - r.mkt_home - kalshi_fee(r.mkt_home)
        edge_away = (1 - p) - r.mkt_away - kalshi_fee(r.mkt_away)
        if edge_home >= thr:
            won, ask = r.won == 1, r.mkt_home
        elif edge_away >= thr:
            won, ask = r.won == 0, r.mkt_away
        else:
            continue
        cost = ask + kalshi_fee(ask)
        if won:
            returns.append(stake / cost - stake)
        else:
            returns.append(-stake)
    if not returns:
        return 0, float("nan")
    return len(returns), 100 * sum(returns) / (len(returns) * stake)


def kalshi_pregame():
    """Last logged run per game whose run time is before first pitch."""
    log = pd.read_csv(DATA / "narrative" / "log.csv", low_memory=False)
    log = log.dropna(subset=["mkt_home", "mkt_away"])
    starts = load_games(keep_unplayed=True, first_season=2026)[["game_id", "game_datetime_utc"]]
    starts = starts.rename(columns={"game_id": "game_pk"})
    # the schedule stores ids as text and the log as integers
    starts["game_pk"] = pd.to_numeric(starts["game_pk"], errors="coerce")
    log["game_pk"] = pd.to_numeric(log["game_pk"], errors="coerce")
    log = log.merge(starts, on="game_pk", how="left")
    run_time = pd.to_datetime(log["run_ts"], utc=True, errors="coerce")
    first_pitch = pd.to_datetime(log["game_datetime_utc"], utc=True, errors="coerce")
    last_any = log.sort_values("run_ts").drop_duplicates("game_pk", keep="last")
    pregame = log[run_time < first_pitch]
    last_pregame = pregame.sort_values("run_ts").drop_duplicates("game_pk", keep="last")
    print(f"Kalshi log: {len(last_any)} games with a price, {len(last_pregame)} with a pre-game price")
    return last_pregame[["game_pk", "mkt_home", "mkt_away"]]


def stage_gap(df):
    cols = live_cols()
    tier_a = [c for c in cols if c not in PITCHER_COLS]
    print(f"full: {len(cols)} cols; Tier A (no pitcher block): {len(tier_a)} cols\n")
    seasons = TEST + (2026,)
    _, pred_full = fit_arm(df, cols, "full (live set)", seasons=seasons)
    _, pred_tier = fit_arm(df, tier_a, "Tier A (live set minus pitchers)", seasons=seasons)
    j = pred_full.merge(pred_tier[["game_id", "mu", "sigma", "p"]], on="game_id", suffixes=("_full", "_tierA"))
    j = j[j["y"].notna()].merge(df[["game_id", "gameday", "wk"]], on="game_id")
    # freeze the 2026 sample at the preregistered date
    j = j[pd.to_datetime(j["gameday"]) <= pd.Timestamp(CUTOFF)]
    j["won"] = (j["y"] > 0).astype(float)
    j["gap"] = j["p_full"] - j["p_tierA"]
    j["game_pk"] = pd.to_numeric(j["game_id"], errors="coerce")
    j = j.merge(kalshi_pregame(), on="game_pk", how="left")
    # asks sum to more than 1 (the vig); normalizing gives the market's probability
    j["p_mkt"] = j["mkt_home"] / (j["mkt_home"] + j["mkt_away"])
    j["mi"] = two_model_mi(j["p_full"], j["p_tierA"])
    j[["game_id", "season", "gameday", "home_team", "away_team", "y", "won", "mu_full", "sigma_full", "p_full",
       "mu_tierA", "sigma_tierA", "p_tierA", "gap", "mi", "mkt_home", "mkt_away", "p_mkt"]].to_csv(
        OUT / "tier_gap.csv", index=False)

    hist = j[j["season"].isin(TEST)]
    print(f"\nOutcomes 2023-2025 ({len(hist)} games), fifths of the two-model epistemic term (nats); "
          f"brier_diff = Brier(Tier A) - Brier(full), + favors full")
    t_hist = gap_table(hist["p_full"], hist["p_tierA"], hist["won"], hist["wk"], labels=("full", "tierA"), by="mi")
    print(t_hist.round(4).to_string(index=False))
    t_hist.assign(span="2023-2025").to_csv(OUT / "gap_outcomes.csv", index=False)

    k = j[(j["season"] == 2026) & j["p_mkt"].notna()].copy()
    print(f"\n2026 with a pre-game Kalshi ask ({len(k)} games):")
    t_k = gap_table(k["p_full"], k["p_tierA"], k["won"], k["wk"], p_mkt=k["p_mkt"],
                    labels=("full", "tierA"), by="mi")
    print(t_k.round(4).to_string(index=False))
    k["fifth"] = pd.qcut(k["mi"].rank(method="first"), 5, labels=False)
    roi_rows = []
    for q in list(range(5)) + ["all"]:
        if q == "all":
            sub = k
        else:
            sub = k[k["fifth"] == q]
        bets_full, roi_full = paper(sub, "p_full")
        bets_tier, roi_tier = paper(sub, "p_tierA")
        roi_rows.append({"bucket": q, "bets_full": bets_full, "roi_full": roi_full,
                         "bets_tierA": bets_tier, "roi_tierA": roi_tier})
    roi = pd.DataFrame(roi_rows)
    print(f"\nPaper trades at the pre-game asks, edge >= {EDGE:.0%} after fees, by fifth:")
    print(roi.round(1).to_string(index=False))
    t_k.merge(roi, on="bucket").assign(span="2026 Kalshi").to_csv(OUT / "gap_kalshi_2026.csv", index=False)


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
