"""MLB selection discipline: season Z-scores, lasso survival, Tier A gap.

Ported from the World Series video's method (season Z-scores, an L1
screen), graded on this repo's harness, not the video's rank check. Same
frame and frozen Kalman as ops/experiment_skill_feats.py; tune lam and
half-life on 2022, recal scale on 2022, walk forward 2023-2025 with weekly
refits. run_phase0 is not used: it rewrites the live config.

  zscore  the live feature set (data/mlb/model_config.json) vs the same set
          with each performance differential divided by its causal season
          SD (src/core/season_scale.py). Gate: beat home_always and
          elo_lite on NLL and Brier, every decile with n >= 50 within 0.10,
          embargo NLL within 2%, and beat the live set on NLL and Brier.
  lasso   L1 refit at the start of every 28-day block 2023-2025; which
          features and families survive, at the 2022-chosen alpha and at
          half and double it.
  gap     Tier A (live set minus the pitcher block) vs the full live set,
          walk-forward 2023-2026; does their disagreement predict which one
          is right, and how do both fare against Kalshi's 2026 asks?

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
from src.core.eval import brier_score, reliability_diagram  # noqa: E402
from src.core.kalman import TeamKalman  # noqa: E402
from src.core.kalshi import kalshi_fee  # noqa: E402
from src.core.models import gaussian_nll  # noqa: E402
from src.core.season_scale import causal_season_scale  # noqa: E402
from src.core.selection import LassoGaussian, survival_table, family_table, boot, gap_table  # noqa: E402
from src.core.walkforward import walk_forward, evaluate, tune, season_decay_weights  # noqa: E402
from src.mlb.baselines import HomeAlwaysBaseline, EloLiteBaseline, p_home_from_dist  # noqa: E402
from src.mlb.compile import load_games, load_team_game_stats, load_pitcher_game_stats, DATA  # noqa: E402
from src.mlb.features import build_features, MLB_FEATURE_COLS, SKILL_COLS, PITCHER_COLS  # noqa: E402
from src.mlb.park import build_park_factors, park_lookup  # noqa: E402

VAL, TEST = 2022, (2023, 2024, 2025)
WF = dict(step_col="day_index", refit_every=7, min_train=2000)
OUT = Path("figures/mlb/selection")
N0 = 500            # ~3 weeks of games: weight on the prior season's SD early on
EDGE = 0.04         # paper-trade threshold after fees, gap stage
# Performance differentials whose spread drifts with the run environment.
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
    kp = json.loads((DATA / "kalman_params.json").read_text())
    df = TeamKalman(**kp).run(df)
    z = causal_season_scale(df, Z_COLS, season_col="season", date_col="gameday", n0=N0)
    df = pd.concat([df, z], axis=1)
    df["wk"] = df["season"] * 100 + pd.to_datetime(df["gameday"]).dt.isocalendar().week.astype(int)
    return df


def live_cols():
    return json.loads((DATA / "model_config.json").read_text())["feature_cols"]


def zed(cols):
    return [c + "_z" if c in Z_COLS else c for c in cols]


def fit_arm(df, cols, label, seasons=TEST, embargo=False):
    """run_arm's procedure, returning the predictions too."""
    best, _ = tune(df, cols, VAL, lam_grid=[10.0, 100.0, 1000.0], half_life_grid=[2.0, 4.0, np.inf], **WF)
    kw = dict(lam=best["lam"], half_life_seasons=best["half_life_seasons"])
    val = walk_forward(df, cols, VAL, **WF, **kw)
    yv = (val["y"] > 0).astype(float).values
    scales = np.linspace(0.7, 1.5, 33)

    def bnll(c):
        p = np.clip(p_home_from_dist(val["mu"], val["sigma"], c), 1e-6, 1 - 1e-6)
        return -(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean()
    recal = float(scales[int(np.argmin([bnll(c) for c in scales]))])
    pr = pd.concat(walk_forward(df, cols, s, **WF, **kw) for s in seasons)
    pr["p"] = p_home_from_dist(pr["mu"].values, pr["sigma"].values, recal)
    res = {"arm": label, "tuned": str(best), "recal": recal}
    played = pr[pr["season"].isin(TEST) & pr["y"].notna()]
    m = evaluate(played)
    y = (played["y"].values > 0).astype(float)
    fig, rows = reliability_diagram(y, played["p"].values, n_bins=10, label=label)
    plt.close(fig)
    res.update(nll=m["nll"], rmse=m["rmse"], brier=brier_score(y, played["p"].values),
               calib=max(abs(r[2] - r[3]) for r in rows if r[4] >= 50))
    if embargo:
        pe = pd.concat(walk_forward(df, cols, s, embargo_steps=1, **WF, **kw) for s in TEST)
        res["nll_embargo"] = evaluate(pe[pe["y"].notna()])["nll"]
    print(f"{label:<34} {best}  recal {recal:.2f}  NLL {res['nll']:.4f}  RMSE {res['rmse']:.3f}  "
          f"Brier {res['brier']:.4f}  calib {res['calib']:.3f}"
          + (f"  embargo NLL {res['nll_embargo']:.4f}" if embargo else ""))
    return res, pr


def baselines(df):
    played = df[df["y"].notna()]
    out = {}
    ha_rows, elo_rows = [], []
    for s in TEST:
        train, test = played[played["season"] < s], played[played["season"] == s]
        ha = HomeAlwaysBaseline().fit(train)
        mu, sg = ha.predict_dist(test)
        ha_rows.append(test[["game_id", "season", "y"]].assign(mu=mu, sigma=sg, p=ha.predict_proba_home(test)))
        elo = EloLiteBaseline().fit(train)
        gaps = elo.gaps_for(played[played["season"] <= s])[-len(test):]
        mu, sg = elo.predict_dist_from_gaps(gaps)
        elo_rows.append(test[["game_id", "season", "y"]].assign(
            mu=mu, sigma=sg, p=elo.predict_proba_from_gaps(gaps)))
    for name, rows in (("home_always", ha_rows), ("elo_lite", elo_rows)):
        pr = pd.concat(rows)
        out[name] = {"nll": evaluate(pr)["nll"], "brier": brier_score((pr["y"] > 0).astype(float), pr["p"])}
        print(f"{name:<34} NLL {out[name]['nll']:.4f}  Brier {out[name]['brier']:.4f}")
    return out


def stage_zscore(df):
    cols = live_cols()
    print(f"live set: {len(cols)} columns; scaled: {[c for c in cols if c in Z_COLS]}\n")
    base = baselines(df)
    a, pa = fit_arm(df, cols, "current (live set)", embargo=True)
    z, pz = fit_arm(df, zed(cols), "season Z-scored", embargo=True)
    j = pa.merge(pz, on="game_id", suffixes=("_a", "_z"))
    j = j[j["y_a"].notna()].merge(df[["game_id", "wk"]], on="game_id")
    gain = (gaussian_nll(j["y_a"], j["mu_a"], j["sigma_a"]) - gaussian_nll(j["y_a"], j["mu_z"], j["sigma_z"]))
    g, lo, hi = boot(gain.values, j["wk"].values)
    print(f"\nNLL gain per game, Z over current: {g:+.4f} [{lo:+.4f}, {hi:+.4f}] (95% CI, weeks resampled)")
    rows = []
    for r in (a, z):
        floor = min(base["home_always"]["nll"], base["elo_lite"]["nll"])
        bfloor = min(base["home_always"]["brier"], base["elo_lite"]["brier"])
        emb = (r["nll_embargo"] - r["nll"]) / r["nll"]
        r.update(beats_baselines=bool(r["nll"] < floor and r["brier"] < bfloor),
                 calib_ok=bool(r["calib"] < 0.10), embargo_pct=100 * emb, embargo_ok=bool(emb <= 0.02))
        rows.append(r)
    z_wins = bool(z["nll"] < a["nll"] and z["brier"] < a["brier"])
    gate = rows[1]["beats_baselines"] and rows[1]["calib_ok"] and rows[1]["embargo_ok"] and z_wins
    print(f"Z variant: baselines {rows[1]['beats_baselines']}, calib {rows[1]['calib_ok']}, "
          f"embargo {rows[1]['embargo_pct']:+.2f}% ({rows[1]['embargo_ok']}), beats current {z_wins} "
          f"-> GATE {'PASS' if gate else 'FAIL'}")
    t = pd.DataFrame(rows)
    t["nll_gain_vs_current"] = [0.0, g]
    t["gain_ci"] = ["", f"[{lo:+.4f}, {hi:+.4f}]"]
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "zscore.csv", index=False)
    pd.DataFrame([{"model": k, **v} for k, v in base.items()]).to_csv(OUT / "baselines.csv", index=False)


def pick_alpha(df, cols):
    best_a, best = None, 1e9
    for a in (0.002, 0.005, 0.01, 0.02, 0.05):
        v = walk_forward(df, cols, VAL, half_life_seasons=4.0, model_factory=lambda a=a: LassoGaussian(a), **WF)
        nll = evaluate(v)["nll"]
        if nll < best:
            best_a, best = a, nll
    return best_a


def fold_starts(df):
    starts = []
    for s in TEST:
        d = pd.to_datetime(df.loc[df["season"] == s, "gameday"])
        t = d.min()
        while t <= d.max():
            starts.append((s, t))
            t += pd.Timedelta(days=28)
    return starts


def stage_lasso(df):
    played = df[df["y"].notna()].copy()
    played["gameday"] = pd.to_datetime(played["gameday"])
    folds = fold_starts(played)
    sets = {"raw": MLB_FEATURE_COLS + SKILL_COLS, "Z": zed(MLB_FEATURE_COLS + SKILL_COLS)}
    OUT.mkdir(parents=True, exist_ok=True)
    allfam = []
    for name, cols in sets.items():
        a0 = pick_alpha(df, cols)
        base_names = [c[:-2] if c.endswith("_z") else c for c in cols]
        print(f"\n[{name}] {len(cols)} features, {len(folds)} refits, alpha chosen on {VAL}: {a0}")
        for mult in (0.5, 1.0, 2.0):
            alpha = a0 * mult
            C = []
            for s, d in folds:
                tr = played[played["gameday"] < d]
                w = season_decay_weights(tr["season"].values, s, 4.0)
                C.append(LassoGaussian(alpha).fit(tr[cols].values, tr["y"].values, sample_weight=w).coef_)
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


def paper(sub, p_col, thr=EDGE, stake=15.0):
    rows = []
    for r in sub.itertuples():
        p = getattr(r, p_col)
        eh = p - r.mkt_home - kalshi_fee(r.mkt_home)
        ea = (1 - p) - r.mkt_away - kalshi_fee(r.mkt_away)
        if eh >= thr:
            won, ask = r.won == 1, r.mkt_home
        elif ea >= thr:
            won, ask = r.won == 0, r.mkt_away
        else:
            continue
        cost = ask + kalshi_fee(ask)
        rows.append(stake / cost - stake if won else -stake)
    if not rows:
        return 0, float("nan")
    return len(rows), 100 * sum(rows) / (len(rows) * stake)


def stage_gap(df):
    cols = live_cols()
    tier_a = [c for c in cols if c not in PITCHER_COLS]
    print(f"full: {len(cols)} cols; Tier A (no pitcher block): {len(tier_a)} cols\n")
    seasons = TEST + (2026,)
    _, pf = fit_arm(df, cols, "full (live set)", seasons=seasons)
    _, pt = fit_arm(df, tier_a, "Tier A (live set minus pitchers)", seasons=seasons)
    j = pf.merge(pt[["game_id", "mu", "sigma", "p"]], on="game_id", suffixes=("_full", "_tierA"))
    j = j[j["y"].notna()].merge(df[["game_id", "gameday", "wk"]], on="game_id")
    j["won"] = (j["y"] > 0).astype(float)
    j["gap"] = j["p_full"] - j["p_tierA"]
    log = pd.read_csv(DATA / "narrative" / "log.csv", low_memory=False)
    log = log.sort_values("run_ts").drop_duplicates(["game_pk", "date"], keep="last")
    log = log.dropna(subset=["mkt_home", "mkt_away"])[["game_pk", "mkt_home", "mkt_away"]]
    j["game_pk"] = pd.to_numeric(j["game_id"], errors="coerce")
    j = j.merge(log.drop_duplicates("game_pk", keep="last"), on="game_pk", how="left")
    j["p_mkt"] = j["mkt_home"] / (j["mkt_home"] + j["mkt_away"])
    OUT.mkdir(parents=True, exist_ok=True)
    j[["game_id", "season", "gameday", "home_team", "away_team", "y", "won", "mu_full", "sigma_full", "p_full",
       "mu_tierA", "sigma_tierA", "p_tierA", "gap", "mkt_home", "mkt_away", "p_mkt"]].to_csv(
        OUT / "tier_gap.csv", index=False)

    hist = j[j["season"].isin(TEST)]
    print(f"\nOutcomes 2023-2025 ({len(hist)} games): brier_diff = Brier(Tier A) - Brier(full), + favours full")
    t = gap_table(hist["p_full"], hist["p_tierA"], hist["won"], hist["wk"], labels=("full", "tierA"))
    print(t.round(4).to_string(index=False))
    for m in ("full", "tierA"):
        r = np.corrcoef(hist["gap"].abs(), (hist["y"] - hist[f"mu_{m}"]).abs())[0, 1]
        print(f"  corr(|gap|, |margin error of {m}|) = {r:+.3f}")
    t.assign(span="2023-2025").to_csv(OUT / "gap_outcomes.csv", index=False)

    k = j[(j["season"] == 2026) & j["p_mkt"].notna()].copy()
    print(f"\n2026 with a logged Kalshi ask ({len(k)} games):")
    t26 = gap_table(k["p_full"], k["p_tierA"], k["won"], k["wk"], p_mkt=k["p_mkt"], labels=("full", "tierA"))
    print(t26.round(4).to_string(index=False))
    k["q"] = pd.qcut(k["gap"].abs().rank(method="first"), 5, labels=False)
    rows = []
    for q in list(range(5)) + ["all"]:
        s = k if q == "all" else k[k["q"] == q]
        nf, rf = paper(s, "p_full")
        nt, rt = paper(s, "p_tierA")
        rows.append({"bucket": q, "n": len(s), "bets_full": nf, "roi_full": rf, "bets_tierA": nt, "roi_tierA": rt})
    pt26 = pd.DataFrame(rows)
    print(f"\nPaper trades at the logged asks, edge >= {EDGE:.0%} after fees, by |gap| quintile:")
    print(pt26.round(1).to_string(index=False))
    t26.merge(pt26, on="bucket").assign(span="2026 Kalshi").to_csv(OUT / "gap_kalshi_2026.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["zscore", "lasso", "gap"])
    a = ap.parse_args()
    df = frame()
    print(f"{int(df['y'].notna().sum())} played games, seasons {df['season'].min()}-{df['season'].max()}\n")
    {"zscore": stage_zscore, "lasso": stage_lasso, "gap": stage_gap}[a.stage](df)


if __name__ == "__main__":
    main()
