"""Phase 0 for MLB: Kalman tuning, baselines, linear walk-forward, calibration.

  uv run python -m src.mlb.run_phase0 [--tier-a] [--quick]   # evaluate
  uv run python -m src.mlb.run_phase0 --promote              # make it live

Tune on 2022 only; headline test seasons 2023-2025. A run writes
figures/mlb/phase0/*, including model_config.candidate.json, and prints how
the candidate differs from the live config. It never touches the live files.

--promote copies the saved candidate into data/mlb/model_config.json and
kalman_params.json, without re-running, so the diff can be read first. It
refuses a candidate that failed the gate or came from --tier-a or --quick.
Until 2026-12 every run overwrote the live config, which meant a Tier A run
would have swapped the moneyline model to schedule-only features.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.core.eval import brier_score, reliability_diagram, assert_no_leakage, regression_report
from src.core.kalman import TeamKalman, tune_kalman
from src.core.walkforward import walk_forward, evaluate, tune
from src.mlb.baselines import HomeAlwaysBaseline, EloLiteBaseline, p_home_from_dist
from src.mlb.compile import load_games, load_team_game_stats, load_pitcher_game_stats, DATA
from src.mlb.features import build_features, TIER_A_COLS, MLB_FEATURE_COLS
from src.mlb.park import build_park_factors, park_lookup

FIG = Path("figures/mlb/phase0")
VAL_SEASON = 2022
TEST_SEASONS = (2023, 2024, 2025)
MLB_KALMAN_FIXED = dict(step_col="day_index", init_hfa=0.2, init_hfa_var=0.25,
                        init_var=1.0, hfa_q=1e-5)
REFIT_EVERY = 7
# The embargo drops one full refit interval of games from each refit's
# training data. One day, as before, barely changed a 7-day refit's data
# (docs/prereg_selection_pass2.md).
EMBARGO_STEPS = REFIT_EVERY
EMBARGO_MAX_PCT = 2.0      # docs/methodology.md section 1: worse than this, it does not ship
CANDIDATE = FIG / "model_config.candidate.json"
CONFIG_KEYS = ("kalman", "lam", "half_life_seasons", "recal_scale", "feature_cols")


def gate_checks(m, b, dev, baselines, embargo_pct):
    """Every condition a candidate must meet to go live, by name.

    m is the linear model's evaluate() dict, b its Brier, dev its worst
    calibration-bin deviation; baselines are the home_always and elo_lite
    result rows; embargo_pct is 100 * (embargoed NLL - plain NLL) / plain NLL.
    """
    return {
        "NLL beats both baselines": bool(m["nll"] < min(r["nll"] for r in baselines)),
        "Brier beats both baselines": bool(b < min(r["brier"] for r in baselines)),
        "calibration deviation < 0.10": bool(dev < 0.10),
        f"embargo NLL rise <= {EMBARGO_MAX_PCT:g}%": bool(embargo_pct <= EMBARGO_MAX_PCT),
    }


def config_diff(live, cand):
    """Lines saying how the live config would change if cand were promoted."""
    out = []
    lf, cf = live.get("feature_cols", []), cand.get("feature_cols", [])
    out += [f"+ {c}" for c in cf if c not in lf]
    out += [f"- {c}" for c in lf if c not in cf]
    for k in ("lam", "half_life_seasons", "recal_scale"):
        if live.get(k) != cand.get(k):
            out.append(f"{k}: {live.get(k)} -> {cand.get(k)}")
    lk, ck = live.get("kalman", {}), cand.get("kalman", {})
    for k in sorted(set(lk) | set(ck)):
        if lk.get(k) != ck.get(k):
            out.append(f"kalman.{k}: {lk.get(k)} -> {ck.get(k)}")
    return out


def promote(candidate_path=CANDIDATE, data_dir=DATA):
    """Make the saved candidate the live config. Returns (ok, message)."""
    candidate_path, data_dir = Path(candidate_path), Path(data_dir)
    if not candidate_path.exists():
        return False, f"no candidate at {candidate_path}; run phase 0 first"
    cand = json.loads(candidate_path.read_text())
    run, gate = cand.get("run", {}), cand.get("gate", {})
    if run.get("tier_a"):
        return False, "candidate came from a --tier-a run (schedule-only features)"
    if run.get("quick"):
        return False, "candidate came from a --quick run (small Kalman grid)"
    if not gate.get("pass"):
        failed = [k for k, v in gate.items() if k != "pass" and not v]
        return False, f"candidate failed the gate: {failed or 'no gate recorded'}"
    cfg = {k: cand["config"][k] for k in CONFIG_KEYS}
    unknown = sorted(set(cfg["feature_cols"]) - set(MLB_FEATURE_COLS))
    if unknown:
        return False, f"candidate names features the code does not build: {unknown}"
    live_p = data_dir / "model_config.json"
    live = json.loads(live_p.read_text()) if live_p.exists() else {}
    diff = config_diff(live, cfg)
    live_p.write_text(json.dumps(cfg, indent=2, default=float))
    (data_dir / "kalman_params.json").write_text(json.dumps(cfg["kalman"], indent=2))
    return True, "promoted; changes:\n  " + ("\n  ".join(diff) if diff else "(none)")


def frame(tier_a_only=False, first_season=2015):
    games = load_games(keep_unplayed=True, first_season=first_season)
    park = build_park_factors(games)
    park.to_csv(DATA / "park_factors.csv", index=False)
    team_lookup = None if tier_a_only else load_team_game_stats()
    pitchers = None if tier_a_only else load_pitcher_game_stats()
    return build_features(games, team_lookup, pitchers, park_lookup(park)), games


def calib_report(preds, label, recal=1.0):
    p = p_home_from_dist(preds["mu"].values, preds["sigma"].values, recal)
    y = (preds["y"].values > 0).astype(float)
    b = brier_score(y, p)
    fig, rows = reliability_diagram(y, p, n_bins=10, label=label)
    fig.savefig(FIG / f"reliability_{label}.png", dpi=120)
    dev = max(abs(r[2] - r[3]) for r in rows if r[4] >= 50)
    return b, dev, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier-a", action="store_true", help="schedule-only features")
    ap.add_argument("--quick", action="store_true", help="small Kalman grid")
    ap.add_argument("--first-season", type=int, default=2015)
    ap.add_argument("--promote", action="store_true",
                    help="make the saved candidate live; runs nothing")
    args = ap.parse_args(argv)
    if args.promote:
        ok, msg = promote()
        print(msg if ok else f"NOT PROMOTED: {msg}")
        return 0 if ok else 1
    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None

    df, games = frame(args.tier_a, args.first_season)
    cols = TIER_A_COLS if args.tier_a else MLB_FEATURE_COLS

    grid = ({"obs_var": [16.0, 20.0], "step_q": [0.005, 0.02],
             "season_inflate": [1.0], "season_revert": [0.75]} if args.quick else
            {"obs_var": [17.0, 19.0, 21.0], "step_q": [0.0005, 0.001, 0.002, 0.005],
             "season_inflate": [0.1, 0.25, 0.5, 1.0], "season_revert": [0.3, 0.45, 0.6, 0.75]})
    best_kf, kf_table = tune_kalman(df, grid=grid, train_end_season=VAL_SEASON, **MLB_KALMAN_FIXED)
    print("Kalman (empirical Bayes on <=2022):", best_kf)
    kf = TeamKalman(**best_kf, **MLB_KALMAN_FIXED)
    df = kf.run(df)
    print(f"Estimated HFA (runs): {kf.final_hfa_:.3f}")
    print("Top 8 ratings entering today:\n", kf.final_ratings_.head(8).round(3).to_string())
    kf.final_ratings_.head(15).plot.barh(figsize=(6, 5), title="MLB Kalman ratings (runs vs avg)")
    plt.gca().invert_yaxis(); plt.tight_layout(); plt.savefig(FIG / "kalman_ratings_2026.png", dpi=120); plt.close()

    played = df[df["y"].notna()]
    results = []

    # --- baselines on 2023-2025 (fit on strictly prior seasons each year) ---
    ha_rows, elo_rows = [], []
    for s in TEST_SEASONS:
        train, test = played[played["season"] < s], played[played["season"] == s]
        ha = HomeAlwaysBaseline().fit(train)
        mu, sg = ha.predict_dist(test)
        ha_rows.append(test[["game_id", "season", "y"]].assign(mu=mu, sigma=sg))
        elo = EloLiteBaseline().fit(train)
        gaps = elo.gaps_for(played[played["season"] <= s])[-len(test):]
        mu, sg = elo.predict_dist_from_gaps(gaps)
        elo_rows.append(test[["game_id", "season", "y"]].assign(
            mu=mu, sigma=sg, p_elo=elo.predict_proba_from_gaps(gaps)))
    ha_p, elo_p = pd.concat(ha_rows), pd.concat(elo_rows)
    for name, pr in (("home_always", ha_p), ("elo_lite", elo_p)):
        m = evaluate(pr)
        if name == "elo_lite":
            b = brier_score((pr["y"] > 0).astype(float), pr["p_elo"])
            dev = np.nan
        else:
            b, dev, _ = calib_report(pr, name)
        results.append({"model": name, **m, "brier": b, "max_calib_dev": dev})
        print(name, m, "brier", round(b, 4))

    # --- linear model: tune on 2022, test 2023-2025 ---
    best, table = tune(df, cols, VAL_SEASON, lam_grid=[10.0, 100.0, 1000.0],
                       half_life_grid=[2.0, 4.0, np.inf], step_col="day_index",
                       refit_every=REFIT_EVERY, min_train=2000)
    print("linear tuned on 2022:", best)
    val = walk_forward(df, cols, VAL_SEASON, lam=best["lam"], half_life_seasons=best["half_life_seasons"],
                       step_col="day_index", refit_every=REFIT_EVERY, min_train=2000)
    # RECAL_SCALE: minimize binary NLL on validation
    yv = (val["y"] > 0).astype(float).values
    scales = np.linspace(0.7, 1.5, 33)
    nll = [-(yv * np.log(p := np.clip(p_home_from_dist(val["mu"], val["sigma"], c), 1e-6, 1 - 1e-6))
             + (1 - yv) * np.log(1 - p)).mean() for c in scales]
    recal = float(scales[int(np.argmin(nll))])
    print("RECAL_SCALE (fit on 2022):", recal)

    lin_rows = []
    for s in TEST_SEASONS:
        pr = walk_forward(df, cols, s, lam=best["lam"], half_life_seasons=best["half_life_seasons"],
                          step_col="day_index", refit_every=REFIT_EVERY, min_train=2000)
        assert_no_leakage(pr["y"], pr["mu"], r2_ceiling=0.60)
        lin_rows.append(pr)
    lin_p = pd.concat(lin_rows)
    m = evaluate(lin_p)
    rep, fig = regression_report(lin_p["y"], lin_p["mu"], label="linear_2023_2025", units="runs", show=False)
    fig.savefig(FIG / "residuals_2023_2025.png", dpi=120)
    b, dev, rows = calib_report(lin_p, "linear", recal)
    results.append({"model": "linear" + ("_tierA" if args.tier_a else ""), **m, "brier": b, "max_calib_dev": dev})
    print("linear", m, "brier", round(b, 4), "max calib dev", round(dev, 3))
    print("reliability bins (stated, empirical, n):", [(round(r[2], 2), round(r[3], 2), r[4]) for r in rows if r[4]])

    # embargo robustness
    emb = pd.concat(walk_forward(df, cols, s, lam=best["lam"], half_life_seasons=best["half_life_seasons"],
                                 step_col="day_index", refit_every=REFIT_EVERY, min_train=2000,
                                 embargo_steps=EMBARGO_STEPS)
                    for s in TEST_SEASONS)
    emb_nll = evaluate(emb)["nll"]
    embargo_pct = 100 * (emb_nll - m["nll"]) / m["nll"]
    print(f"embargo={EMBARGO_STEPS}d nll: {emb_nll:.4f} vs {m['nll']:.4f} ({embargo_pct:+.4f}%)")

    out = pd.DataFrame(results)
    out.to_csv(FIG / "phase0_results.csv", index=False)
    print("\n", out.round(4).to_string(index=False))
    cfg = {"kalman": {**best_kf, **MLB_KALMAN_FIXED}, "lam": best["lam"],
           "half_life_seasons": best["half_life_seasons"], "recal_scale": recal,
           "feature_cols": cols}
    checks = gate_checks(m, b, dev, results[:2], embargo_pct)
    passed = all(checks.values())
    print("\nGATE:", "PASS" if passed else "FAIL")
    for name, ok in checks.items():
        print(f"  [{'ok  ' if ok else 'FAIL'}] {name}")
    CANDIDATE.write_text(json.dumps({
        "config": cfg,
        "gate": {**checks, "pass": passed},
        "run": {"tier_a": args.tier_a, "quick": args.quick,
                "first_season": args.first_season, "embargo_pct": embargo_pct,
                "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }, indent=2, default=float))
    live_p = DATA / "model_config.json"
    live = json.loads(live_p.read_text()) if live_p.exists() else {}
    diff = config_diff(live, json.loads(CANDIDATE.read_text())["config"])
    print(f"\nCandidate written to {CANDIDATE}; the live config is unchanged.")
    print("If promoted, the live config would change:")
    print("  " + ("\n  ".join(diff) if diff else "(no change)"))
    if passed and not (args.tier_a or args.quick):
        print("To make it live: uv run python -m src.mlb.run_phase0 --promote")
    else:
        print("Not promotable: " + ("it failed the gate" if not passed else "a --tier-a or --quick run"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
