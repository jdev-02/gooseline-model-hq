"""No look-ahead in the MLB pipeline. Synthetic data only.

Covers what the existing causality tests did not: the Kalman ratings, the
walk-forward training window, the pitcher and bullpen block of the moneyline
features, and the totals features. The pattern is the same throughout: change
what happened in game j (or after it) and assert nothing known before game j
moves."""
import numpy as np
import pandas as pd

from src.core.kalman import TeamKalman
from src.core.walkforward import walk_forward
from src.mlb.features import build_features, KALMAN_COLS, MLB_FEATURE_COLS, PITCHER_COLS
from src.mlb.totals import build_total_features, TOTAL_FEATURE_COLS
from tests.test_mlb_features import _games

J = 150


def _pitchers(g, seed=0):
    """Two starters and one reliever per team per game, keyed like the real
    pitcher table (game_id, team, pitcher_id, is_starter, ip, hr, bb, hbp,
    so, er, strike_pct)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in g.itertuples(index=False):
        for team, sp in ((r.home_team, r.home_sp_id), (r.away_team, r.away_sp_id)):
            rows.append(dict(game_id=r.game_id, team=team, pitcher_id=sp, is_starter=True,
                             ip=float(rng.integers(4, 8)), hr=int(rng.integers(0, 3)),
                             bb=int(rng.integers(0, 4)), hbp=0, so=int(rng.integers(2, 9)),
                             er=int(rng.integers(0, 5)), strike_pct=float(rng.uniform(.58, .70))))
            rows.append(dict(game_id=r.game_id, team=team, pitcher_id=900 + int(team[1:]),
                             is_starter=False, ip=float(rng.integers(1, 4)),
                             hr=int(rng.integers(0, 2)), bb=int(rng.integers(0, 3)), hbp=0,
                             so=int(rng.integers(0, 5)), er=int(rng.integers(0, 3)),
                             strike_pct=np.nan))
    return pd.DataFrame(rows)


def test_kalman_ratings_are_causal():
    g = _games()
    kal = dict(obs_var=20.0, step_q=0.005, step_col="day_index", init_hfa=0.2,
               init_hfa_var=0.25, init_var=1.0)
    base = TeamKalman(**kal).run(g)
    g2 = g.copy()
    g2.loc[J, ["home_score", "away_score", "result"]] = [20, 0, 20.0]
    alt = TeamKalman(**kal).run(g2)
    for c in KALMAN_COLS:
        np.testing.assert_array_equal(base[c].values[:J + 1], alt[c].values[:J + 1], err_msg=c)
    assert not np.allclose(base["kalman_diff"].values[J + 1:], alt["kalman_diff"].values[J + 1:])


def test_pitcher_and_bullpen_features_are_causal():
    g = _games()
    ps = _pitchers(g)
    base = build_features(g, pitcher_stats=ps)
    g2, ps2 = g.copy(), ps.copy()
    g2.loc[J, ["home_score", "away_score", "result"]] = [15, 0, 15.0]
    gid = g.loc[J, "game_id"]
    hit = ps2["game_id"] == gid
    ps2.loc[hit, ["hr", "bb", "er", "ip"]] = [8, 8, 12, 2.0]
    alt = build_features(g2, pitcher_stats=ps2)
    cols = [c for c in MLB_FEATURE_COLS if c not in KALMAN_COLS]
    for c in cols:
        np.testing.assert_allclose(base[c].values[:J + 1], alt[c].values[:J + 1], err_msg=c)
    # The block is actually exercised: game j's starters show up later.
    later = slice(J + 1, None)
    assert not np.allclose(base["sp_fip_diff"].values[later], alt["sp_fip_diff"].values[later])
    assert not np.allclose(base["bp_fip_diff"].values[later], alt["bp_fip_diff"].values[later])
    for c in PITCHER_COLS:
        assert np.isfinite(base[c]).all(), c


def test_totals_features_are_causal():
    g = _games()
    rng = np.random.default_rng(1)
    g["temp_f"] = rng.integers(45, 95, len(g)).astype(float)
    g["wind_mph"] = rng.integers(0, 20, len(g)).astype(float)
    g["wind_dir"] = rng.choice(["Out To CF", "In From LF", "Calm"], len(g))
    g["condition"] = rng.choice(["Clear", "Roof Closed"], len(g))
    ps = _pitchers(g, seed=2)
    base = build_total_features(g, pitcher_stats=ps)
    g2, ps2 = g.copy(), ps.copy()
    g2.loc[J, ["home_score", "away_score", "result"]] = [19, 11, 8.0]
    ps2.loc[ps2["game_id"] == g.loc[J, "game_id"], ["hr", "er"]] = [7, 12]
    alt = build_total_features(g2, pitcher_stats=ps2)
    for c in TOTAL_FEATURE_COLS:
        np.testing.assert_allclose(base[c].values[:J + 1], alt[c].values[:J + 1], err_msg=c)
    assert not np.allclose(base["off_sum"].values[J + 1:], alt["off_sum"].values[J + 1:])


class _Spy:
    """Model stub: records which rows it trained on and which it predicted."""
    log = []

    def fit(self, X, y, sample_weight=None):
        self.train_ids = X[:, 0].astype(int)

    def predict_dist(self, X):
        _Spy.log.append((self.train_ids, X[:, 0].astype(int)))
        return np.zeros(len(X)), np.ones(len(X))


def test_walk_forward_trains_only_before_the_embargoed_step():
    df = build_features(_games(days=60))
    df["row_id"] = np.arange(len(df), dtype=float)
    season = int(df["season"].max())
    for refit_every, embargo in ((1, 0), (7, 7), (3, 2)):
        _Spy.log = []
        preds = walk_forward(df, ["row_id"], season, model_factory=_Spy, step_col="day_index",
                             min_train=50, refit_every=refit_every, embargo_steps=embargo)
        assert len(preds) and _Spy.log
        for train_ids, test_ids in _Spy.log:
            tr, te = df.iloc[train_ids], df.iloc[test_ids]
            st = int(te["day_index"].min())
            same = tr["season"] == season
            assert (tr["season"] <= season).all()
            assert (tr.loc[same, "day_index"] < st - embargo).all(), (refit_every, embargo, st)
            assert tr["y"].notna().all()
