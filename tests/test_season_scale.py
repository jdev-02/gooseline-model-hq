import numpy as np
import pandas as pd

from src.core.season_scale import causal_season_scale


def _frame(seed=0, seasons=(2020, 2021, 2022), days=40, per_day=3, scale=None):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        k = 1.0 if scale is None else scale[s]
        for d in range(days):
            for g in range(per_day):
                rows.append({"season": s, "gameday": pd.Timestamp(f"{s}-04-01") + pd.Timedelta(days=d),
                             "x": k * rng.normal(), "keep": rng.normal()})
    return pd.DataFrame(rows)


def test_new_columns_only_and_originals_untouched():
    df = _frame()
    before = df.copy()
    z = causal_season_scale(df, ["x"], n0=20)
    assert list(z.columns) == ["x_z"] and z.index.equals(df.index)
    pd.testing.assert_frame_equal(df, before)


def test_causal_later_dates_do_not_move_earlier_rows():
    df = _frame()
    z0 = causal_season_scale(df, ["x"], n0=20)["x_z"]
    cut = pd.Timestamp("2021-04-20")
    df2 = df.copy()
    df2.loc[df2["gameday"] >= cut, "x"] *= 50.0
    z1 = causal_season_scale(df2, ["x"], n0=20)["x_z"]
    early = df["gameday"] < cut
    np.testing.assert_allclose(z0[early], z1[early])


def test_same_day_games_do_not_see_each_other():
    df = _frame()
    day = pd.Timestamp("2022-04-15")
    z0 = causal_season_scale(df, ["x"], n0=20)["x_z"]
    df2 = df.copy()
    on = df2["gameday"] == day
    first = df2.index[on][0]
    df2.loc[first, "x"] = 1e6        # one game that day explodes
    z1 = causal_season_scale(df2, ["x"], n0=20)["x_z"]
    others = on & (df2.index != first)
    np.testing.assert_allclose(z0[others], z1[others])


def test_season_level_scale_drift_is_removed():
    """A season played at 3x the spread comes out on the same scale."""
    df = _frame(scale={2020: 1.0, 2021: 3.0, 2022: 1.0}, days=80)
    z = causal_season_scale(df, ["x"], n0=0)["x_z"]
    late = df["gameday"].dt.month >= 5        # running SD has settled
    sd = z[late].groupby(df.loc[late, "season"]).std()
    raw = df.loc[late, "x"].groupby(df.loc[late, "season"]).std()
    assert raw[2021] / raw[2020] > 2.5
    assert abs(sd[2021] / sd[2020] - 1) < 0.15


def test_uniform_rescale_cancels():
    df = _frame()
    z0 = causal_season_scale(df, ["x"], n0=20)["x_z"]
    z1 = causal_season_scale(df.assign(x=df["x"] * 7.0), ["x"], n0=20)["x_z"]
    later = df["season"] > 2020    # first season is unscaled until min_n
    np.testing.assert_allclose(z0[later], z1[later])


def test_first_season_unscaled_until_min_n_and_prior_used_on_day_one():
    df = _frame()
    z = causal_season_scale(df, ["x"], n0=20, min_n=30)["x_z"]
    day1_first = (df["season"] == 2020) & (df["gameday"] == pd.Timestamp("2020-04-01"))
    np.testing.assert_allclose(z[day1_first], df.loc[day1_first, "x"])
    day1_next = (df["season"] == 2021) & (df["gameday"] == pd.Timestamp("2021-04-01"))
    prev_sd = df.loc[df["season"] == 2020, "x"].std()
    np.testing.assert_allclose(z[day1_next], df.loc[day1_next, "x"] / prev_sd)


def test_missing_values_stay_missing_and_are_skipped():
    df = _frame()
    df.loc[5, "x"] = np.nan
    z = causal_season_scale(df, ["x"], n0=20)["x_z"]
    assert np.isnan(z[5]) and np.isfinite(z.drop(index=5)).all()
