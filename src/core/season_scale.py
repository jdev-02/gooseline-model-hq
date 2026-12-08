"""Causal per-season scaling of home-minus-away features.

The league environment drifts year to year (MLB run scoring, NFL passing
EPA), so a one-run edge in a low-scoring season is not the same edge in a
high-scoring one. Season Z-scoring removes that drift. For a difference
between two teams read from the same league state the league mean cancels,
so the transform here only divides by the spread:

    x_z = x / sd(season s, rows dated strictly before this game)

with the running variance blended toward the full variance of season s-1
by weight n / (n + n0), so the first weeks of a season are not divided by
a noisy handful of games. Games on the same date never see each other
(doubleheaders, NFL Sunday slates). The first season in a frame has no
prior: it uses its own running variance once it has `min_n` rows and is
left unscaled before that.

New `<col>_z` columns are returned; the originals are never touched.
"""
import numpy as np
import pandas as pd


def _running_var(x, dates):
    """Variance of the non-missing x on dates strictly before each row's
    date, plus the count behind it. ddof=1; NaN when fewer than 2 rows."""
    observed = ~np.isnan(x)
    days = pd.Index(np.unique(dates))
    day_of_row = days.get_indexer(dates)
    # per-date count, sum and sum of squares of the observed values
    count_per_day = np.bincount(day_of_row[observed], minlength=len(days)).astype(float)
    sum_per_day = np.bincount(day_of_row[observed], weights=x[observed], minlength=len(days))
    sumsq_per_day = np.bincount(day_of_row[observed], weights=x[observed] ** 2, minlength=len(days))
    # running totals shifted by one date, so a date sees only strictly
    # earlier dates and games on the same day never see each other
    count_before = np.concatenate([[0.0], np.cumsum(count_per_day)[:-1]])
    sum_before = np.concatenate([[0.0], np.cumsum(sum_per_day)[:-1]])
    sumsq_before = np.concatenate([[0.0], np.cumsum(sumsq_per_day)[:-1]])
    # sample variance, ddof=1: (sum of squares - sum^2 / n) / (n - 1)
    safe_count = np.maximum(count_before, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        centered_sumsq = sumsq_before - sum_before ** 2 / safe_count
        var = np.where(count_before >= 2, centered_sumsq / (count_before - 1), np.nan)
    # round-off can push a near-zero variance slightly negative
    var = np.maximum(var, 0.0)
    return var[day_of_row], count_before[day_of_row]


def causal_season_scale(df, cols, season_col="season", date_col="gameday",
                        n0=500, min_n=30, suffix="_z"):
    seasons = df[season_col].to_numpy()
    dates = pd.to_datetime(df[date_col]).to_numpy()
    out = {}
    for c in cols:
        x = df[c].to_numpy(dtype=float)
        z = x.copy()
        prev_var = None
        for s in np.unique(seasons):
            idx = np.flatnonzero(seasons == s)
            xs = x[idx]
            var_cur, n = _running_var(xs, dates[idx])
            if prev_var is not None:
                cur = np.nan_to_num(var_cur, nan=0.0)
                # weight on this season's running variance: near 0 on opening
                # day, so the prior season carries the scale until n is large
                if n0 > 0:
                    w = n / (n + n0)
                else:
                    w = (n >= 2).astype(float)
                var = w * cur + (1 - w) * prev_var
            else:
                # no prior season: wait for min_n games rather than divide by
                # the spread of a handful
                var = np.where(n >= min_n, var_cur, np.nan)
            sd = np.sqrt(var)
            # an undefined or zero spread leaves the value unscaled
            usable = np.isfinite(sd) & (sd > 0)
            scale = np.where(usable, sd, 1.0)
            z[idx] = xs / scale
            full = xs[~np.isnan(xs)]
            if len(full) >= 2 and np.var(full, ddof=1) > 0:
                prev_var = float(np.var(full, ddof=1))
        out[c + suffix] = z
    return pd.DataFrame(out, index=df.index)
