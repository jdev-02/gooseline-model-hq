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
    ok = ~np.isnan(x)
    days = pd.Index(np.unique(dates))
    pos = days.get_indexer(dates)
    n_d = np.bincount(pos[ok], minlength=len(days)).astype(float)
    s_d = np.bincount(pos[ok], weights=x[ok], minlength=len(days))
    q_d = np.bincount(pos[ok], weights=x[ok] ** 2, minlength=len(days))
    # totals over strictly earlier dates
    n_b = np.concatenate([[0.0], np.cumsum(n_d)[:-1]])
    s_b = np.concatenate([[0.0], np.cumsum(s_d)[:-1]])
    q_b = np.concatenate([[0.0], np.cumsum(q_d)[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(n_b >= 2, (q_b - s_b ** 2 / np.maximum(n_b, 1)) / (n_b - 1), np.nan)
    return np.maximum(var, 0.0)[pos], n_b[pos]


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
                w = n / (n + n0) if n0 > 0 else (n >= 2).astype(float)
                var = w * cur + (1 - w) * prev_var
            else:
                var = np.where(n >= min_n, var_cur, np.nan)
            sd = np.sqrt(var)
            scale = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            z[idx] = xs / scale
            full = xs[~np.isnan(xs)]
            if len(full) >= 2 and np.var(full, ddof=1) > 0:
                prev_var = float(np.var(full, ddof=1))
        out[c + suffix] = z
    return pd.DataFrame(out, index=df.index)
