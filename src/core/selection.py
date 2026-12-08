"""Feature-selection and model-disagreement helpers.

LassoGaussian: an L1 margin model with the LinearGaussianModel interface,
for screening which features carry signal. Ridge shrinks but never zeroes;
lasso zeroes, so the set it keeps across many refits says which feature
families matter. Lasso picks arbitrarily between correlated features, so
read the survival report by family, not by single column.

survival_table / family_table: share of refits in which each feature (or
any member of its family) survives, and whether its sign holds.

gap_table: does the disagreement between two models carry information?
Games are bucketed by |p_a - p_b|; per bucket it reports each model's
Brier, the difference with a week-block bootstrap CI, and (when given)
the market's Brier.
"""
import numpy as np
import pandas as pd


class LassoGaussian:
    """Same interface as LinearGaussianModel: L1 on the margin over
    standardized X, sigma from weighted residuals. lam is sklearn's alpha."""

    def __init__(self, lam=0.01):
        self.lam = lam

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import Lasso
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1
        Z = (X - self.mu_) / self.sd_
        self.m_ = Lasso(alpha=self.lam, max_iter=5000).fit(Z, y, sample_weight=sample_weight)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        res = y - self.m_.predict(Z)
        self.sigma_ = float(np.sqrt(np.average(res ** 2, weights=w)))
        return self

    @property
    def coef_(self):
        """Coefficients on standardized features (comparable across columns)."""
        return np.asarray(self.m_.coef_, float)

    def predict_dist(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return self.m_.predict(Z), np.full(len(Z), self.sigma_)


def survival_table(coefs, cols, families=None, tol=1e-10):
    """coefs: (n_fits, n_features) standardized coefficients."""
    C = np.asarray(coefs, float)
    kept = np.abs(C) > tol
    pos, neg = (C > tol).sum(0), (C < -tol).sum(0)
    sign = np.where(kept.sum(0) == 0, "", np.where(neg == 0, "+", np.where(pos == 0, "-", "mixed")))
    t = pd.DataFrame({"feature": cols, "kept_share": kept.mean(0), "sign": sign,
                      "mean_coef": C.mean(0), "mean_abs_coef": np.abs(C).mean(0)})
    if families is not None:
        t.insert(1, "family", [families.get(c, "other") for c in cols])
    return t.sort_values("kept_share", ascending=False, kind="stable").reset_index(drop=True)


def family_table(coefs, cols, families, tol=1e-10):
    """Per family: share of fits where at least one member survives, mean
    number of members kept, and the family's summed |coef|."""
    C = np.asarray(coefs, float)
    kept = np.abs(C) > tol
    rows = []
    for fam in dict.fromkeys(families.get(c, "other") for c in cols):
        j = [i for i, c in enumerate(cols) if families.get(c, "other") == fam]
        rows.append({"family": fam, "members": len(j),
                     "any_kept_share": kept[:, j].any(1).mean(),
                     "mean_kept": kept[:, j].sum(1).mean(),
                     "sum_abs_coef": np.abs(C[:, j]).sum(1).mean()})
    return pd.DataFrame(rows).sort_values("sum_abs_coef", ascending=False).reset_index(drop=True)


def boot(diff, key, n_boot=2000, seed=0):
    """Mean of a per-game difference with a 95% CI from resampling whole
    blocks (weeks), the same scheme as the NFL weather-layer backtest."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"d": np.asarray(diff, float), "k": np.asarray(key)}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)


def gap_table(p_a, p_b, won, key, p_mkt=None, n_buckets=5, labels=("a", "b")):
    """Bucket games by |p_a - p_b| and grade both models in each bucket.
    `brier_diff` is Brier(b) - Brier(a): positive means a was better."""
    p_a, p_b, won = (np.asarray(v, float) for v in (p_a, p_b, won))
    key = np.asarray(key)
    gap = np.abs(p_a - p_b)
    q = pd.qcut(pd.Series(gap).rank(method="first"), n_buckets, labels=False).to_numpy()
    a, b = labels
    rows = []
    for k in list(range(n_buckets)) + ["all"]:
        m = np.ones(len(gap), bool) if k == "all" else q == k
        ea, eb = (p_a[m] - won[m]) ** 2, (p_b[m] - won[m]) ** 2
        d, lo, hi = boot(eb - ea, key[m])
        r = {"bucket": k, "n": int(m.sum()), "gap_lo": gap[m].min(), "gap_hi": gap[m].max(),
             f"brier_{a}": ea.mean(), f"brier_{b}": eb.mean(),
             "brier_diff": d, "ci_lo": lo, "ci_hi": hi}
        if p_mkt is not None:
            pm = np.asarray(p_mkt, float)[m]
            ok = ~np.isnan(pm)
            r["n_mkt"] = int(ok.sum())
            r["brier_mkt"] = float(((pm[ok] - won[m][ok]) ** 2).mean()) if ok.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
