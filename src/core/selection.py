"""Feature-selection and model-disagreement helpers.

LassoGaussian: an L1 margin model with the LinearGaussianModel interface,
for screening which features carry signal. Ridge shrinks but never zeroes;
lasso zeroes, so the set it keeps says which feature families matter. Lasso
picks arbitrarily between correlated features, so read any survival report
by family, not by single column.

survival_table / family_table: the share of refits in which each feature
(or any member of its family) survives, and whether its sign holds.
Walk-forward refits on expanding windows share most of their data, so these
shares describe how one fit holds up over time, not independent votes.

stability_selection: Meinshausen and Buhlmann (2010). Refit on many random
halves of the weeks and report each feature's selection probability, with
their bound on the expected number of falsely selected features.

two_model_mi / gap_table: does disagreement between two models carry
information? Read the two models as an equal-weight ensemble. Its
predictive entropy splits into the members' mean entropy (aleatoric) plus
the mutual information between member and outcome (epistemic), the same
decomposition used for deep ensembles and MC dropout. Games are bucketed by
that epistemic term (or by |p_a - p_b|); per bucket, gap_table reports each
model's Brier, the paired difference with a week-block bootstrap CI, and
the market's Brier when given.

on_grid_edge: flags a validation pick at the end of its grid, where the
true optimum may lie outside the values tried.
"""
import numpy as np
import pandas as pd

# keeps log(p) finite for a probability of exactly 0 or 1
PROBABILITY_FLOOR = 1e-12
# a coefficient smaller than this counts as zeroed by the L1 penalty
ZERO_TOL = 1e-10


class LassoGaussian:
    """Same interface as LinearGaussianModel: L1 on the margin over
    standardized X, sigma from weighted residuals. lam is sklearn's alpha."""

    def __init__(self, lam=0.01):
        self.lam = lam

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import Lasso
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        # a constant column has no spread to divide by; leave it unscaled
        self.sd_[self.sd_ == 0] = 1
        # standardize so one alpha penalizes every feature on the same scale
        Z = (X - self.mu_) / self.sd_
        self.m_ = Lasso(alpha=self.lam, max_iter=5000).fit(Z, y, sample_weight=sample_weight)
        if sample_weight is None:
            weights = np.ones(len(y))
        else:
            weights = np.asarray(sample_weight, dtype=float)
        residuals = y - self.m_.predict(Z)
        # sigma is the weighted RMS residual, the Gaussian MLE given the mean
        self.sigma_ = float(np.sqrt(np.average(residuals ** 2, weights=weights)))
        return self

    @property
    def coef_(self):
        """Coefficients on standardized features (comparable across columns)."""
        return np.asarray(self.m_.coef_, dtype=float)

    def predict_dist(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu_) / self.sd_
        mu = self.m_.predict(Z)
        sigma = np.full(len(Z), self.sigma_)
        return mu, sigma


def survival_table(coefs, cols, families=None, tol=ZERO_TOL):
    """coefs: (n_fits, n_features) standardized coefficients, one row per fit."""
    C = np.asarray(coefs, dtype=float)
    kept = np.abs(C) > tol
    rows = []
    for j, col in enumerate(cols):
        n_positive = int((C[:, j] > tol).sum())
        n_negative = int((C[:, j] < -tol).sum())
        # a feature that never survives has no sign to report
        if n_positive + n_negative == 0:
            sign = ""
        elif n_negative == 0:
            sign = "+"
        elif n_positive == 0:
            sign = "-"
        else:
            sign = "mixed"
        row = {"feature": col}
        if families is not None:
            row["family"] = families.get(col, "other")
        row["kept_share"] = float(kept[:, j].mean())
        row["sign"] = sign
        row["mean_coef"] = float(C[:, j].mean())
        row["mean_abs_coef"] = float(np.abs(C[:, j]).mean())
        rows.append(row)
    table = pd.DataFrame(rows)
    table = table.sort_values("kept_share", ascending=False, kind="stable")
    return table.reset_index(drop=True)


def family_table(coefs, cols, families, tol=ZERO_TOL):
    """Per family: share of fits where at least one member survives, mean
    number of members kept, and the family's summed |coef| averaged over fits."""
    C = np.asarray(coefs, dtype=float)
    kept = np.abs(C) > tol
    # families in the order their first member appears in cols
    family_order = []
    for col in cols:
        family = families.get(col, "other")
        if family not in family_order:
            family_order.append(family)
    rows = []
    for family in family_order:
        members = [j for j, col in enumerate(cols) if families.get(col, "other") == family]
        kept_members = kept[:, members]
        # absolute values, so members whose signs flip between fits do not cancel
        abs_coef_sum = np.abs(C[:, members]).sum(axis=1)
        rows.append({"family": family,
                     "members": len(members),
                     "any_kept_share": float(kept_members.any(axis=1).mean()),
                     "mean_kept": float(kept_members.sum(axis=1).mean()),
                     "sum_abs_coef": float(abs_coef_sum.mean())})
    table = pd.DataFrame(rows).sort_values("sum_abs_coef", ascending=False)
    return table.reset_index(drop=True)


def boot(diff, key, n_boot=2000, seed=0):
    """Mean of a per-game difference with a 95% percentile CI from resampling
    whole blocks (weeks) with replacement. Games in one week share weather,
    injuries and market moves, so resampling single games would understate
    the spread."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"d": np.asarray(diff, dtype=float), "k": np.asarray(key)})
    per_block = frame.groupby("k")["d"].agg(["sum", "count"])
    block_sums = per_block["sum"].to_numpy()
    block_counts = per_block["count"].to_numpy()
    n_blocks = len(block_sums)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    # ratio estimator: total difference over total games in each resample,
    # so a resample heavy in big weeks is weighted by its games, not its weeks
    resampled_means = block_sums[draws].sum(axis=1) / block_counts[draws].sum(axis=1)
    lo, hi = np.percentile(resampled_means, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)


def binary_entropy(p):
    """Entropy of a Bernoulli(p) outcome, in nats."""
    p = np.clip(np.asarray(p, dtype=float), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def two_model_mi(p_a, p_b):
    """Epistemic uncertainty of a two-member, equal-weight ensemble, in nats.

    total     = H(mean of p_a and p_b)
    aleatoric = mean of H(p_a) and H(p_b)
    epistemic = total - aleatoric, the mutual information between which
                member is asked and the outcome. It is 0 when the members
                agree and grows with their disagreement, more steeply near
                p = 0 or 1 than near 0.5, which |p_a - p_b| does not capture.
    """
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    p_mean = 0.5 * (p_a + p_b)
    total = binary_entropy(p_mean)
    # the noise each member already sees in the game itself
    aleatoric = 0.5 * (binary_entropy(p_a) + binary_entropy(p_b))
    epistemic = total - aleatoric
    # entropy is concave, so this is >= 0; clip float round-off below zero
    return np.maximum(epistemic, 0.0)


def gap_table(p_a, p_b, won, key, p_mkt=None, n_buckets=5, labels=("a", "b"), by="gap"):
    """Bucket games by disagreement and grade both models in each bucket.

    by="gap" buckets on |p_a - p_b|; by="mi" on two_model_mi(p_a, p_b).
    `brier_diff` is Brier(b) - Brier(a): positive means a was better.
    """
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    won = np.asarray(won, dtype=float)
    key = np.asarray(key)
    gap = np.abs(p_a - p_b)
    if by == "gap":
        score = gap
    elif by == "mi":
        score = two_model_mi(p_a, p_b)
    else:
        raise ValueError(f"gap_table: by must be 'gap' or 'mi', got {by!r}")
    # rank first so ties split evenly across buckets instead of piling into one
    ranks = pd.Series(score).rank(method="first")
    bucket = pd.qcut(ranks, n_buckets, labels=False).to_numpy()
    name_a, name_b = labels
    rows = []
    for k in list(range(n_buckets)) + ["all"]:
        if k == "all":
            in_bucket = np.ones(len(gap), dtype=bool)
        else:
            in_bucket = bucket == k
        sq_err_a = (p_a[in_bucket] - won[in_bucket]) ** 2
        sq_err_b = (p_b[in_bucket] - won[in_bucket]) ** 2
        # paired: both models are graded on the same games, so the CI is on
        # the per-game difference, not on two separate Brier scores
        diff, lo, hi = boot(sq_err_b - sq_err_a, key[in_bucket])
        row = {"bucket": k,
               "n": int(in_bucket.sum()),
               "score_lo": float(score[in_bucket].min()),
               "score_hi": float(score[in_bucket].max()),
               "gap_lo": float(gap[in_bucket].min()),
               "gap_hi": float(gap[in_bucket].max()),
               "mean_gap": float(gap[in_bucket].mean()),
               f"brier_{name_a}": float(sq_err_a.mean()),
               f"brier_{name_b}": float(sq_err_b.mean()),
               "brier_diff": diff,
               "ci_lo": lo,
               "ci_hi": hi}
        if p_mkt is not None:
            p_market = np.asarray(p_mkt, dtype=float)[in_bucket]
            has_price = ~np.isnan(p_market)
            row["n_mkt"] = int(has_price.sum())
            if has_price.any():
                market_sq_err = (p_market[has_price] - won[in_bucket][has_price]) ** 2
                row["brier_mkt"] = float(market_sq_err.mean())
            else:
                row["brier_mkt"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def stability_selection(X, y, block_key, alpha, sample_weight=None, n_sub=100, pi_thr=0.8, seed=0):
    """Meinshausen and Buhlmann (2010) stability selection for the lasso.

    Each of n_sub draws keeps a random half of the blocks (weeks), without
    replacement, and refits LassoGaussian(alpha). A feature's selection
    probability pi is the share of draws in which it is nonzero. Their
    Theorem 1 bounds the expected number of falsely selected features at
    threshold pi_thr by q^2 / ((2 pi_thr - 1) p), where q is the mean number
    selected per draw and p the number of features. The bound assumes noise
    features are exchangeable and the lasso beats random guessing; when q is
    close to p it says nothing, and the report should say so.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    key = np.asarray(block_key)
    if sample_weight is None:
        weights = np.ones(len(y))
    else:
        weights = np.asarray(sample_weight, dtype=float)
    blocks = np.unique(key)
    n_half = len(blocks) // 2
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]
    selected = np.zeros((n_sub, n_features), dtype=bool)
    for draw in range(n_sub):
        # whole weeks, so games that share a week stay together
        chosen_blocks = rng.choice(blocks, size=n_half, replace=False)
        rows = np.isin(key, chosen_blocks)
        model = LassoGaussian(alpha).fit(X[rows], y[rows], sample_weight=weights[rows])
        selected[draw] = np.abs(model.coef_) > ZERO_TOL
    pi = selected.mean(axis=0)
    q = float(selected.sum(axis=1).mean())
    bound = q ** 2 / ((2.0 * pi_thr - 1.0) * n_features)
    return {"pi": pi, "q": q, "bound": bound, "stable": pi >= pi_thr,
            "pi_thr": pi_thr, "n_sub": n_sub, "n_blocks": len(blocks),
            "selected": selected}


def on_grid_edge(grid, pick):
    """'low' or 'high' when the validation pick is an end of the grid, else
    None. An end pick means the optimum may lie outside the values tried."""
    values = sorted(grid)
    if pick == values[0]:
        return "low"
    if pick == values[-1]:
        return "high"
    return None
