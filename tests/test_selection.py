import numpy as np

from src.core.selection import LassoGaussian, survival_table, family_table, boot, gap_table


def _xy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 2.0 * X[:, 0] - 1.0 * X[:, 2] + rng.normal(size=n)
    return X, y


def test_lasso_keeps_planted_signal_and_zeroes_noise():
    X, y = _xy()
    m = LassoGaussian(0.05).fit(X, y)
    c = m.coef_
    assert c[0] > 1.5 and c[2] < -0.5
    assert c[1] == 0.0 and c[3] == 0.0
    mu, sg = m.predict_dist(X[:5])
    assert mu.shape == (5,) and np.allclose(sg, m.sigma_) and 0.8 < m.sigma_ < 1.3


def test_survival_and_family_tables():
    cols = ["a", "b", "c", "d"]
    fam = {"a": "off", "b": "off", "c": "pitch", "d": "ctx"}
    coefs = np.array([[1.0, 0, -0.5, 0], [0.8, 0.1, -0.4, 0], [0, 0.9, -0.6, 0], [1.1, 0, 0.2, 0]])
    s = survival_table(coefs, cols, fam).set_index("feature")
    assert s.loc["a", "kept_share"] == 0.75 and s.loc["a", "sign"] == "+"
    assert s.loc["c", "kept_share"] == 1.0 and s.loc["c", "sign"] == "mixed"
    assert s.loc["d", "kept_share"] == 0.0 and s.loc["d", "sign"] == ""
    f = family_table(coefs, cols, fam).set_index("family")
    assert f.loc["off", "any_kept_share"] == 1.0          # a or b in every fit
    assert f.loc["ctx", "any_kept_share"] == 0.0
    assert f.loc["off", "members"] == 2


def test_boot_brackets_the_mean():
    rng = np.random.default_rng(1)
    d = rng.normal(0.3, 1.0, 3000)
    key = np.repeat(np.arange(300), 10)
    m, lo, hi = boot(d, key)
    assert lo < m < hi and lo > 0.1


def test_gap_table_finds_the_better_model_where_they_disagree():
    rng = np.random.default_rng(2)
    n = 5000
    p_true = rng.uniform(0.2, 0.8, n)
    won = (rng.uniform(size=n) < p_true).astype(float)
    p_a = p_true.copy()                                  # a knows the truth
    p_b = np.where(rng.uniform(size=n) < 0.5, p_true, 0.5)   # b sometimes shrugs
    t = gap_table(p_a, p_b, won, np.arange(n) // 50, p_mkt=p_true, labels=("a", "b"))
    top, bottom, allr = t.iloc[4], t.iloc[0], t.iloc[5]
    assert allr["bucket"] == "all" and allr["n"] == n and top["n"] == n // 5
    assert top["gap_lo"] >= bottom["gap_hi"]
    assert top["brier_diff"] > 0 and top["ci_lo"] > 0     # a beats b where they disagree
    assert abs(bottom["brier_diff"]) < 0.005
    assert np.isclose(allr["brier_mkt"], allr["brier_a"])


def test_skill_experiment_uses_the_shared_lasso():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "ops" / "experiment_skill_feats.py"
    spec = importlib.util.spec_from_file_location("experiment_skill_feats", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.LassoGaussian is LassoGaussian


def test_two_model_mi_matches_the_entropy_decomposition():
    from src.core.selection import two_model_mi
    assert np.allclose(two_model_mi([0.3, 0.7], [0.3, 0.7]), 0.0)
    # H(0.5) - H(0.2) = ln 2 - 0.5004 = 0.1927 nats
    assert np.isclose(two_model_mi(0.2, 0.8), np.log(2) - 0.5004024, atol=1e-6)
    # the same 0.1 gap carries more epistemic weight near the tails than at 0.5
    assert two_model_mi(0.05, 0.15) > two_model_mi(0.45, 0.55)


def test_gap_table_by_mi_buckets_on_the_epistemic_term():
    rng = np.random.default_rng(3)
    n = 2000
    p_a = rng.uniform(0.1, 0.9, n)
    p_b = np.clip(p_a + rng.normal(0, 0.05, n), 0.01, 0.99)
    won = (rng.uniform(size=n) < p_a).astype(float)
    t = gap_table(p_a, p_b, won, np.arange(n) // 40, by="mi")
    assert len(t) == 6 and t.iloc[4]["score_lo"] >= t.iloc[0]["score_hi"]


def test_stability_selection_keeps_signal_and_rejects_noise():
    from src.core.selection import stability_selection
    rng = np.random.default_rng(4)
    n = 2000
    X = rng.normal(size=(n, 6))
    y = 2.0 * X[:, 0] + rng.normal(size=n)
    s = stability_selection(X, y, np.arange(n) // 20, alpha=0.1, n_sub=50)
    assert s["pi"][0] == 1.0 and s["stable"][0]
    assert (s["pi"][1:] <= 0.2).all()
    assert s["n_blocks"] == 100 and 1.0 <= s["q"] < 2.0


def test_on_grid_edge():
    from src.core.selection import on_grid_edge
    assert on_grid_edge([0.1, 1.0, 10.0], 0.1) == "low"
    assert on_grid_edge([0.1, 1.0, 10.0], 10.0) == "high"
    assert on_grid_edge([0.1, 1.0, 10.0], 1.0) is None
