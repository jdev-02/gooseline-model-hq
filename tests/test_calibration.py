import numpy as np
from scipy.stats import norm

from src.core.eval import binary_nll, reliability_bins, expected_calibration_error, select_recal_scale


def test_ece_and_mce_on_a_hand_worked_example():
    # predicted sides and confidences: home .95 (won), home .85 (lost),
    # away .75 (away won), home .65 (won); one game per bin
    p = np.array([0.95, 0.85, 0.25, 0.65])
    won = np.array([1, 0, 0, 1])
    bins = reliability_bins(p, won, n_bins=10)
    counts = [b["count"] for b in bins]
    assert counts == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    ece, mce = expected_calibration_error(bins, len(p))
    # gaps .35, .25, .85, .05 -> mean .375, max .85
    assert np.isclose(ece, 0.375) and np.isclose(mce, 0.85)


def test_ece_is_near_zero_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    won = (rng.uniform(size=p.size) < p).astype(int)
    ece, mce = expected_calibration_error(reliability_bins(p, won), p.size)
    assert ece < 0.01 and mce < 0.02


def test_binary_nll_stays_finite_on_a_certain_miss():
    assert np.isfinite(binary_nll([1.0], [0]))
    assert np.isclose(binary_nll([0.5, 0.5], [0, 1]), np.log(2))


def test_select_recal_scale_recovers_a_known_scale():
    rng = np.random.default_rng(1)
    n = 50_000
    mu = rng.normal(0, 3, n)
    true_sigma = 4.0
    margin = mu + rng.normal(0, true_sigma, n)
    won = (margin > 0).astype(int)
    # the model reports a sigma 20% too narrow, so the right scale is 1.25
    reported_sigma = np.full(n, true_sigma / 1.25)
    scale, table = select_recal_scale(won, mu, reported_sigma)
    assert abs(scale - 1.25) <= 0.05 and len(table) == 33
    p = norm.cdf(mu / (scale * reported_sigma))
    assert binary_nll(p, won) <= table["binary_nll"].min() + 1e-12
