"""Evaluation primitives. The house rules every model here is held to:

- regression_report() is the standard output for any regression fit, and
  returns its figure for save_figure() rather than calling plt.show().
- assert_no_leakage() trips a loud failure on RMSE=0 or R^2~=1.0.
- Brier score + reliability diagram, because a model that outputs
  probabilities has to be calibrated before any of them are trusted.
- ECE and MCE in the hollance/reliability-diagrams convention, and a
  validation-NLL choice of the sigma recalibration scale.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)


def regression_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "Model",
    units: str = "",
    show: bool = True,
):
    """Report MSE/RMSE/MAE/MAPE/R^2 + residual plots.

    Returns a dict of metrics and the figure (caller can save_figure() it).
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else float("nan")

    unit_str = f" {units}" if units else ""
    print(f"\n=== Regression Report: {label} ===")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}{unit_str}  <- interpret in original units")
    print(f"  MAE:  {mae:.4f}{unit_str}")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  R^2:  {r2:.4f}  <- fraction of variance explained")

    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(0, color="red", linewidth=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title(f"{label} - Residuals vs Fitted")
    axes[1].hist(residuals, bins=30)
    axes[1].set_xlabel("Residual")
    axes[1].set_title(f"{label} - Residual Distribution")
    fig.tight_layout()
    if show:
        plt.show()

    return {
        "label": label,
        "mse": float(mse),
        "rmse": rmse,
        "mae": float(mae),
        "mape_pct": mape,
        "r2": float(r2),
        "n": int(len(y_true)),
    }, fig


def assert_no_leakage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rmse_floor: float = 1e-6,
    r2_ceiling: float = 0.999,
) -> None:
    """Raise loudly if metrics look impossibly good."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    if rmse < rmse_floor:
        raise AssertionError(
            f"RMSE={rmse:.2e} is suspiciously close to zero. "
            "Likely data leakage or a degenerate split."
        )
    if r2 > r2_ceiling:
        raise AssertionError(
            f"R^2={r2:.6f} > {r2_ceiling}. Likely data leakage or train/test contamination."
        )


def classification_report_test_only(y_test, y_pred_test, class_names=None) -> str:
    """Print confusion matrix + report for the *test set* only.

    Confusion matrices on training data are forbidden; the function name
    encodes the rule.
    """
    cm = confusion_matrix(y_test, y_pred_test)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix - Test Set")
    fig.tight_layout()
    plt.show()
    report = classification_report(y_test, y_pred_test, target_names=class_names)
    print(report)
    return report


# ---------------------- Probabilistic-output metrics ----------------------


def brier_score(y_true_binary: np.ndarray, p_pred: np.ndarray) -> float:
    """Mean squared error between predicted probability and {0,1} outcome.

    Lower is better. A perfectly calibrated, perfectly informative model = 0.
    A constant prediction of base-rate p on data with prevalence p has Brier = p(1-p).
    Compare candidate models against that floor.
    """
    y = np.asarray(y_true_binary).ravel().astype(float)
    p = np.asarray(p_pred).ravel().astype(float)
    return float(np.mean((p - y) ** 2))


def reliability_diagram(
    y_true_binary: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 10,
    label: str = "Model",
    show: bool = False,
):
    """Bin predictions by predicted probability, plot empirical vs stated.

    A perfectly calibrated model lies on y=x. Returns (fig, calibration_table).
    Use to decide whether isotonic / sigmoid calibration is needed before betting.
    `show` defaults off: callers save the figure, and an unconditional
    plt.show() blocked the test suite on a desktop backend.
    """
    y = np.asarray(y_true_binary).ravel().astype(float)
    p = np.asarray(p_pred).ravel().astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        n = int(mask.sum())
        if n == 0:
            rows.append((b, (bins[b] + bins[b + 1]) / 2, float("nan"), float("nan"), 0))
            continue
        stated = float(p[mask].mean())
        empirical = float(y[mask].mean())
        rows.append((b, (bins[b] + bins[b + 1]) / 2, stated, empirical, n))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect")
    xs = [r[2] for r in rows if r[4] > 0]
    ys = [r[3] for r in rows if r[4] > 0]
    ns = [r[4] for r in rows if r[4] > 0]
    ax.scatter(xs, ys, s=[max(20, n * 4) for n in ns], alpha=0.7, label=label)
    ax.set_xlabel("Stated probability")
    ax.set_ylabel("Empirical frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Reliability - {label} (Brier={brier_score(y, p):.4f})")
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()

    return fig, rows
# ------------------- Calibration error and recalibration -------------------

# --------------- Calibration error and recalibration (CS4323) ---------------

# a probability exactly 0 or 1 makes log loss infinite on one wrong game;
# flooring keeps a confident miss very costly but finite
PROBABILITY_FLOOR = 1e-12


def binary_nll(p_pred, y_true_binary) -> float:
    """Mean log loss of a {0,1} outcome under predicted probability p."""
    safe = np.clip(np.asarray(p_pred, dtype=np.float64), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    y64 = np.asarray(y_true_binary, dtype=np.float64)
    per_row = -(y64 * np.log(safe) + (1.0 - y64) * np.log(1.0 - safe))
    return float(per_row.mean())


def reliability_bins(p_pred, y_true_binary, n_bins=10):
    """Bin games by the confidence of the predicted side and report, per bin,
    how confident the model was on average and how often it was right.

    Follows compute_calibration in hollance/reliability-diagrams: confidence
    is the probability of the predicted side (max(p, 1-p) on a binary
    outcome), bins are equal width on [0, 1] with the right edge inclusive
    (np.digitize(..., right=True)), and a bin with zero games stays in the
    list at count 0 so a figure can show the gap.

    This is a different view from reliability_diagram above, which bins the
    home probability itself; that one shows home bias, this one is the
    convention ECE is reported in.
    """
    p = np.asarray(p_pred, dtype=np.float64)
    y = np.asarray(y_true_binary)
    predicted = (p > 0.5).astype(np.int32)
    confidences = np.where(predicted == 1, p, 1.0 - p)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(confidences, edges, right=True)
    # shift to zero-based bins and clamp, so a confidence of exactly 0 or 1
    # lands in the first or last bin, matching compute_calibration
    indices = np.clip(indices - 1, 0, n_bins - 1)
    correct = predicted == y.astype(np.int32)

    bins = []
    for bin_index in range(n_bins):
        in_bin = indices == bin_index
        count = int(in_bin.sum())
        bins.append({
            "lower": float(edges[bin_index]),
            "upper": float(edges[bin_index + 1]),
            "count": count,
            "mean_confidence": float(confidences[in_bin].mean()) if count else 0.0,
            "accuracy": float(correct[in_bin].mean()) if count else 0.0,
        })
    return bins


def expected_calibration_error(bins, n_rows):
    """Expected and maximum calibration error from reliability_bins.

    ECE is the count-weighted mean gap between a bin's accuracy and its mean
    confidence; MCE is the largest gap over bins that hold any games. An
    empty bin adds nothing to ECE because its weight (count / n_rows) is 0.
    """
    n_rows = max(n_rows, 1)
    weighted_total = 0.0
    populated_gaps = []
    for b in bins:
        gap = abs(b["accuracy"] - b["mean_confidence"])
        weighted_total += gap * b["count"]
        if b["count"] > 0:
            populated_gaps.append(gap)
    ece = float(weighted_total / n_rows)
    mce = float(max(populated_gaps)) if populated_gaps else 0.0
    return ece, mce


def select_recal_scale(y_true_binary, mu, sigma, grid=None):
    """Choose c in p_home = Phi(mu / (c * sigma)) by validation binary NLL.

    The margin model's sigma is fit to margin residuals, and nothing makes
    that the width that gives calibrated win probabilities. Selecting c on
    the validation season's log loss, never the test seasons', makes the
    calibration step part of the model rather than a post hoc fix. Returns
    the chosen scale and the full table, so an end-of-grid pick is visible.
    """
    if grid is None:
        grid = np.linspace(0.7, 1.5, 33)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    table = []
    best_scale, best_nll = None, float("inf")
    for scale in grid:
        p_home = norm.cdf(mu / (scale * sigma))
        nll = binary_nll(p_home, y_true_binary)
        table.append({"scale": float(scale), "binary_nll": nll})
        if nll < best_nll:
            best_nll, best_scale = nll, float(scale)
    # a NaN NLL never wins the comparison above, so an all-NaN grid would
    # leave no pick; fail here, where the cause is known
    if best_scale is None:
        raise RuntimeError("select_recal_scale: every grid point gave a NaN log loss")
    return best_scale, pd.DataFrame(table)

