"""Source-benchmark scores for AirfRANS and the PLAID fluids sets.

AirfRANS ranks Spearman correlation on the force coefficients, then relative
error, then field MSE. PLAID ranks total_error, the mean of relative RMSEs.
Neither number is an R². These functions are the ones the eval runner and the
workstation rescore share.
"""

from __future__ import annotations

import math

import numpy as np


def _finite_pair(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if truth.shape != pred.shape or truth.size == 0:
        return np.array([]), np.array([])
    ok = np.isfinite(truth) & np.isfinite(pred)
    return truth[ok], pred[ok]


def spearman(truth: np.ndarray, pred: np.ndarray) -> float:
    """Pearson correlation of average ranks. Ties share a rank."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size < 2:
        return float("nan")

    def rank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(values.size, dtype=np.float64)
        sorted_values = values[order]
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and sorted_values[end] == sorted_values[start]:
                end += 1
            # Average of the 1-based positions in this tie group.
            average = 0.5 * (start + 1 + end)
            ranks[order[start:end]] = average
            start = end
        return ranks

    rt = rank(truth)
    rp = rank(pred)
    if float(np.std(rt)) == 0 or float(np.std(rp)) == 0:
        return float("nan")
    return float(np.corrcoef(rt, rp)[0, 1])


def relative_errors(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """|pred − truth| / |truth|. Cases with a zero truth are dropped."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size == 0:
        return np.array([])
    denom = np.abs(truth)
    ok = denom > 0
    if not np.any(ok):
        return np.array([])
    return np.abs(pred[ok] - truth[ok]) / denom[ok]


def relative_error_stats(truth: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Mean and sample standard deviation of the relative error."""
    errors = relative_errors(truth, pred)
    if errors.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(errors))
    if errors.size < 2:
        return mean, float("nan")
    return mean, float(np.std(errors, ddof=1))


def scalar_r2(truth: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination across cases. Negative when the fit loses to the mean."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size < 2:
        return float("nan")
    ss_tot = float(np.sum((truth - float(truth.mean())) ** 2))
    if ss_tot <= 0:
        return float("nan")
    ss_res = float(np.sum((truth - pred) ** 2))
    return 1.0 - ss_res / ss_tot


def scalar_mae(truth: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute error across cases."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size == 0:
        return float("nan")
    return float(np.mean(np.abs(truth - pred)))


def scalar_rrmse(truth: np.ndarray, pred: np.ndarray) -> float:
    """PLAID scalar relative RMSE. RMS of (pred − truth) / truth."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size == 0:
        return float("nan")
    denom = np.abs(truth)
    ok = denom > 0
    if not np.any(ok):
        return float("nan")
    ratio = (pred[ok] - truth[ok]) / truth[ok]
    return float(math.sqrt(np.mean(ratio**2)))


def case_field_ratio(truth: np.ndarray, pred: np.ndarray) -> float:
    """One case's contribution to field RRMSE: mean square error / peak²."""
    truth, pred = _finite_pair(truth, pred)
    if truth.size == 0:
        return float("nan")
    peak = float(np.max(np.abs(truth)))
    if peak <= 0:
        return float("nan")
    mse = float(np.mean((truth - pred) ** 2))
    return mse / (peak * peak)


def field_rrmse(case_ratios: list[float]) -> float:
    """Square root of the mean of the per-case ratios. Lower is better."""
    values = [v for v in case_ratios if v == v]
    if not values:
        return float("nan")
    return float(math.sqrt(float(np.mean(values))))


def masked_mse(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    mask = np.asarray(mask).ravel().astype(bool)
    if truth.shape != pred.shape or truth.shape != mask.shape:
        return float("nan")
    if not np.any(mask):
        return float("nan")
    err = truth[mask] - pred[mask]
    ok = np.isfinite(err)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(err[ok] ** 2))


def total_error(component_rrmse: list[float]) -> float:
    """Unweighted mean of the published RRMSEs. Lower is better."""
    values = [v for v in component_rrmse if v == v]
    if not values:
        return float("nan")
    return float(np.mean(values))


def mean_accuracy(truth: np.ndarray, pred: np.ndarray) -> float:
    """Site scalar accuracy: mean of max(0, 1 − |pred − truth| / |truth|)."""
    errors = relative_errors(truth, pred)
    if errors.size == 0:
        return float("nan")
    return float(np.mean(np.maximum(0.0, 1.0 - errors)))
