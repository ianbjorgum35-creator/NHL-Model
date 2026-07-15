"""Scoring-rule and calibration metrics for evaluating probability
forecasts (Step 15/16). Kept dependency-light (numpy only) since these are
called across every walk-forward fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def log_loss(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p_pred, eps, 1 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    return float(np.mean((p - y) ** 2))


@dataclass
class CalibrationBin:
    bin_low: float
    bin_high: float
    n: int
    mean_predicted: float
    observed_rate: float


def calibration_curve(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> list[CalibrationBin]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        n = int(mask.sum())
        bins.append(CalibrationBin(
            bin_low=float(lo), bin_high=float(hi), n=n,
            mean_predicted=float(p[mask].mean()) if n else float("nan"),
            observed_rate=float(y[mask].mean()) if n else float("nan"),
        ))
    return bins


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean absolute gap between predicted and observed rate across
    bins - a single number summarizing the reliability curve (Step 15/16)."""
    bins = calibration_curve(y_true, p_pred, n_bins)
    total_n = sum(b.n for b in bins)
    if total_n == 0:
        return float("nan")
    weighted_gap = sum(b.n * abs(b.mean_predicted - b.observed_rate) for b in bins if b.n > 0)
    return weighted_gap / total_n


def poisson_deviance(y_true: np.ndarray, y_pred_mean: np.ndarray, eps: float = 1e-9) -> float:
    """Mean Poisson deviance between observed goal counts and predicted
    lambda - the count-model analogue of log loss, for evaluating
    lambda_home/lambda_away directly rather than a derived win probability."""
    y = np.asarray(y_true, dtype=float)
    mu = np.clip(np.asarray(y_pred_mean, dtype=float), eps, None)
    # y*log(y/mu) is defined as 0 at y=0 by convention.
    log_term = np.where(y > 0, y * np.log(np.clip(y, eps, None) / mu), 0.0)
    deviance = 2.0 * (log_term - (y - mu))
    return float(np.mean(deviance))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))
