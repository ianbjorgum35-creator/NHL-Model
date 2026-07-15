import numpy as np
import pytest

from nhl_model.backtest.metrics import (
    brier_score, expected_calibration_error, log_loss, mean_absolute_error,
    poisson_deviance, root_mean_squared_error,
)


def test_log_loss_perfect_predictions_near_zero():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.999, 0.001, 0.999, 0.001])
    assert log_loss(y, p) < 0.01


def test_log_loss_penalizes_confident_wrong_predictions_heavily():
    y = np.array([1, 0])
    confident_wrong = log_loss(y, np.array([0.01, 0.99]))
    unsure = log_loss(y, np.array([0.5, 0.5]))
    assert confident_wrong > unsure


def test_brier_score_matches_hand_calculation():
    y = np.array([1, 0])
    p = np.array([0.7, 0.3])
    assert brier_score(y, p) == pytest.approx(((0.7 - 1) ** 2 + (0.3 - 0) ** 2) / 2)


def test_perfectly_calibrated_predictions_have_low_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=20000)
    y = (rng.uniform(0, 1, size=20000) < p).astype(float)
    assert expected_calibration_error(y, p, n_bins=10) < 0.02


def test_badly_calibrated_predictions_have_high_ece():
    # Model always says 90% confident home win, but home only wins 50% of
    # the time - this should be flagged as poorly calibrated.
    y = np.array([1, 0] * 500, dtype=float)
    p = np.full(1000, 0.9)
    assert expected_calibration_error(y, p, n_bins=10) > 0.3


def test_poisson_deviance_zero_for_perfect_prediction():
    y = np.array([2.0, 3.0, 1.0])
    assert poisson_deviance(y, y) == pytest.approx(0.0, abs=1e-9)


def test_poisson_deviance_positive_for_imperfect_prediction():
    y = np.array([2.0, 3.0, 1.0])
    mu = np.array([2.5, 2.5, 2.5])
    assert poisson_deviance(y, mu) > 0


def test_mae_and_rmse_match_hand_calculation():
    y = np.array([3.0, 5.0])
    pred = np.array([4.0, 4.0])
    assert mean_absolute_error(y, pred) == pytest.approx(1.0)
    assert root_mean_squared_error(y, pred) == pytest.approx(1.0)
