"""Walk-forward evaluation harness (Step 15).

Never randomly splits games. Games are evaluated strictly in chronological
order: everything before a cutoff is "trainable" state (already reflected in
the leakage-safe rolling features), everything after is a held-out block to
score, then the cutoff advances. A `predict_fn` is injected so this harness
is agnostic to which model produced the probability - it can wrap the
league-average baseline, the Elo/result-based baseline, or the full Poisson
+ Monte Carlo pipeline identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from nhl_model.backtest.metrics import (
    brier_score, expected_calibration_error, log_loss, mean_absolute_error, root_mean_squared_error,
)


@dataclass
class FoldResult:
    fold_index: int
    cutoff_date: str
    n_test_games: int
    predictions: np.ndarray
    outcomes: np.ndarray


@dataclass
class WalkForwardReport:
    n_folds: int
    n_games: int
    log_loss: float
    brier_score: float
    calibration_error: float
    predictions: np.ndarray
    outcomes: np.ndarray
    fold_results: list[FoldResult]


def chronological_folds(
    games: pd.DataFrame,
    date_col: str = "game_date",
    min_train_games: int = 200,
    block_size: int = 50,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, int]]:
    """Yield (train_df, test_block_df, fold_index) tuples with an expanding
    training window and a fixed-size chronological test block, per Step 15's
    train -> predict next block -> advance -> repeat procedure.
    """
    ordered = games.sort_values(date_col).reset_index(drop=True)
    n = len(ordered)
    fold_index = 0
    start = min_train_games
    while start < n:
        end = min(start + block_size, n)
        yield ordered.iloc[:start], ordered.iloc[start:end], fold_index
        start = end
        fold_index += 1


def run_walk_forward(
    games: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame, pd.Series], float],
    outcome_col: str,
    date_col: str = "game_date",
    min_train_games: int = 200,
    block_size: int = 50,
    n_calibration_bins: int = 10,
) -> WalkForwardReport:
    """predict_fn(train_df, test_row) -> predicted probability of outcome_col == 1
    for that single game, using only information in train_df (games strictly
    before test_row's block) plus whatever pregame context test_row carries.
    """
    fold_results: list[FoldResult] = []
    all_preds: list[float] = []
    all_outcomes: list[float] = []

    for train_df, test_df, fold_index in chronological_folds(games, date_col, min_train_games, block_size):
        preds = np.array([predict_fn(train_df, row) for _, row in test_df.iterrows()])
        outcomes = test_df[outcome_col].to_numpy(dtype=float)
        fold_results.append(FoldResult(
            fold_index=fold_index,
            cutoff_date=str(train_df[date_col].iloc[-1]) if len(train_df) else "",
            n_test_games=len(test_df),
            predictions=preds,
            outcomes=outcomes,
        ))
        all_preds.extend(preds.tolist())
        all_outcomes.extend(outcomes.tolist())

    preds_arr = np.array(all_preds)
    outcomes_arr = np.array(all_outcomes)

    return WalkForwardReport(
        n_folds=len(fold_results),
        n_games=len(preds_arr),
        log_loss=log_loss(outcomes_arr, preds_arr),
        brier_score=brier_score(outcomes_arr, preds_arr),
        calibration_error=expected_calibration_error(outcomes_arr, preds_arr, n_calibration_bins),
        predictions=preds_arr,
        outcomes=outcomes_arr,
        fold_results=fold_results,
    )


def compare_to_baseline(challenger: WalkForwardReport, baseline: WalkForwardReport) -> dict[str, float]:
    """Step 10/19: the advanced model must beat the baseline out-of-sample,
    not just fit history better - this returns the deltas (negative = the
    challenger is better, since lower log loss/Brier/calibration error is better).
    """
    return {
        "log_loss_delta": challenger.log_loss - baseline.log_loss,
        "brier_score_delta": challenger.brier_score - baseline.brier_score,
        "calibration_error_delta": challenger.calibration_error - baseline.calibration_error,
    }


def score_totals(y_true_totals: np.ndarray, y_pred_totals: np.ndarray) -> dict[str, float]:
    return {
        "mae": mean_absolute_error(y_true_totals, y_pred_totals),
        "rmse": root_mean_squared_error(y_true_totals, y_pred_totals),
    }
