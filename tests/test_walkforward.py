import numpy as np
import pandas as pd
import pytest

from nhl_model.backtest.walkforward import chronological_folds, compare_to_baseline, run_walk_forward


def _synthetic_games(n=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 1, size=n)  # a "true" latent home-strength signal
    home_win = (rng.uniform(0, 1, size=n) < (1 / (1 + np.exp(-strength)))).astype(int)
    return pd.DataFrame({
        "game_date": pd.date_range("2025-10-01", periods=n, freq="D"),
        "home_strength_signal": strength,
        "home_win": home_win,
    })


def test_chronological_folds_never_look_ahead():
    games = _synthetic_games()
    for train_df, test_df, _ in chronological_folds(games, min_train_games=100, block_size=40):
        assert train_df["game_date"].max() < test_df["game_date"].min()


def test_chronological_folds_cover_all_games_after_min_train():
    games = _synthetic_games(n=250)
    total_test_games = sum(len(test_df) for _, test_df, _ in chronological_folds(games, min_train_games=100, block_size=50))
    assert total_test_games == 150


def test_informed_model_beats_coinflip_baseline_out_of_sample():
    games = _synthetic_games(n=400)

    def coinflip_predict(_train_df, _row):
        return 0.5

    def informed_predict(_train_df, row):
        return float(1 / (1 + np.exp(-row["home_strength_signal"])))

    baseline = run_walk_forward(games, coinflip_predict, outcome_col="home_win", min_train_games=100, block_size=50)
    challenger = run_walk_forward(games, informed_predict, outcome_col="home_win", min_train_games=100, block_size=50)

    deltas = compare_to_baseline(challenger, baseline)
    assert deltas["log_loss_delta"] < 0  # lower log loss = better
    assert deltas["brier_score_delta"] < 0


def test_walk_forward_report_predictions_length_matches_outcomes():
    games = _synthetic_games(n=200)
    report = run_walk_forward(games, lambda _t, _r: 0.5, outcome_col="home_win", min_train_games=100, block_size=25)
    assert len(report.predictions) == len(report.outcomes) == report.n_games
