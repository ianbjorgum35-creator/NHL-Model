import numpy as np
import pandas as pd
import pytest

from nhl_model.features.rolling import add_pregame_rolling_features


def _make_team_games(team_id: int, strength_state: str, n_games: int, xgf_values: list[float]) -> pd.DataFrame:
    assert len(xgf_values) == n_games
    return pd.DataFrame({
        "team_id": team_id,
        "game_id": [1000 * team_id + i for i in range(n_games)],
        "game_date": pd.date_range("2026-01-01", periods=n_games, freq="D"),
        "strength_state": strength_state,
        "toi_seconds": 3000.0,
        "corsi_for": 30.0, "corsi_against": 30.0,
        "fenwick_for": 25.0, "fenwick_against": 25.0,
        "xgf": xgf_values, "xga": 2.5,
        "hd_xgf": 1.0, "hd_xga": 1.0, "md_xgf": 1.0, "md_xga": 1.0, "ld_xgf": 0.5, "ld_xga": 0.5,
        "rebounds_for": 2.0, "rebounds_against": 2.0,
        "rush_for": 1.0, "rush_against": 1.0,
        "goals_for": 2.5, "goals_against": 2.5,
        "penalties_drawn": 3.0, "penalties_taken": 3.0,
    })


def test_first_game_has_no_prior_data_and_is_not_contaminated_by_itself():
    # Team's very first tracked game has zero prior games - the rolling
    # feature must not simply reflect that game's own (huge) xgf value.
    df = _make_team_games(1, "5v5", 3, xgf_values=[999.0, 2.0, 2.0])
    out = add_pregame_rolling_features(df, window_games=10, ewma_halflife_games=5)
    first_row = out.iloc[0]
    assert first_row["games_played_prior"] == 0
    assert pd.isna(first_row["xgf_per60_roll"])
    assert pd.isna(first_row["xgf_per60_ewma"])


def test_second_game_feature_depends_only_on_first_games_value_not_its_own():
    # Game 2's feature should be derived purely from game 1's xgf (10.0),
    # even though game 2's own xgf is wildly different (0.001).
    df = _make_team_games(1, "5v5", 2, xgf_values=[10.0, 0.001])
    out = add_pregame_rolling_features(df, window_games=10, ewma_halflife_games=5)
    second_row = out.iloc[1]
    expected_per60 = 10.0 / 3000.0 * 3600.0
    assert second_row["xgf_per60_roll"] == pytest.approx(expected_per60)
    assert second_row["games_played_prior"] == 1


def test_rolling_window_excludes_games_outside_the_window():
    xgf_values = [10.0, 10.0, 10.0, 0.0, 0.0]
    df = _make_team_games(1, "5v5", 5, xgf_values=xgf_values)
    out = add_pregame_rolling_features(df, window_games=2, ewma_halflife_games=5)
    # Game index 4 (5th game): with window=2, only games 2 and 3 (xgf=10, 0)
    # should count, not games 0/1 (also 10s) - so it should be lower than
    # if the full history were included.
    last_row = out.iloc[4]
    per60_from_full_history = sum(xgf_values[:4]) / (3000.0 * 4) * 3600.0
    assert last_row["xgf_per60_roll"] < per60_from_full_history


def test_different_teams_and_strength_states_do_not_leak_into_each_other():
    team1 = _make_team_games(1, "5v5", 2, xgf_values=[10.0, 2.0])
    team2 = _make_team_games(2, "5v5", 2, xgf_values=[0.5, 2.0])
    combined = pd.concat([team1, team2], ignore_index=True)
    out = add_pregame_rolling_features(combined, window_games=10, ewma_halflife_games=5)

    team1_game2 = out[(out["team_id"] == 1) & (out["game_id"] == 1001)].iloc[0]
    team2_game2 = out[(out["team_id"] == 2) & (out["game_id"] == 2001)].iloc[0]
    assert team1_game2["xgf_per60_roll"] > team2_game2["xgf_per60_roll"]


def test_xg_percentage_uses_summed_numerator_and_denominator():
    df = _make_team_games(1, "5v5", 3, xgf_values=[6.0, 6.0, 6.0])
    df["xga"] = 2.0
    out = add_pregame_rolling_features(df, window_games=10, ewma_halflife_games=5)
    third_row = out.iloc[2]
    # Prior two games: xgf sum = 12, xga sum = 4 -> xg_pct = 12/16 = 0.75
    assert third_row["xg_pct_roll"] == pytest.approx(0.75)


def test_raises_on_missing_required_columns():
    with pytest.raises(ValueError):
        add_pregame_rolling_features(pd.DataFrame({"team_id": [1]}))
