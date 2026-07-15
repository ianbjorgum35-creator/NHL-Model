import pandas as pd
import pytest

from nhl_model.ingest.moneypuck import aggregate_team_game_from_shots


def _synthetic_shots() -> pd.DataFrame:
    # One game, 5v5 only: HOME takes 3 attempts (1 goal), AWAY takes 2 (0 goals).
    rows = [
        # game_id, team, event, xGoal, danger inputs, skaters, empty net, rebound/rush
        (1, "HOME", "GOAL", 0.30, 5, 5, 0, 0, 0, 0),
        (1, "HOME", "SHOT", 0.05, 5, 5, 0, 0, 1, 0),
        (1, "HOME", "MISS", 0.02, 5, 5, 0, 0, 0, 1),
        (1, "AWAY", "SHOT", 0.04, 5, 5, 0, 0, 0, 0),
        (1, "AWAY", "BLOCK", 0.03, 5, 5, 0, 0, 0, 0),
    ]
    df = pd.DataFrame(rows, columns=[
        "game_id", "team", "event", "xGoal", "homeSkatersOnIce", "awaySkatersOnIce",
        "homeEmptyNet", "awayEmptyNet", "shotRebound", "shotRush",
    ])
    df["season"] = "2025"
    df["homeTeamCode"] = "HOM"
    df["awayTeamCode"] = "AWY"
    df["isPlayoffGame"] = 0
    df["period"] = 1
    df["time"] = 100
    df["shotDistance"] = 20.0
    df["shotAngle"] = 10.0
    df["shotType"] = "wrist"
    df["shooterPlayerId"] = 1
    df["goalieIdForShot"] = 2
    return df


def test_aggregate_produces_symmetric_for_against_rows():
    df = _synthetic_shots()
    agg = aggregate_team_game_from_shots(df)
    home_row = agg[agg["team_code"] == "HOM"].iloc[0]
    away_row = agg[agg["team_code"] == "AWY"].iloc[0]

    assert home_row["strength_state"] == "5v5"
    assert home_row["corsi_for"] == 3
    assert home_row["fenwick_for"] == 3  # GOAL + SHOT + MISS are all unblocked
    assert home_row["goals_for"] == 1
    assert home_row["xgf"] == pytest.approx(0.37, abs=1e-9)

    # Home's "against" numbers must equal away's "for" numbers, and vice versa.
    assert home_row["corsi_against"] == away_row["corsi_for"]
    assert home_row["xga"] == away_row["xgf"]
    assert away_row["goals_against"] == home_row["goals_for"]
