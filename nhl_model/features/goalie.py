"""Goalie features: rolling GSAx with heavy, sample-size-aware regression.

Per Step 3/Step 8: goaltending is modeled independently of team defense, and
small samples need substantial shrinkage toward the league mean - there is
no "hot hand" signal to chase in the last handful of starts. This module
only produces the rolling/regressed rate; combining it with start
probability into a matchup-level goalie rating happens in ratings/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_COL = "goalie_id"


def _shifted_rolling_sum(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    return df.groupby(GROUP_COL, sort=False)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).sum()
    )


def _shifted_game_count(df: pd.DataFrame, window: int) -> pd.Series:
    return df.groupby(GROUP_COL, sort=False)["game_id"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).count()
    )


def add_pregame_goalie_features(
    goalie_games: pd.DataFrame,
    window_games: int = 40,
    league_avg_gsax_per60: float = 0.0,
    regression_prior_games: int = 150,
) -> pd.DataFrame:
    """Compute leakage-safe, regressed GSAx/60 per goalie.

    `regression_prior_games` pseudo-games of league-average performance are
    blended in; a goalie with fewer than that many career appearances gets
    shrunk substantially toward league average, per Step 3's "the smaller
    the sample, the more regression it needs."
    """
    required = {"goalie_id", "game_id", "game_date", "toi_seconds", "shots_faced", "goals_against", "xga", "rest_days"}
    missing = required - set(goalie_games.columns)
    if missing:
        raise ValueError(f"goalie_games frame is missing required columns: {missing}")

    out = goalie_games.sort_values(["goalie_id", "game_date", "game_id"]).reset_index(drop=True).copy()
    out["games_played_prior"] = _shifted_game_count(out, window_games)
    out["toi_roll"] = _shifted_rolling_sum(out, "toi_seconds", window_games).replace(0, np.nan)
    out["xga_roll"] = _shifted_rolling_sum(out, "xga", window_games)
    out["ga_roll"] = _shifted_rolling_sum(out, "goals_against", window_games)
    out["shots_faced_roll"] = _shifted_rolling_sum(out, "shots_faced", window_games)

    out["gsax_roll"] = out["xga_roll"] - out["ga_roll"]
    out["gsax_per60_observed"] = out["gsax_roll"] / out["toi_roll"] * 3600.0

    shrinkage = out["games_played_prior"].fillna(0) / (out["games_played_prior"].fillna(0) + regression_prior_games)
    out["gsax_per60_regressed"] = (
        shrinkage * out["gsax_per60_observed"].fillna(league_avg_gsax_per60)
        + (1 - shrinkage) * league_avg_gsax_per60
    )

    # Workload/rest (games_last_7d, games_last_14d, rest_days) are computed at
    # ingest time in goalie_games and passed through untouched here - they
    # are context features, not talent signals, so no regression applies.

    return out
