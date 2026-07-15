"""Special-teams features: PP/PK rates plus penalty draw/take tendencies.

These read the same leakage-safe rolling output as
features/rolling.add_pregame_rolling_features (strength_state in {"pp",
"pk"}) and combine both teams' tendencies into matchup-level expected
power-play time, since a strong power play is only as valuable as the
number of opportunities the matchup is likely to generate (Step 4).
"""

from __future__ import annotations

import pandas as pd


def pp_pk_ratings(pregame_features: pd.DataFrame) -> pd.DataFrame:
    """Slice the rolling-feature frame down to one row per team/game with
    its power-play offense and penalty-kill defense rates.
    """
    pp = pregame_features[pregame_features["strength_state"] == "pp"][
        ["team_id", "game_id", "game_date", "xgf_per60_roll", "xgf_per60_ewma", "cf_per60_roll"]
    ].rename(columns={
        "xgf_per60_roll": "pp_xgf_per60_roll",
        "xgf_per60_ewma": "pp_xgf_per60_ewma",
        "cf_per60_roll": "pp_cf_per60_roll",
    })
    pk = pregame_features[pregame_features["strength_state"] == "pk"][
        ["team_id", "game_id", "game_date", "xga_per60_roll", "xga_per60_ewma", "ca_per60_roll"]
    ].rename(columns={
        "xga_per60_roll": "pk_xga_per60_roll",
        "xga_per60_ewma": "pk_xga_per60_ewma",
        "ca_per60_roll": "pk_ca_per60_roll",
    })
    return pp.merge(pk, on=["team_id", "game_id", "game_date"], how="outer")


def expected_power_play_time(
    home_penalties_drawn_per60: float,
    away_penalties_taken_per60: float,
    away_penalties_drawn_per60: float,
    home_penalties_taken_per60: float,
    avg_pp_minutes_per_penalty: float = 1.7,
) -> tuple[float, float]:
    """Rough expected PP minutes per team from penalty draw/take tendencies.

    Blends each team's drawing rate with the opponent's taking rate rather
    than using either alone, since a penalty-prone opponent matters more
    against a team that draws a lot of penalties (Step 4).
    """
    home_pp_rate = (home_penalties_drawn_per60 + away_penalties_taken_per60) / 2.0
    away_pp_rate = (away_penalties_drawn_per60 + home_penalties_taken_per60) / 2.0
    home_pp_minutes = home_pp_rate * avg_pp_minutes_per_penalty * (60.0 / 60.0)
    away_pp_minutes = away_pp_rate * avg_pp_minutes_per_penalty * (60.0 / 60.0)
    return home_pp_minutes, away_pp_minutes
