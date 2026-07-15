"""Opponent-adjusted, regressed team ratings built on top of the leakage-safe
rolling features.

Design (Step 8): each team-game's pregame rolling rate (from
features/rolling.py) is (1) opponent-adjusted by comparing it against the
rolling strength of the specific opponents actually faced, then (2) shrunk
toward the league average by sample size, using more shrinkage for
low-sample states (PP/PK) than for 5v5 (config.REGRESSION_PRIOR_GAMES).

This is a single-pass opponent adjustment (not a fully simultaneous
Bayesian/ridge solve) - a deliberate scope cut for the "functional minimum"
model. It corrects the large, obvious bias of "great offense vs. a sieve"
without requiring an iterative solver; a hierarchical/ridge approach is a
natural Version 3 upgrade (see README).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nhl_model.config import REGRESSION_PRIOR_GAMES


def _shrink(observed: pd.Series, n_games: pd.Series, league_avg: float, prior_games: int) -> pd.Series:
    n = n_games.fillna(0.0)
    weight = n / (n + prior_games)
    return weight * observed.fillna(league_avg) + (1 - weight) * league_avg


def opponent_adjust(
    team_rolling: pd.DataFrame,
    rate_col: str,
    opponent_rate_col: str,
    league_avg: float,
) -> pd.Series:
    """Adjust `rate_col` (e.g. a team's 5v5 xGF/60) by the strength of the
    specific opponent faced in `opponent_rate_col` (that opponent's own
    pregame 5v5 xGA/60 rolling rate, joined onto the same game row).

    A team facing weak defenses (high xGA/60 allowed) has its offensive
    rate discounted toward league average; facing strong defenses inflates
    it. Both `rate_col` and `opponent_rate_col` must already be pregame
    (shifted) values - see features/rolling.py.
    """
    opp = team_rolling[opponent_rate_col].replace(0, np.nan)
    factor = league_avg / opp
    factor = factor.clip(lower=0.5, upper=2.0)  # guard against extreme small-sample opponent rates
    return team_rolling[rate_col] * factor.fillna(1.0)


def build_5v5_ratings(
    pregame_5v5: pd.DataFrame,
    opponent_5v5: pd.DataFrame,
    league_avg_xgf_per60: float,
    league_avg_xga_per60: float,
) -> pd.DataFrame:
    """pregame_5v5: one row per (team_id, game_id) with that team's own
    pregame 5v5 rolling features. opponent_5v5: the same frame, but keyed so
    each game row also carries the *opponent's* pregame 5v5 features
    (typically produced by merging pregame_5v5 with itself on game_id where
    team_id differs, upstream of this function).
    """
    merged = pregame_5v5.merge(
        opponent_5v5[["game_id", "team_id", "xgf_per60_roll", "xga_per60_roll"]],
        on="game_id", suffixes=("", "_opp"),
    )
    merged = merged[merged["team_id"] != merged["team_id_opp"]].copy()

    merged["offense_adj"] = opponent_adjust(merged, "xgf_per60_roll", "xga_per60_roll_opp", league_avg_xgf_per60)
    merged["defense_adj"] = opponent_adjust(merged, "xga_per60_roll", "xgf_per60_roll_opp", league_avg_xga_per60)

    merged["offense_rating"] = _shrink(
        merged["offense_adj"], merged["games_played_prior"], league_avg_xgf_per60, REGRESSION_PRIOR_GAMES["5v5_offense"]
    )
    merged["defense_rating"] = _shrink(
        merged["defense_adj"], merged["games_played_prior"], league_avg_xga_per60, REGRESSION_PRIOR_GAMES["5v5_defense"]
    )
    return merged[["team_id", "game_id", "game_date", "offense_rating", "defense_rating"]]


def build_special_teams_ratings(
    pp_pk: pd.DataFrame,
    league_avg_pp_xgf_per60: float,
    league_avg_pk_xga_per60: float,
) -> pd.DataFrame:
    out = pp_pk.copy()
    out["pp_offense_rating"] = _shrink(
        out["pp_xgf_per60_roll"], out.get("pp_games_played_prior", pd.Series(0, index=out.index)),
        league_avg_pp_xgf_per60, REGRESSION_PRIOR_GAMES["power_play"],
    )
    out["pk_defense_rating"] = _shrink(
        out["pk_xga_per60_roll"], out.get("pk_games_played_prior", pd.Series(0, index=out.index)),
        league_avg_pk_xga_per60, REGRESSION_PRIOR_GAMES["penalty_kill"],
    )
    return out[["team_id", "game_id", "game_date", "pp_offense_rating", "pk_defense_rating"]]
