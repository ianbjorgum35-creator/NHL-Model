"""Builds lambda_home / lambda_away (expected regulation goals) from team
ratings and matchup context.

Combines strength states separately (Step 2/Step 11) rather than one blended
number: a 5v5 component (offense-vs-defense, log-linear/multiplicative like a
standard soccer-style attack/defense model) plus a power-play component per
team, using each team's own expected PP minutes in this specific matchup
(features/special_teams.expected_power_play_time). Home ice, rest, and
shooting-talent adjustments are then applied as explicit, separately-named
multipliers so each can be validated/refit independently (Step 9) instead of
being baked into one opaque coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_5V5_MINUTES_PER_GAME = 55.0  # ~60 min game minus average PP/PK/other-EN time


@dataclass
class TeamRatingInputs:
    offense_5v5_xgf_per60: float
    defense_5v5_xga_per60: float
    pp_offense_xgf_per60: float
    pk_defense_xga_per60: float
    expected_pp_minutes: float
    shooting_talent_goals_above_expected_per60: float = 0.0  # heavily regressed; 0 = pure xG shooter
    rest_multiplier: float = 1.0  # e.g. 0.97 for back-to-back; validated, not assumed


@dataclass
class LeagueAverages:
    xgf_5v5_per60: float
    xga_5v5_per60: float
    pp_xgf_per60: float
    pk_xga_per60: float


def _5v5_component(offense: TeamRatingInputs, defense_opp: TeamRatingInputs, league: LeagueAverages, minutes: float) -> float:
    attack_strength = offense.offense_5v5_xgf_per60 / league.xgf_5v5_per60
    defense_weakness = defense_opp.defense_5v5_xga_per60 / league.xga_5v5_per60
    expected_rate_per60 = league.xgf_5v5_per60 * attack_strength * defense_weakness
    return expected_rate_per60 * (minutes / 60.0)


def _pp_component(offense: TeamRatingInputs, defense_opp: TeamRatingInputs, league: LeagueAverages) -> float:
    if offense.expected_pp_minutes <= 0:
        return 0.0
    pp_strength = offense.pp_offense_xgf_per60 / league.pp_xgf_per60
    pk_weakness = defense_opp.pk_defense_xga_per60 / league.pk_xga_per60
    expected_rate_per60 = league.pp_xgf_per60 * pp_strength * pk_weakness
    return expected_rate_per60 * (offense.expected_pp_minutes / 60.0)


def _finishing_adjustment(team: TeamRatingInputs, xg_component: float, minutes_played: float) -> float:
    """Add heavily-regressed shooting-talent goals above/below expected,
    scaled to the minutes actually being projected in this component."""
    if minutes_played <= 0:
        return xg_component
    return xg_component + team.shooting_talent_goals_above_expected_per60 * (minutes_played / 60.0)


def build_game_lambdas(
    home: TeamRatingInputs,
    away: TeamRatingInputs,
    league: LeagueAverages,
    *,
    home_ice_multiplier: float = 1.05,
    minutes_5v5: float = DEFAULT_5V5_MINUTES_PER_GAME,
) -> tuple[float, float]:
    """Returns (lambda_home, lambda_away): expected regulation goals."""
    home_5v5 = _5v5_component(home, away, league, minutes_5v5)
    away_5v5 = _5v5_component(away, home, league, minutes_5v5)

    home_pp = _pp_component(home, away, league)
    away_pp = _pp_component(away, home, league)

    home_5v5 = _finishing_adjustment(home, home_5v5, minutes_5v5)
    away_5v5 = _finishing_adjustment(away, away_5v5, minutes_5v5)
    home_pp = _finishing_adjustment(home, home_pp, home.expected_pp_minutes)
    away_pp = _finishing_adjustment(away, away_pp, away.expected_pp_minutes)

    lambda_home = (home_5v5 + home_pp) * home_ice_multiplier * home.rest_multiplier
    lambda_away = (away_5v5 + away_pp) * away.rest_multiplier

    return max(lambda_home, 0.05), max(lambda_away, 0.05)
