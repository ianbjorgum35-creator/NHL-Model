import pytest

from nhl_model.models.poisson import LeagueAverages, TeamRatingInputs, build_game_lambdas

LEAGUE = LeagueAverages(xgf_5v5_per60=2.4, xga_5v5_per60=2.4, pp_xgf_per60=6.0, pk_xga_per60=6.0)


def _avg_team(**overrides) -> TeamRatingInputs:
    base = dict(
        offense_5v5_xgf_per60=2.4, defense_5v5_xga_per60=2.4,
        pp_offense_xgf_per60=6.0, pk_defense_xga_per60=6.0,
        expected_pp_minutes=3.0,
    )
    base.update(overrides)
    return TeamRatingInputs(**base)


def test_two_league_average_teams_have_lambdas_reflecting_only_home_ice():
    home, away = _avg_team(), _avg_team()
    lh, la = build_game_lambdas(home, away, LEAGUE, home_ice_multiplier=1.05)
    assert lh == pytest.approx(la * 1.05, rel=1e-6)


def test_no_home_ice_gives_equal_lambdas_for_equal_teams():
    home, away = _avg_team(), _avg_team()
    lh, la = build_game_lambdas(home, away, LEAGUE, home_ice_multiplier=1.0)
    assert lh == pytest.approx(la, rel=1e-9)


def test_better_offense_increases_lambda():
    strong_offense = _avg_team(offense_5v5_xgf_per60=3.2)
    weak_offense = _avg_team(offense_5v5_xgf_per60=1.8)
    lh_strong, _ = build_game_lambdas(strong_offense, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    lh_weak, _ = build_game_lambdas(weak_offense, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    assert lh_strong > lh_weak


def test_weaker_opponent_defense_increases_lambda():
    leaky_defense_opponent = _avg_team(defense_5v5_xga_per60=3.2)
    stingy_defense_opponent = _avg_team(defense_5v5_xga_per60=1.8)
    lh_vs_leaky, _ = build_game_lambdas(_avg_team(), leaky_defense_opponent, LEAGUE, home_ice_multiplier=1.0)
    lh_vs_stingy, _ = build_game_lambdas(_avg_team(), stingy_defense_opponent, LEAGUE, home_ice_multiplier=1.0)
    assert lh_vs_leaky > lh_vs_stingy


def test_more_expected_pp_time_increases_lambda():
    more_pp = _avg_team(expected_pp_minutes=6.0)
    less_pp = _avg_team(expected_pp_minutes=1.0)
    lh_more, _ = build_game_lambdas(more_pp, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    lh_less, _ = build_game_lambdas(less_pp, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    assert lh_more > lh_less


def test_back_to_back_rest_multiplier_reduces_lambda():
    tired = _avg_team(rest_multiplier=0.9)
    rested = _avg_team(rest_multiplier=1.0)
    lh_tired, _ = build_game_lambdas(tired, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    lh_rested, _ = build_game_lambdas(rested, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    assert lh_tired < lh_rested


def test_lambda_floor_prevents_zero_or_negative():
    terrible = _avg_team(offense_5v5_xgf_per60=0.0001, expected_pp_minutes=0.0)
    lh, _ = build_game_lambdas(terrible, _avg_team(), LEAGUE, home_ice_multiplier=1.0)
    assert lh > 0
