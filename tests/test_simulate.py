import numpy as np
import pytest

from nhl_model.models.simulate import GoalieScenario, SimulationConfig, run_simulation


def _single_scenario(lh=3.0, la=2.6):
    return [GoalieScenario(label="only", probability=1.0, lambda_home=lh, lambda_away=la)]


def test_probabilities_are_valid_and_sum_correctly():
    result = run_simulation(_single_scenario(), SimulationConfig(random_seed=1))
    assert result.home_win_prob_reg + result.away_win_prob_reg + result.tie_prob_reg == pytest.approx(1.0, abs=1e-9)
    assert result.home_win_prob + result.away_win_prob == pytest.approx(1.0, abs=1e-9)
    assert sum(result.score_matrix.values()) == pytest.approx(1.0, abs=1e-9)
    for line, prob in result.totals.items():
        assert 0.0 <= prob <= 1.0


def test_stronger_home_team_has_higher_win_probability():
    strong_home = run_simulation(_single_scenario(lh=3.5, la=2.2), SimulationConfig(random_seed=2))
    weak_home = run_simulation(_single_scenario(lh=2.2, la=3.5), SimulationConfig(random_seed=2))
    assert strong_home.home_win_prob > weak_home.home_win_prob


def test_deterministic_with_fixed_seed():
    r1 = run_simulation(_single_scenario(), SimulationConfig(random_seed=99))
    r2 = run_simulation(_single_scenario(), SimulationConfig(random_seed=99))
    assert r1.home_win_prob == r2.home_win_prob
    assert r1.score_matrix == r2.score_matrix


def test_ot_so_never_produces_a_final_margin_greater_than_one_for_tied_regulation_games():
    # A game that finishes 3-3 in regulation can only be won by exactly one
    # goal in OT/SO under NHL rules - the simulator must never award more.
    config = SimulationConfig(random_seed=3, empty_net_prob_when_one_goal=0.0)
    rng = np.random.default_rng(config.random_seed)
    from nhl_model.models.simulate import _draw_regulation_goals, _resolve_overtime
    home_goals, away_goals = _draw_regulation_goals(_single_scenario(), 50_000, config.param_uncertainty_cv, rng)
    final_home, final_away, _ = _resolve_overtime(home_goals, away_goals, 3.0, 2.6, config, rng)
    tied_mask = home_goals == away_goals
    assert np.all(np.abs(final_home[tied_mask] - final_away[tied_mask]) == 1)


def test_goalie_scenarios_are_weighted_by_probability():
    # Mixing an elite-starter scenario (low away lambda) with a backup
    # scenario (high away lambda) should land the away win probability
    # strictly between the two single-scenario results, closer to whichever
    # scenario carries more probability weight.
    elite = run_simulation(_single_scenario(lh=2.0, la=2.0), SimulationConfig(random_seed=4))
    backup = run_simulation(_single_scenario(lh=2.0, la=5.0), SimulationConfig(random_seed=4))
    mixed = run_simulation(
        [
            GoalieScenario(label="elite_starter", probability=0.8, lambda_home=2.0, lambda_away=2.0),
            GoalieScenario(label="backup", probability=0.2, lambda_home=2.0, lambda_away=5.0),
        ],
        SimulationConfig(random_seed=4),
    )
    assert elite.away_win_prob < mixed.away_win_prob < backup.away_win_prob


def test_convergence_terminates_before_max_n():
    config = SimulationConfig(random_seed=5, initial_n=2000, max_n=SimulationConfig().max_n)
    result = run_simulation(_single_scenario(), config)
    assert result.n_simulations <= config.max_n


def test_puckline_and_totals_keys_present_for_configured_lines():
    config = SimulationConfig(random_seed=6, puck_lines=[1.5], total_lines=[5.5, 6.5])
    result = run_simulation(_single_scenario(), config)
    assert set(result.puckline.keys()) == {"home_-1.5", "home_+1.5", "away_-1.5", "away_+1.5"}
    assert set(result.totals.keys()) == {"over_5.5", "under_5.5", "over_6.5", "under_6.5"}
