import pytest

from nhl_model.pricing.novig import (
    american_to_decimal, decimal_to_american, devig_multiplicative, devig_shin,
    evaluate_bet, expected_value, implied_prob, kelly_stake, prob_to_american, prob_to_decimal,
)


@pytest.mark.parametrize("american", [-500, -140, -110, 100, 120, 250, 1000])
def test_american_decimal_round_trip(american):
    decimal = american_to_decimal(american)
    assert decimal_to_american(decimal) == pytest.approx(american, abs=0.5)


def test_prob_decimal_round_trip():
    for p in (0.1, 0.35, 0.5, 0.7, 0.95):
        assert implied_prob(prob_to_decimal(p)) == pytest.approx(p)


def test_devig_multiplicative_sums_to_one():
    decimals = [american_to_decimal(-150), american_to_decimal(130)]
    probs = devig_multiplicative(decimals)
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1]  # favorite (-150) has higher true prob than dog (+130)


def test_devig_shin_sums_to_one_and_is_reasonable():
    decimals = [american_to_decimal(-150), american_to_decimal(130)]
    probs = devig_shin(decimals)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    assert probs[0] > probs[1]


def test_devig_shin_no_vig_market_is_unchanged():
    # A perfectly fair two-way market (no overround) should devig to itself.
    decimals = [2.0, 2.0]
    probs = devig_shin(decimals)
    assert probs[0] == pytest.approx(0.5, abs=1e-6)
    assert probs[1] == pytest.approx(0.5, abs=1e-6)


def test_expected_value_zero_at_fair_price():
    fair_decimal = prob_to_decimal(0.6)
    assert expected_value(0.6, fair_decimal) == pytest.approx(0.0, abs=1e-9)


def test_expected_value_positive_when_price_beats_model():
    # Model thinks 60%, market offers a price implying only 50% -> positive EV.
    assert expected_value(0.6, prob_to_decimal(0.5)) > 0


def test_kelly_stake_zero_with_no_edge():
    fair_decimal = prob_to_decimal(0.5)
    assert kelly_stake(0.5, fair_decimal) == pytest.approx(0.0, abs=1e-9)


def test_kelly_stake_positive_with_edge_and_scales_with_fraction():
    decimal = prob_to_decimal(0.45)  # market underpricing a 55% true probability
    full = kelly_stake(0.55, decimal, fraction=1.0)
    quarter = kelly_stake(0.55, decimal, fraction=0.25)
    assert full > 0
    assert quarter == pytest.approx(full * 0.25)


def test_evaluate_bet_matches_component_functions():
    model_prob, price = 0.58, american_to_decimal(-120)
    result = evaluate_bet(model_prob, price)
    assert result.edge == pytest.approx(expected_value(model_prob, price))
    assert result.kelly_full == pytest.approx(kelly_stake(model_prob, price, fraction=1.0))
