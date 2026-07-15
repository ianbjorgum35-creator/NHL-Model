"""Odds conversion, vig removal, and bet-sizing math.

This module has no dependency on the rest of the model - it only turns
prices into probabilities (and back), and compares probabilities to prices.
Keeping it standalone means it's trivially unit-testable and reusable for
any market (moneyline, puckline, totals).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


def american_to_decimal(american: float) -> float:
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(decimal: float) -> float:
    if decimal <= 1.0:
        raise ValueError(f"decimal odds must be > 1.0, got {decimal}")
    if decimal >= 2.0:
        return (decimal - 1.0) * 100.0
    return -100.0 / (decimal - 1.0)


def prob_to_decimal(prob: float) -> float:
    if not (0.0 < prob < 1.0):
        raise ValueError(f"prob must be in (0, 1), got {prob}")
    return 1.0 / prob


def prob_to_american(prob: float) -> float:
    return decimal_to_american(prob_to_decimal(prob))


def implied_prob(decimal_odds: float) -> float:
    return 1.0 / decimal_odds


def overround(decimal_odds: list[float]) -> float:
    """Sum of raw implied probabilities across all sides of a market; the
    amount above 1.0 is the sportsbook's margin (vig)."""
    return sum(implied_prob(d) for d in decimal_odds)


def devig_multiplicative(decimal_odds: list[float]) -> list[float]:
    """Simplest devig: scale raw implied probabilities down proportionally
    so they sum to 1. Assumes the vig is spread evenly across outcomes,
    which is not exactly true (favorites are typically overpriced more
    than longshots) but is a reasonable, robust default.
    """
    raw = [implied_prob(d) for d in decimal_odds]
    total = sum(raw)
    return [r / total for r in raw]


def devig_shin(decimal_odds: list[float]) -> list[float]:
    """Shin's (1992/1993) method, which models the overround as coming from
    a fraction `z` of informed/insider money rather than being spread
    evenly, and tends to correct favorite-longshot bias better than the
    multiplicative method. Falls back to the multiplicative result if the
    market is already balanced (z solves to ~0) or a solution can't be found.
    """
    pi = np.array([implied_prob(d) for d in decimal_odds])
    book_sum = pi.sum()
    if book_sum <= 1.0 + 1e-9:
        return list(pi / book_sum)

    def true_probs(z: float) -> np.ndarray:
        disc = z ** 2 + 4.0 * (1.0 - z) * (pi ** 2) / book_sum
        return (np.sqrt(disc) - z) / (2.0 * (1.0 - z))

    def constraint(z: float) -> float:
        return true_probs(z).sum() - 1.0

    try:
        z = brentq(constraint, 1e-9, 1.0 - 1e-9, xtol=1e-10)
    except ValueError:
        return list(pi / book_sum)
    probs = true_probs(z)
    return list(probs / probs.sum())  # renormalize for float error


@dataclass
class EdgeResult:
    model_prob: float
    price_decimal: float
    fair_decimal: float
    edge: float          # model_prob * price_decimal - 1 (expected profit per unit staked)
    kelly_full: float     # full-Kelly fraction of bankroll
    kelly_fraction: float  # scaled by the requested fraction (e.g. 0.25 for quarter-Kelly)


def expected_value(model_prob: float, price_decimal: float) -> float:
    """EV per unit staked at the given price, using the model's probability."""
    return model_prob * price_decimal - 1.0


def kelly_stake(model_prob: float, price_decimal: float, fraction: float = 0.25) -> float:
    """Fractional-Kelly stake as a proportion of bankroll.

    Fractional (not full) Kelly is used deliberately: the model's
    probability itself has estimation error, and full Kelly is only optimal
    if that probability is exactly correct (Step 17 of the build plan).
    """
    b = price_decimal - 1.0
    if b <= 0:
        return 0.0
    full = (model_prob * b - (1.0 - model_prob)) / b
    return max(0.0, full) * fraction


def evaluate_bet(model_prob: float, price_decimal: float, kelly_fraction_size: float = 0.25) -> EdgeResult:
    fair_decimal = prob_to_decimal(model_prob)
    edge = expected_value(model_prob, price_decimal)
    b = price_decimal - 1.0
    kelly_full = max(0.0, (model_prob * b - (1.0 - model_prob)) / b) if b > 0 else 0.0
    return EdgeResult(
        model_prob=model_prob,
        price_decimal=price_decimal,
        fair_decimal=fair_decimal,
        edge=edge,
        kelly_full=kelly_full,
        kelly_fraction=kelly_full * kelly_fraction_size,
    )
