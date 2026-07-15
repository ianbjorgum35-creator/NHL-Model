"""Monte Carlo simulation of a single game: regulation score, OT/shootout
resolution, empty-net adjustment, and conversion into market probabilities.

Follows Step 13's simulation recipe:
  1. Sample a goalie/lineup scenario according to its start/usage probability.
  2. Draw home/away scoring rates with added parameter uncertainty (so the
     simulation reflects that lambda_home/lambda_away are estimates, not
     known constants) via a Gamma-mixed Poisson (~negative binomial).
  3. Draw regulation goals.
  4. Apply an empty-net adjustment to one-goal regulation games.
  5. Resolve ties via OT (partly skill-weighted) then a shootout coin flip.
  6. Aggregate into a score matrix and every market's probabilities.
Runs in doubling batches until the final home-win probability stabilizes
(Step 13: "the convergence test is more important than an arbitrary count").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nhl_model.config import (
    DEFAULT_N_SIMULATIONS, DEFAULT_PUCK_LINES, DEFAULT_TOTAL_LINES,
    SIMULATION_CONVERGENCE_TOL, SIMULATION_MAX_N,
)
from nhl_model.pricing.novig import prob_to_american, prob_to_decimal


@dataclass
class GoalieScenario:
    """One plausible starter/lineup combination and its probability of
    occurring (Step 3: "calculate the game under every plausible starter
    and weight the results by each goalie's probability of starting").
    Probabilities across all scenarios for a game must sum to 1.
    """
    label: str
    probability: float
    lambda_home: float
    lambda_away: float


@dataclass
class SimulationConfig:
    param_uncertainty_cv: float = 0.15
    ot_decided_prob: float = 0.62          # share of regular-season ties settled in 3v3 OT rather than SO
    shootout_home_win_prob: float = 0.50
    empty_net_prob_when_one_goal: float = 0.35
    max_goals_grid: int = 8
    puck_lines: list[float] = field(default_factory=lambda: list(DEFAULT_PUCK_LINES))
    total_lines: list[float] = field(default_factory=lambda: list(DEFAULT_TOTAL_LINES))
    convergence_tol: float = SIMULATION_CONVERGENCE_TOL
    initial_n: int = DEFAULT_N_SIMULATIONS
    max_n: int = SIMULATION_MAX_N
    random_seed: int | None = None


@dataclass
class SimulationResult:
    n_simulations: int
    home_win_prob_reg: float
    away_win_prob_reg: float
    tie_prob_reg: float
    home_win_prob: float
    away_win_prob: float
    score_matrix: dict[str, float]      # "home-away" -> probability, regulation score (post-EN, pre-OT)
    puckline: dict[str, float]          # e.g. "home_-1.5" -> probability of covering
    totals: dict[str, float]            # e.g. "over_5.5" / "under_5.5" -> probability
    fair_odds: dict[str, dict[str, float]]  # market key -> {"prob", "decimal", "american"}


def _draw_regulation_goals(scenarios: list[GoalieScenario], n: int, cv: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    probs = np.array([s.probability for s in scenarios], dtype=float)
    probs = probs / probs.sum()
    idx = rng.choice(len(scenarios), size=n, p=probs)
    lam_home = np.array([scenarios[i].lambda_home for i in idx])
    lam_away = np.array([scenarios[i].lambda_away for i in idx])

    if cv > 0:
        shape = 1.0 / (cv ** 2)
        lam_home = lam_home * rng.gamma(shape, 1.0 / shape, size=n)
        lam_away = lam_away * rng.gamma(shape, 1.0 / shape, size=n)

    home_goals = rng.poisson(lam_home)
    away_goals = rng.poisson(lam_away)
    return home_goals, away_goals


def _apply_empty_net(home_goals: np.ndarray, away_goals: np.ndarray, prob: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    margin = home_goals - away_goals
    one_goal_home_lead = margin == 1
    one_goal_away_lead = margin == -1
    bump = rng.random(len(home_goals)) < prob
    home_goals = home_goals + np.where(one_goal_home_lead & bump, 1, 0)
    away_goals = away_goals + np.where(one_goal_away_lead & bump, 1, 0)
    return home_goals, away_goals


def _resolve_overtime(
    home_goals: np.ndarray, away_goals: np.ndarray,
    lambda_home_mean: float, lambda_away_mean: float,
    config: SimulationConfig, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (final_home_goals, final_away_goals, home_win_final) where the
    tied entries have had exactly one bonus goal awarded to the OT/SO winner,
    matching the NHL's official final-score convention.
    """
    tied = home_goals == away_goals
    n_tied = int(tied.sum())
    final_home, final_away = home_goals.copy(), away_goals.copy()
    home_win_final = home_goals > away_goals

    if n_tied:
        skill_share = lambda_home_mean / (lambda_home_mean + lambda_away_mean)
        ot_home_win_prob = 0.5 * 0.5 + 0.5 * skill_share  # blend: 3v3 OT is mostly luck, lightly skill-weighted
        decided_in_ot = rng.random(n_tied) < config.ot_decided_prob
        home_wins_tiebreak = np.where(
            decided_in_ot,
            rng.random(n_tied) < ot_home_win_prob,
            rng.random(n_tied) < config.shootout_home_win_prob,
        )
        tied_idx = np.where(tied)[0]
        final_home[tied_idx] += np.where(home_wins_tiebreak, 1, 0)
        final_away[tied_idx] += np.where(~home_wins_tiebreak, 1, 0)
        home_win_final[tied_idx] = home_wins_tiebreak

    return final_home, final_away, home_win_final


def _score_matrix(home_goals: np.ndarray, away_goals: np.ndarray, max_grid: int) -> dict[str, float]:
    n = len(home_goals)
    h_clipped = np.minimum(home_goals, max_grid)
    a_clipped = np.minimum(away_goals, max_grid)
    matrix: dict[str, float] = {}
    for h in range(max_grid + 1):
        for a in range(max_grid + 1):
            count = int(((h_clipped == h) & (a_clipped == a)).sum())
            if count:
                label = f"{h}+-{a}+" if (h == max_grid or a == max_grid) else f"{h}-{a}"
                matrix[label] = matrix.get(label, 0.0) + count / n
    return matrix


def _puckline_probs(final_home: np.ndarray, final_away: np.ndarray, lines: list[float]) -> dict[str, float]:
    n = len(final_home)
    margin = final_home - final_away
    out: dict[str, float] = {}
    for line in lines:
        out[f"home_-{line}"] = float((margin > line).sum() / n)
        out[f"home_+{line}"] = float((margin > -line).sum() / n)
        out[f"away_-{line}"] = float((-margin > line).sum() / n)
        out[f"away_+{line}"] = float((-margin > -line).sum() / n)
    return out


def _totals_probs(final_home: np.ndarray, final_away: np.ndarray, lines: list[float]) -> dict[str, float]:
    n = len(final_home)
    total = final_home + final_away
    out: dict[str, float] = {}
    for line in lines:
        out[f"over_{line}"] = float((total > line).sum() / n)
        out[f"under_{line}"] = float((total < line).sum() / n)
    return out


def _fair_odds_table(probs: dict[str, float]) -> dict[str, dict[str, float]]:
    out = {}
    for key, p in probs.items():
        p_clamped = min(max(p, 1e-6), 1 - 1e-6)
        out[key] = {
            "prob": p,
            "decimal": prob_to_decimal(p_clamped),
            "american": prob_to_american(p_clamped),
        }
    return out


def run_simulation(scenarios: list[GoalieScenario], config: SimulationConfig | None = None) -> SimulationResult:
    config = config or SimulationConfig()
    rng = np.random.default_rng(config.random_seed)

    lambda_home_mean = sum(s.probability * s.lambda_home for s in scenarios)
    lambda_away_mean = sum(s.probability * s.lambda_away for s in scenarios)

    n = config.initial_n
    prev_home_win: float | None = None
    home_goals = away_goals = final_home = final_away = home_win_final = np.array([])

    while True:
        home_goals, away_goals = _draw_regulation_goals(scenarios, n, config.param_uncertainty_cv, rng)
        home_goals, away_goals = _apply_empty_net(home_goals, away_goals, config.empty_net_prob_when_one_goal, rng)
        final_home, final_away, home_win_final = _resolve_overtime(
            home_goals, away_goals, lambda_home_mean, lambda_away_mean, config, rng
        )
        home_win_prob = float(home_win_final.mean())

        if prev_home_win is not None and abs(home_win_prob - prev_home_win) < config.convergence_tol:
            break
        if n >= config.max_n:
            break
        prev_home_win = home_win_prob
        n *= 2

    n_final = len(home_goals)
    tied_reg = home_goals == away_goals
    home_win_prob_reg = float((home_goals > away_goals).mean())
    away_win_prob_reg = float((away_goals > home_goals).mean())
    tie_prob_reg = float(tied_reg.mean())
    home_win_prob = float(home_win_final.mean())
    away_win_prob = 1.0 - home_win_prob

    puckline = _puckline_probs(final_home, final_away, config.puck_lines)
    totals = _totals_probs(final_home, final_away, config.total_lines)
    moneyline = {"home": home_win_prob, "away": away_win_prob}
    fair_odds = _fair_odds_table({**moneyline, **puckline, **totals})

    return SimulationResult(
        n_simulations=n_final,
        home_win_prob_reg=home_win_prob_reg,
        away_win_prob_reg=away_win_prob_reg,
        tie_prob_reg=tie_prob_reg,
        home_win_prob=home_win_prob,
        away_win_prob=away_win_prob,
        score_matrix=_score_matrix(home_goals, away_goals, config.max_goals_grid),
        puckline=puckline,
        totals=totals,
        fair_odds=fair_odds,
    )
