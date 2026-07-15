"""Daily production workflow (Step 18), as thin orchestration over the
already-built modules. Each `step_*` function corresponds to one numbered
item in the build plan's daily sequence so the pipeline stays auditable -
if something looks wrong, the failing step name tells you which layer to
check (ingestion vs. features vs. ratings vs. pricing).

Lineup/starting-goalie *probabilities* are not sourced automatically here:
there is no reliable free public feed for them, and Step 6/9 both warn
against pretending to have information before it's confirmed. Until that's
wired up (Version 2), the caller supplies a `PregameContext` per game -
this keeps the rest of the pipeline (ratings -> lambdas -> simulation ->
pricing -> storage) fully functional and testable without it.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone

from nhl_model.config import MODEL_VERSION
from nhl_model.ingest import nhl_api
from nhl_model.models.poisson import LeagueAverages, TeamRatingInputs, build_game_lambdas
from nhl_model.models.simulate import GoalieScenario, SimulationConfig, run_simulation
from nhl_model.pricing.novig import american_to_decimal, devig_shin, evaluate_bet


@dataclass
class GoalieOption:
    label: str
    probability: float
    team_rating: TeamRatingInputs  # this scenario's offense/defense/special-teams inputs for the goalie's team


@dataclass
class PregameContext:
    game_id: int
    checkpoint: str
    home_team_id: int
    away_team_id: int
    home_scenarios: list[GoalieOption]
    away_scenarios: list[GoalieOption]
    league: LeagueAverages
    home_ice_multiplier: float = 1.05


# --- Step 18 daily sequence -------------------------------------------------

def step1_import_schedule(conn: sqlite3.Connection, d: date) -> int:
    payload = nhl_api.fetch_schedule_for_date(d)
    games = nhl_api.parse_schedule_games(payload)
    return nhl_api.load_games(conn, games)


def step2_update_completed_games(conn: sqlite3.Connection, d: date) -> int:
    """Re-fetch the same date's schedule with force_refresh so final scores
    overwrite the earlier 'scheduled' rows."""
    payload = nhl_api.fetch_schedule_for_date(d, force_refresh=True)
    games = nhl_api.parse_schedule_games(payload)
    return nhl_api.load_games(conn, games)


def step3_import_play_by_play(conn: sqlite3.Connection, game_ids: list[int]) -> dict[int, int]:
    counts = {}
    for game_id in game_ids:
        payload = nhl_api.fetch_play_by_play(game_id, force_refresh=True)
        events = nhl_api.parse_play_by_play_events(payload)
        counts[game_id] = nhl_api.load_events(conn, game_id, events)
    return counts


def step7_build_game_lambdas(ctx: PregameContext) -> list[GoalieScenario]:
    """Steps 7-11 collapsed: given already-computed, opponent-adjusted,
    regressed ratings for each plausible goalie/lineup scenario (produced by
    features/rolling.py + ratings/team_ratings.py upstream), build one
    (probability, lambda_home, lambda_away) scenario per home/away goalie
    combination so run_simulation can weight across all of them (Step 3/13).
    """
    scenarios = []
    for h in ctx.home_scenarios:
        for a in ctx.away_scenarios:
            lh, la = build_game_lambdas(
                h.team_rating, a.team_rating, ctx.league, home_ice_multiplier=ctx.home_ice_multiplier
            )
            scenarios.append(GoalieScenario(
                label=f"home={h.label}|away={a.label}",
                probability=h.probability * a.probability,
                lambda_home=lh, lambda_away=la,
            ))
    return scenarios


def step13_simulate(scenarios: list[GoalieScenario], config: SimulationConfig | None = None):
    return run_simulation(scenarios, config)


def step11_store_prediction(
    conn: sqlite3.Connection,
    ctx: PregameContext,
    scenarios: list[GoalieScenario],
    result,
    model_version: str = MODEL_VERSION,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    lambda_home = sum(s.probability * s.lambda_home for s in scenarios)
    lambda_away = sum(s.probability * s.lambda_away for s in scenarios)
    cur = conn.execute(
        """
        INSERT INTO predictions (
            game_id, checkpoint, model_version, created_at, lambda_home, lambda_away,
            home_win_prob_reg, away_win_prob_reg, tie_prob_reg, home_win_prob, away_win_prob,
            score_matrix_json, puckline_json, totals_json, fair_odds_json, n_simulations
        ) VALUES (
            :game_id, :checkpoint, :model_version, :created_at, :lambda_home, :lambda_away,
            :home_win_prob_reg, :away_win_prob_reg, :tie_prob_reg, :home_win_prob, :away_win_prob,
            :score_matrix_json, :puckline_json, :totals_json, :fair_odds_json, :n_simulations
        )
        ON CONFLICT(game_id, checkpoint, model_version) DO UPDATE SET
            created_at=excluded.created_at, lambda_home=excluded.lambda_home, lambda_away=excluded.lambda_away,
            home_win_prob_reg=excluded.home_win_prob_reg, away_win_prob_reg=excluded.away_win_prob_reg,
            tie_prob_reg=excluded.tie_prob_reg, home_win_prob=excluded.home_win_prob, away_win_prob=excluded.away_win_prob,
            score_matrix_json=excluded.score_matrix_json, puckline_json=excluded.puckline_json,
            totals_json=excluded.totals_json, fair_odds_json=excluded.fair_odds_json, n_simulations=excluded.n_simulations
        """,
        {
            "game_id": ctx.game_id, "checkpoint": ctx.checkpoint, "model_version": model_version, "created_at": now,
            "lambda_home": lambda_home, "lambda_away": lambda_away,
            "home_win_prob_reg": result.home_win_prob_reg, "away_win_prob_reg": result.away_win_prob_reg,
            "tie_prob_reg": result.tie_prob_reg, "home_win_prob": result.home_win_prob, "away_win_prob": result.away_win_prob,
            "score_matrix_json": json.dumps(result.score_matrix), "puckline_json": json.dumps(result.puckline),
            "totals_json": json.dumps(result.totals), "fair_odds_json": json.dumps(result.fair_odds),
            "n_simulations": result.n_simulations,
        },
    )
    return cur.lastrowid


def step9_calculate_edges(conn: sqlite3.Connection, game_id: int, checkpoint: str, model_version: str = MODEL_VERSION) -> list[dict]:
    """Step 14/18 item 9: take the most recent quote per side/market/book on
    this game, remove the vig using all sides of that market together, then
    compare the no-vig price against our model probability.

    Sides of the same quote are rarely inserted with the identical
    timestamp (manual entry, or two API rows fetched a few milliseconds
    apart), so grouping is done by (market, sportsbook, line) using each
    side's latest row rather than requiring an exact captured_at match.
    """
    pred_row = conn.execute(
        "SELECT * FROM predictions WHERE game_id=? AND checkpoint=? AND model_version=? ORDER BY created_at DESC LIMIT 1",
        (game_id, checkpoint, model_version),
    ).fetchone()
    if pred_row is None:
        return []
    fair_odds = json.loads(pred_row["fair_odds_json"])

    odds_rows = conn.execute(
        """
        SELECT o.* FROM odds o
        INNER JOIN (
            SELECT market, sportsbook, side, line, MAX(captured_at) AS max_captured_at
            FROM odds WHERE game_id = ?
            GROUP BY market, sportsbook, side, line
        ) latest
        ON o.market = latest.market AND o.sportsbook = latest.sportsbook
           AND o.side = latest.side AND (o.line IS latest.line) AND o.captured_at = latest.max_captured_at
        WHERE o.game_id = ?
        """,
        (game_id, game_id),
    ).fetchall()

    edges = []
    by_market_snapshot: dict[tuple, list] = {}
    for r in odds_rows:
        by_market_snapshot.setdefault((r["market"], r["sportsbook"], r["line"]), []).append(r)

    for (market, sportsbook, line), rows in by_market_snapshot.items():
        if len(rows) < 2:
            continue  # need both sides of the market to devig
        decimals = [r["price_decimal"] for r in rows]
        novig_probs = devig_shin(decimals)
        for r, novig_prob in zip(rows, novig_probs):
            model_key = _model_prob_key(market, r["side"], line)
            model_prob = fair_odds.get(model_key, {}).get("prob")
            if model_prob is None:
                continue
            edge = evaluate_bet(model_prob, r["price_decimal"])
            edges.append({
                "market": market, "side": r["side"], "line": line, "sportsbook": sportsbook,
                "price_american": r["price_american"], "novig_market_prob": novig_prob,
                "model_prob": model_prob, "edge": edge.edge, "kelly_fraction": edge.kelly_fraction,
            })
    return edges


def _model_prob_key(market: str, side: str, line: float | None) -> str:
    if market == "moneyline":
        return side
    if market == "puckline":
        sign = "-" if side == "home" else "+"
        return f"{side}_{sign}{line}"
    if market == "total":
        return f"{side}_{line}"
    return side
