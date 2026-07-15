"""Shared constants and paths for the NHL model.

Keeping these in one place avoids magic strings scattered across the
ingest/feature/model layers, and makes the settlement-rule assumptions in
the simulator auditable in one spot.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"           # untouched source payloads (JSON/CSV) - never overwritten
CLEAN_DIR = DATA_DIR / "clean"       # validated/standardized data
FEATURES_DIR = DATA_DIR / "features"  # model-ready feature caches
DB_PATH = DATA_DIR / "nhl_model.sqlite"

for _d in (RAW_DIR, CLEAN_DIR, FEATURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Prediction checkpoints (Step 2) - every feature/prediction row is tagged
# with one of these so early predictions can never be graded against
# information that wasn't yet known (e.g. a goalie confirmed after opening).
# ---------------------------------------------------------------------------

CHECKPOINTS = (
    "opening",            # before opening lines post
    "market_open",        # at market open
    "gameday_morning",    # morning of game day
    "lineup_confirmed",   # after projected/confirmed lineups
    "goalie_confirmed",   # after starting goalie is confirmed
    "pregame",            # immediately before puck drop
)

# ---------------------------------------------------------------------------
# Strength states tracked separately per Step 2 of the build plan. Scoring
# environment differs enough between these that they must not be pooled.
# ---------------------------------------------------------------------------

STRENGTH_STATES = ("5v5", "pp", "pk", "other_ev", "empty_net")

# MoneyPuck / most public trackers bucket ~5% of unblocked attempts as high
# danger (~1/3 of goals), ~75% as low danger (~1/3 of goals); the remainder
# is medium danger. Used only as a sanity-check reference, not hardcoded
# into feature computation (real danger tiers come from the xG source).
DANGER_TIER_GOAL_SHARE_REFERENCE = {"high": 0.33, "medium": 0.34, "low": 0.33}

# ---------------------------------------------------------------------------
# Regression-to-mean priors (Step 8). Expressed as "shrinkage games": the
# number of league-average pseudo-games blended into a team/goalie's
# observed rate. Larger = more regression. These are starting points to be
# tuned via walk-forward validation, not fixed truths.
# ---------------------------------------------------------------------------

REGRESSION_PRIOR_GAMES = {
    "5v5_offense": 25,
    "5v5_defense": 25,
    "power_play": 60,     # much smaller sample per game -> needs more regression
    "penalty_kill": 60,
    "goaltending": 150,   # goalie talent needs heavy regression (see Step 3)
    "shooting_talent": 400,
}

EWMA_HALF_LIFE_GAMES = {
    "5v5_offense": 20,
    "5v5_defense": 20,
    "power_play": 30,
    "penalty_kill": 30,
    "goaltending": 40,
}

# ---------------------------------------------------------------------------
# Game/market settlement rules. These MUST match the exact rules of the
# sportsbook/market being evaluated (Step 13) - regular season NHL defaults
# are encoded here; override per-market if needed.
# ---------------------------------------------------------------------------

REGULAR_SEASON_OT_MINUTES = 5
REGULAR_SEASON_OT_IS_3V3 = True
PLAYOFF_OT_IS_5V5_SUDDEN_DEATH = True
PLAYOFF_OT_PERIOD_MINUTES = 20

# "Full game" totals/moneyline markets settle on final score (incl. OT/SO).
# "Regulation" markets (draw-no-bet / 3-way) settle on regulation score only.
DEFAULT_TOTAL_LINES = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
DEFAULT_PUCK_LINES = [1.5]

HOME_ICE_LOG_GOAL_RATE_PRIOR = 0.05  # weak prior on log-scale home-ice edge; refit via validation

DEFAULT_N_SIMULATIONS = 40_000
SIMULATION_CONVERGENCE_TOL = 0.0025  # max abs change in home-win prob between doubling batches
SIMULATION_MAX_N = 2_000_000

MODEL_VERSION = "v1-poisson-baseline"
