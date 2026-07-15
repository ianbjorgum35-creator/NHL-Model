# NHL Model

A pregame pricing engine for NHL games: given two teams (and, once
confirmed, starting goalies), it estimates a full score-probability
distribution and converts that into fair moneyline, puck-line, and totals
prices you can compare against a sportsbook's no-vig price.

This repo implements **Version 1 ("functional minimum model")** of the
build plan below. It is a pricing engine, not a pick generator: the honest
output is often "no edge here," not a recommended bet.

## What's implemented

| Layer | Module | Status |
|---|---|---|
| Database (3-layer: raw / clean / model-ready) | `nhl_model/db/schema.sql`, `db.py` | Done |
| NHL API ingestion (schedule, boxscore, play-by-play) | `nhl_model/ingest/nhl_api.py` | Done, untested against live API (see below) |
| MoneyPuck xG ingestion + team-game aggregation | `nhl_model/ingest/moneypuck.py` | Done, untested against live download |
| Odds ingestion (manual entry + Odds API wrapper) | `nhl_model/ingest/odds.py` | Done |
| Data validation/audit checks | `nhl_model/validate.py` | Done |
| Leakage-safe rolling/EWMA team features | `nhl_model/features/rolling.py` | Done, tested |
| Goalie GSAx features (regressed) | `nhl_model/features/goalie.py` | Done |
| Special-teams features | `nhl_model/features/special_teams.py` | Done |
| Opponent-adjusted, regressed team ratings | `nhl_model/ratings/team_ratings.py` | Done (single-pass adjustment, see below) |
| Poisson scoring-rate model (lambda_home/away) | `nhl_model/models/poisson.py` | Done, tested |
| Monte Carlo simulator (OT/SO/empty-net/convergence) | `nhl_model/models/simulate.py` | Done, tested |
| No-vig pricing (multiplicative + Shin's method), EV, fractional Kelly | `nhl_model/pricing/novig.py` | Done, tested |
| Walk-forward backtest harness + metrics | `nhl_model/backtest/` | Done, tested |
| Daily workflow orchestration + CLI | `nhl_model/workflow/daily.py`, `nhl_model/cli.py` | Done |

Run the test suite (covers all the pure math - no network required):

```bash
pip install -r requirements.txt
pytest
```

## Why network calls aren't tested end-to-end here

This environment's outbound network policy blocks `api-web.nhle.com` and
`moneypuck.com`. The ingestion modules are written against each source's
documented/community-known JSON and CSV shapes, but have **not** been
exercised against live responses. Before relying on this in production:

1. Run `python -m nhl_model.cli init-db` then `import-schedule <date>` and
   confirm the parsed rows look right.
2. Download one MoneyPuck season file by hand and run
   `nhl_model.ingest.moneypuck.load_shots_csv` / `aggregate_team_game_from_shots`
   against it - `SHOT_COLUMNS` in that module will raise a clear error
   naming any column that's drifted from what's expected.
3. Treat both as append-only, cached (`data/raw/`), rate-limited fetches
   (see `nhl_model/ingest/http.py`) - never poll aggressively, and re-read
   both sites' current terms before scheduling automated pulls.

## Architecture

```
nhl_model/
  db/          SQLite schema (games, events, rosters, shifts, goalie_games,
               team_game_stats, odds, feature_snapshots, predictions, bets)
  ingest/      NHL API, MoneyPuck, odds (manual + Odds API) -> raw layer
  validate.py  Data-quality checks (Step 6): duplicates, missing games,
               impossible coordinates, strength-state sanity, EN goal sanity
  features/    Leakage-safe rolling/EWMA aggregation (every feature is
               shifted so a game never sees its own outcome), goalie GSAx,
               special teams
  ratings/     Opponent-adjusted, sample-size-regressed team ratings
  models/      poisson.py builds lambda_home/lambda_away from ratings +
               context; simulate.py runs the Monte Carlo game simulation
  pricing/     Odds math: american<->decimal, devig (multiplicative + Shin),
               EV, fractional Kelly
  backtest/    Walk-forward harness (expanding window, chronological only)
               + log loss / Brier / calibration / Poisson deviance metrics
  workflow/    Daily pipeline orchestration matching the 14-step sequence
  cli.py       `python -m nhl_model.cli {init-db|import-schedule|validate}`
```

### The one rule that matters most: no leakage

Every rolling/EWMA feature in `features/rolling.py` and `features/goalie.py`
is computed with `.shift(1)` applied **before** any windowing, per
team/strength-state group. A game's own row is never part of its own
feature. This is unit-tested directly in `tests/test_rolling.py` (e.g. a
team's first tracked game gets a wildly different xG value than every
other game, and the test asserts that value never leaks into that same
game's own feature).

Similarly, `PregameContext`/checkpoints in `workflow/daily.py` and the
`checkpoint` column on `feature_snapshots`/`predictions` exist so an
"opening line" prediction is never accidentally graded with information
(confirmed goalie, confirmed lineup) that wasn't known yet.

### Scoring model

`models/poisson.py` builds `lambda_home`/`lambda_away` as separate,
explicitly-named components - not one opaque number:

- **5v5**: log-linear attack-strength × defense-weakness vs. league average
  (soccer-style Poisson model), for ~55 minutes of 5v5 play.
- **Power play**: same log-linear form, using each team's own expected PP
  minutes in *this* matchup (`features/special_teams.expected_power_play_time`,
  which blends a team's penalty-drawing rate with the opponent's
  penalty-taking rate rather than using either alone).
- **Home ice** and **rest** are separate multipliers so they can be
  refit independently via walk-forward validation instead of guessed.
- **Shooting talent** is a heavily-regressed additive goals-above-expected
  term, not a substitute for the xG-based rate.

`models/simulate.py` then runs a Monte Carlo simulation per Step 13:
parameter uncertainty (Gamma-mixed Poisson draws), regulation goals,
empty-net adjustment for one-goal games, OT (partly skill-weighted) then
shootout resolution for ties, doubling batches until the home-win
probability stabilizes (`SimulationConfig.convergence_tol`) rather than
using a fixed simulation count. Output includes the regulation score
matrix, puck-line and totals probabilities at configurable lines, and fair
American/decimal odds for every market.

### What's deliberately simplified in V1

Per the build plan's own guidance ("do not delay the first functional
model" / "this is an advanced-stage addition"), several things are
intentionally cut down for now - see the build plan's Version 2/3/4 for
the natural next steps:

- **Opponent adjustment** (`ratings/team_ratings.py`) is a single-pass
  correction (divide by the specific opponent's own pregame rate, shrink
  toward league average), not a simultaneous ridge/Bayesian solve. It
  removes the obvious "great offense vs. a sieve" bias without an
  iterative solver.
- **xG is MoneyPuck's**, not an in-house shot model (Step 12 is future
  work - `danger_tier` thresholds in `ingest/moneypuck.py` are a
  documented heuristic approximation, calibrate against real data before
  trusting them).
- **Lineup/starting-goalie probabilities** are supplied by the caller
  (`workflow.daily.PregameContext`), not scraped automatically - there is
  no reliable free feed for these, and guessing them defeats the point of
  the checkpoint system.
- **Rest/home-ice coefficients** in `models/poisson.py` are configurable
  parameters with sane-looking defaults, not validated ones - refit them
  via `backtest/walkforward.py` before trusting the magnitudes.

## Development sequence status

- [x] Version 1: functional minimum model (this repo)
- [ ] Version 2: automated odds snapshots, confirmed-vs-unconfirmed goalie
      models, negative-binomial/bivariate-Poisson testing, uncertainty
      estimates, automated CLV tracking
- [ ] Version 3: in-house shot-level xG model, player ratings, travel/schedule
      modeling, drift detection
- [ ] Version 4: line combinations, coaching effects, live in-game probabilities
