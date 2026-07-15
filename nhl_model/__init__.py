"""NHL pregame pricing model.

See README.md for the build-plan status. Package layout:

  db/        SQLite schema + connection helpers
  ingest/    Raw data acquisition (NHL API, MoneyPuck, odds) - append-only raw layer
  features/  Leakage-safe rolling/aggregated features from raw data
  ratings/   Regressed team/goalie strength ratings
  models/    Scoring-rate model (Poisson) + Monte Carlo simulator
  pricing/   No-vig conversion, fair odds, EV/Kelly
  backtest/  Walk-forward evaluation harness
  workflow/  Daily production pipeline orchestration
"""
