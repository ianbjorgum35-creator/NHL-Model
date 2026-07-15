"""Leakage-safe pregame rolling/EWMA features from team_game_stats.

The one rule every function here enforces: a game's own row is NEVER part
of its own feature value. Every aggregate is computed with `.shift(1)`
applied to each team/strength_state group *before* any windowing, so the
feature attached to game N is a pure function of games 1..N-1 (Step 7's
"every rolling feature must be shifted so the current game is excluded").

Input is expected to be the team_game_stats table (or a slice of it) as a
DataFrame, joined with games.game_date, sorted chronologically within each
(team_id, strength_state) group before any rolling is computed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNT_COLUMNS = [
    "toi_seconds",
    "corsi_for", "corsi_against",
    "fenwick_for", "fenwick_against",
    "xgf", "xga",
    "hd_xgf", "hd_xga", "md_xgf", "md_xga", "ld_xgf", "ld_xga",
    "rebounds_for", "rebounds_against",
    "rush_for", "rush_against",
    "goals_for", "goals_against",
    "penalties_drawn", "penalties_taken",
]

GROUP_COLS = ["team_id", "strength_state"]


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(GROUP_COLS + ["game_date", "game_id"]).reset_index(drop=True)


def _shifted_rolling_sum(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    grouped = df.groupby(GROUP_COLS, sort=False)[col]
    return grouped.transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())


def _shifted_ewma(df: pd.DataFrame, col: str, halflife: float) -> pd.Series:
    grouped = df.groupby(GROUP_COLS, sort=False)[col]
    return grouped.transform(lambda s: s.shift(1).ewm(halflife=halflife, min_periods=1).mean())


def _shifted_game_count(df: pd.DataFrame, window: int) -> pd.Series:
    grouped = df.groupby(GROUP_COLS, sort=False)["game_id"]
    return grouped.transform(lambda s: s.shift(1).rolling(window, min_periods=1).count())


def add_pregame_rolling_features(
    df: pd.DataFrame,
    window_games: int = 25,
    ewma_halflife_games: float = 20.0,
) -> pd.DataFrame:
    """Return a copy of df with `_roll` (trailing-window sum-based rate) and
    `_ewma` (exponentially weighted rate) pregame feature columns added, plus
    a `games_played_prior` count usable for regression-to-mean shrinkage.
    """
    missing = [c for c in COUNT_COLUMNS + GROUP_COLS + ["game_date", "game_id"] if c not in df.columns]
    if missing:
        raise ValueError(f"team_game_stats frame is missing required columns: {missing}")

    out = _sort(df).copy()
    out["games_played_prior"] = _shifted_game_count(out, window_games)

    roll_sums: dict[str, pd.Series] = {}
    ewma_vals: dict[str, pd.Series] = {}
    for col in COUNT_COLUMNS:
        roll_sums[col] = _shifted_rolling_sum(out, col, window_games)
        ewma_vals[col] = _shifted_ewma(out, col, ewma_halflife_games)

    toi_roll = roll_sums["toi_seconds"].replace(0, np.nan)
    toi_ewma = ewma_vals["toi_seconds"].replace(0, np.nan)

    per60_pairs = [
        ("xgf", "xgf_per60"), ("xga", "xga_per60"),
        ("corsi_for", "cf_per60"), ("corsi_against", "ca_per60"),
        ("fenwick_for", "ff_per60"), ("fenwick_against", "fa_per60"),
        ("hd_xgf", "hd_xgf_per60"), ("hd_xga", "hd_xga_per60"),
        ("rebounds_for", "rebounds_for_per60"), ("rush_for", "rush_for_per60"),
        ("goals_for", "gf_per60"), ("goals_against", "ga_per60"),
        ("penalties_drawn", "penalties_drawn_per60"), ("penalties_taken", "penalties_taken_per60"),
    ]
    for raw_col, feat_name in per60_pairs:
        out[f"{feat_name}_roll"] = roll_sums[raw_col] / toi_roll * 3600.0
        out[f"{feat_name}_ewma"] = ewma_vals[raw_col] / toi_ewma * 3600.0

    def pct(a: pd.Series, b: pd.Series) -> pd.Series:
        denom = (a + b).replace(0, np.nan)
        return a / denom

    out["xg_pct_roll"] = pct(roll_sums["xgf"], roll_sums["xga"])
    out["xg_pct_ewma"] = pct(ewma_vals["xgf"], ewma_vals["xga"])
    out["corsi_pct_roll"] = pct(roll_sums["corsi_for"], roll_sums["corsi_against"])
    out["fenwick_pct_roll"] = pct(roll_sums["fenwick_for"], roll_sums["fenwick_against"])
    out["hd_xg_pct_roll"] = pct(roll_sums["hd_xgf"], roll_sums["hd_xga"])

    xgf_roll_safe = roll_sums["xgf"].replace(0, np.nan)
    xga_roll_safe = roll_sums["xga"].replace(0, np.nan)
    out["hd_share_of_xgf_roll"] = roll_sums["hd_xgf"] / xgf_roll_safe
    out["ld_share_of_xgf_roll"] = roll_sums["ld_xgf"] / xgf_roll_safe

    # Goals above/below expected, heavily regressed elsewhere (ratings layer)
    # - this is the raw signal only, still leakage-safe.
    out["goals_above_expected_for_roll"] = roll_sums["goals_for"] - roll_sums["xgf"]
    out["goals_above_expected_against_roll"] = roll_sums["goals_against"] - roll_sums["xga"]
    out["goals_above_expected_for_ewma"] = ewma_vals["goals_for"] - ewma_vals["xgf"]

    return out
