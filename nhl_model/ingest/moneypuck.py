"""Ingestion of MoneyPuck's downloadable shot-level xG data.

MoneyPuck publishes season shot files (documented at moneypuck.com/data.htm)
free for non-commercial use with attribution, and explicitly disallows
scraping the rest of the site - so this module only ever hits the
documented download endpoints, never moneypuck.com pages generally.

IMPORTANT: MoneyPuck's file layout and column names are not a stable public
API and have changed across seasons/site rebuilds. `SHOT_COLUMNS` below is
the expected schema; `aggregate_team_game_from_shots` validates the file
against it up front and raises a clear error naming any missing column
rather than silently mis-aggregating, so a schema drift is loud, not a
silent bad prediction. Update SHOT_COLUMNS/DOWNLOAD_URL_TEMPLATE against the
current moneypuck.com/data.htm listing before relying on this in production.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import requests

from nhl_model.config import RAW_DIR

# Verify against moneypuck.com/data.htm - the exact path has moved before.
DOWNLOAD_URL_TEMPLATE = "https://moneypuck.com/moneypuck/playerData/shots/shots_{season}.csv"

# Columns this module depends on. Names reflect MoneyPuck's documented shot
# file as of the 2023-24 rebuild; treat as a contract to validate, not a
# guarantee.
SHOT_COLUMNS = [
    "game_id", "season", "event", "team", "homeTeamCode", "awayTeamCode",
    "isPlayoffGame", "period", "time", "homeSkatersOnIce", "awaySkatersOnIce",
    "homeEmptyNet", "awayEmptyNet", "shotDistance", "shotAngle", "shotType",
    "shotRebound", "shotRush", "xGoal", "shooterPlayerId", "goalieIdForShot",
]

# Heuristic xG danger-tier thresholds calibrated to MoneyPuck's published
# reference shares (~5% of unblocked attempts high danger / ~33% of goals,
# ~75% low danger / ~33% of goals - see config.DANGER_TIER_GOAL_SHARE_REFERENCE).
# Recalibrate against real data once a season file is loaded, since these
# are approximate starting points, not derived from MoneyPuck's internal
# danger labels (which are not exposed as a column).
HIGH_DANGER_XG_THRESHOLD = 0.08
MEDIUM_DANGER_XG_THRESHOLD = 0.02


def raw_shots_path(season: str) -> Path:
    d = RAW_DIR / "moneypuck"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"shots_{season}.csv"


def download_shots_csv(season: str, force_refresh: bool = False, timeout: float = 60.0) -> Path:
    """Download (or reuse cached) shot-level CSV for one season, e.g. '2023'."""
    path = raw_shots_path(season)
    if path.exists() and not force_refresh:
        return path
    resp = requests.get(DOWNLOAD_URL_TEMPLATE.format(season=season), timeout=timeout)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    return path


def _strength_state_from_skaters(home_skaters: int, away_skaters: int, is_home: bool, empty_net: bool) -> str:
    if empty_net:
        return "empty_net"
    for_, against = (home_skaters, away_skaters) if is_home else (away_skaters, home_skaters)
    if for_ == against:
        return "5v5" if for_ == 5 else "other_ev"
    return "pp" if for_ > against else "pk"


def _danger_tier(xg: float) -> str:
    if xg >= HIGH_DANGER_XG_THRESHOLD:
        return "high"
    if xg >= MEDIUM_DANGER_XG_THRESHOLD:
        return "medium"
    return "low"


def load_shots_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in SHOT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"MoneyPuck shots file {path} is missing expected columns {missing}. "
            "The site's export schema likely changed - update SHOT_COLUMNS in "
            "nhl_model/ingest/moneypuck.py against the current moneypuck.com/data.htm export."
        )
    return df


def aggregate_team_game_from_shots(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw shot rows into one row per (game_id, team, strength_state)
    matching the team_game_stats table, for both the shooting team (for) and
    the opposing team (against).
    """
    df = df.copy()
    df["is_home"] = df["team"] == "HOME"
    df["team_id_code"] = df.apply(lambda r: r["homeTeamCode"] if r["is_home"] else r["awayTeamCode"], axis=1)
    df["opp_id_code"] = df.apply(lambda r: r["awayTeamCode"] if r["is_home"] else r["homeTeamCode"], axis=1)
    df["empty_net"] = df.apply(lambda r: bool(r["homeEmptyNet"] if r["is_home"] else r["awayEmptyNet"]), axis=1)
    df["strength_state"] = df.apply(
        lambda r: _strength_state_from_skaters(r["homeSkatersOnIce"], r["awaySkatersOnIce"], r["is_home"], r["empty_net"]),
        axis=1,
    )
    df["danger_tier"] = df["xGoal"].apply(_danger_tier)
    df["is_corsi"] = df["event"].isin(["SHOT", "MISS", "BLOCK", "GOAL"])
    df["is_fenwick"] = df["event"].isin(["SHOT", "MISS", "GOAL"])  # unblocked attempts (excludes BLOCK)
    df["is_goal"] = df["event"] == "GOAL"

    rows = []
    for (game_id, team_code, strength_state), g in df.groupby(["game_id", "team_id_code", "strength_state"]):
        rows.append({
            "game_id": game_id,
            "team_code": team_code,
            "strength_state": strength_state,
            "corsi_for": int(g["is_corsi"].sum()),
            "fenwick_for": int(g["is_fenwick"].sum()),
            "xgf": float(g["xGoal"].sum()),
            "hd_xgf": float(g.loc[g["danger_tier"] == "high", "xGoal"].sum()),
            "md_xgf": float(g.loc[g["danger_tier"] == "medium", "xGoal"].sum()),
            "ld_xgf": float(g.loc[g["danger_tier"] == "low", "xGoal"].sum()),
            "rebounds_for": int(g["shotRebound"].sum()) if "shotRebound" in g else 0,
            "rush_for": int(g["shotRush"].sum()) if "shotRush" in g else 0,
            "goals_for": int(g["is_goal"].sum()),
        })
    for_df = pd.DataFrame(rows)

    # "Against" rows are the mirror of another team's "for" rows in the same
    # game/strength_state - build them by joining each game/strength_state's
    # two teams together rather than re-aggregating.
    against_rows = []
    for (game_id, strength_state), g in for_df.groupby(["game_id", "strength_state"]):
        if len(g) != 2:
            continue  # incomplete data for this game/strength_state; skip rather than guess
        a, b = g.iloc[0], g.iloc[1]
        for mine, opp in ((a, b), (b, a)):
            against_rows.append({
                "game_id": mine["game_id"], "team_code": mine["team_code"], "strength_state": mine["strength_state"],
                "corsi_against": opp["corsi_for"], "fenwick_against": opp["fenwick_for"], "xga": opp["xgf"],
                "hd_xga": opp["hd_xgf"], "md_xga": opp["md_xgf"], "ld_xga": opp["ld_xgf"],
                "rebounds_against": opp["rebounds_for"], "rush_against": opp["rush_for"], "goals_against": opp["goals_for"],
            })
    against_df = pd.DataFrame(against_rows)

    result = for_df.merge(against_df, on=["game_id", "team_code", "strength_state"], how="left")
    return result


def load_team_game_stats(conn: sqlite3.Connection, agg_df: pd.DataFrame, team_code_to_id: dict[str, int], home_team_ids: dict[int, int]) -> int:
    """Upsert aggregated rows into team_game_stats.

    team_code_to_id maps MoneyPuck team codes to our teams.team_id.
    home_team_ids maps game_id -> home_team_id, used to set is_home.
    """
    n = 0
    for _, row in agg_df.iterrows():
        team_id = team_code_to_id[row["team_code"]]
        is_home = int(home_team_ids.get(row["game_id"]) == team_id)
        conn.execute(
            """
            INSERT INTO team_game_stats (
                game_id, team_id, is_home, strength_state, toi_seconds,
                corsi_for, corsi_against, fenwick_for, fenwick_against,
                xgf, xga, hd_xgf, hd_xga, md_xgf, md_xga, ld_xgf, ld_xga,
                rebounds_for, rebounds_against, rush_for, rush_against,
                goals_for, goals_against
            ) VALUES (
                :game_id, :team_id, :is_home, :strength_state, 0,
                :corsi_for, :corsi_against, :fenwick_for, :fenwick_against,
                :xgf, :xga, :hd_xgf, :hd_xga, :md_xgf, :md_xga, :ld_xgf, :ld_xga,
                :rebounds_for, :rebounds_against, :rush_for, :rush_against,
                :goals_for, :goals_against
            )
            ON CONFLICT(game_id, team_id, strength_state) DO UPDATE SET
                corsi_for=excluded.corsi_for, corsi_against=excluded.corsi_against,
                fenwick_for=excluded.fenwick_for, fenwick_against=excluded.fenwick_against,
                xgf=excluded.xgf, xga=excluded.xga,
                hd_xgf=excluded.hd_xgf, hd_xga=excluded.hd_xga,
                md_xgf=excluded.md_xgf, md_xga=excluded.md_xga,
                ld_xgf=excluded.ld_xgf, ld_xga=excluded.ld_xga,
                rebounds_for=excluded.rebounds_for, rebounds_against=excluded.rebounds_against,
                rush_for=excluded.rush_for, rush_against=excluded.rush_against,
                goals_for=excluded.goals_for, goals_against=excluded.goals_against
            """,
            {
                "game_id": row["game_id"], "team_id": team_id, "is_home": is_home,
                "strength_state": row["strength_state"],
                "corsi_for": row["corsi_for"], "corsi_against": row.get("corsi_against"),
                "fenwick_for": row["fenwick_for"], "fenwick_against": row.get("fenwick_against"),
                "xgf": row["xgf"], "xga": row.get("xga"),
                "hd_xgf": row["hd_xgf"], "hd_xga": row.get("hd_xga"),
                "md_xgf": row["md_xgf"], "md_xga": row.get("md_xga"),
                "ld_xgf": row["ld_xgf"], "ld_xga": row.get("ld_xga"),
                "rebounds_for": row["rebounds_for"], "rebounds_against": row.get("rebounds_against"),
                "rush_for": row["rush_for"], "rush_against": row.get("rush_against"),
                "goals_for": row["goals_for"], "goals_against": row.get("goals_against"),
            },
        )
        n += 1
    return n
