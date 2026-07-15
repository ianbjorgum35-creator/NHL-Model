"""Raw-data validation/audit checks (Step 6).

Run before any feature computation. Modeling on top of bad raw data just
produces confident bad predictions, so every check here is conservative:
it flags rows for a human (or the daily workflow log) to look at rather
than silently repairing them.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

# NHL rink half-length/half-width in feet; MoneyPuck/NHL coordinate systems
# center the rink at (0, 0).
RINK_HALF_LENGTH_FT = 100.0
RINK_HALF_WIDTH_FT = 42.5

VALID_STRENGTH_STATES = {"5v5", "4v4", "3v3", "5v4", "4v5", "5v3", "3v5", "4v3", "3v4", "EN", None}


@dataclass
class DataQualityIssue:
    check: str
    severity: str  # "error" | "warning"
    game_id: int | None
    detail: str


def check_duplicate_games(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    rows = conn.execute(
        "SELECT game_id, COUNT(*) c FROM games GROUP BY game_id HAVING c > 1"
    ).fetchall()
    return [DataQualityIssue("duplicate_games", "error", r["game_id"], f"{r['c']} rows for game_id") for r in rows]


def check_missing_games(conn: sqlite3.Connection, expected_game_ids: list[int]) -> list[DataQualityIssue]:
    have = {r["game_id"] for r in conn.execute("SELECT game_id FROM games").fetchall()}
    missing = sorted(set(expected_game_ids) - have)
    return [DataQualityIssue("missing_game", "error", gid, "in schedule but absent from games table") for gid in missing]


def check_home_away_consistency(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    rows = conn.execute(
        """
        SELECT game_id, home_team_id, away_team_id, home_score, away_score, game_state
        FROM games WHERE game_state = 'final'
        """
    ).fetchall()
    issues = []
    for r in rows:
        if r["home_team_id"] == r["away_team_id"]:
            issues.append(DataQualityIssue("home_away_same_team", "error", r["game_id"], "home_team_id == away_team_id"))
        if r["home_score"] is None or r["away_score"] is None:
            issues.append(DataQualityIssue("final_game_missing_score", "error", r["game_id"], "final game has NULL score"))
        elif r["home_score"] == r["away_score"]:
            issues.append(DataQualityIssue("final_game_tied", "error", r["game_id"], "NHL games cannot end tied (OT/SO required)"))
    return issues


def check_impossible_coordinates(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    rows = conn.execute(
        f"""
        SELECT event_id, game_id, x_coord, y_coord FROM events
        WHERE x_coord IS NOT NULL AND y_coord IS NOT NULL
          AND (ABS(x_coord) > {RINK_HALF_LENGTH_FT} OR ABS(y_coord) > {RINK_HALF_WIDTH_FT})
        """
    ).fetchall()
    return [
        DataQualityIssue("impossible_coordinates", "error", r["game_id"], f"event_id={r['event_id']} x={r['x_coord']} y={r['y_coord']}")
        for r in rows
    ]


def check_duplicate_events(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    rows = conn.execute(
        """
        SELECT game_id, period, period_time_seconds, event_type, team_id, x_coord, y_coord, COUNT(*) c
        FROM events
        GROUP BY game_id, period, period_time_seconds, event_type, team_id, x_coord, y_coord
        HAVING c > 1
        """
    ).fetchall()
    return [DataQualityIssue("duplicate_event", "warning", r["game_id"], f"{r['c']}x at P{r['period']} {r['period_time_seconds']}s {r['event_type']}") for r in rows]


def check_strength_state_validity(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    rows = conn.execute("SELECT DISTINCT game_id, strength_state FROM events WHERE strength_state IS NOT NULL").fetchall()
    return [
        DataQualityIssue("invalid_strength_state", "warning", r["game_id"], f"unexpected strength_state={r['strength_state']}")
        for r in rows if r["strength_state"] not in VALID_STRENGTH_STATES
    ]


def check_empty_net_goal_consistency(conn: sqlite3.Connection) -> list[DataQualityIssue]:
    """An empty-net goal should have a NULL goalie_player_id (no goalie in net)."""
    rows = conn.execute(
        """
        SELECT event_id, game_id FROM events
        WHERE event_type = 'goal' AND strength_state = 'EN' AND goalie_player_id IS NOT NULL
        """
    ).fetchall()
    return [DataQualityIssue("empty_net_goal_has_goalie", "warning", r["game_id"], f"event_id={r['event_id']}") for r in rows]


def run_all_checks(conn: sqlite3.Connection, expected_game_ids: list[int] | None = None) -> list[DataQualityIssue]:
    issues: list[DataQualityIssue] = []
    issues += check_duplicate_games(conn)
    if expected_game_ids is not None:
        issues += check_missing_games(conn, expected_game_ids)
    issues += check_home_away_consistency(conn)
    issues += check_impossible_coordinates(conn)
    issues += check_duplicate_events(conn)
    issues += check_strength_state_validity(conn)
    issues += check_empty_net_goal_consistency(conn)
    return issues
