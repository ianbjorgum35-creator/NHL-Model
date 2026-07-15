"""Ingestion from the NHL's public JSON API (api-web.nhle.com).

These endpoints are unofficially documented community knowledge, not a
published contract, and can change shape or disappear. Every parser below
is defensive (uses .get() with fallbacks) and raises a clear error if a
field it truly needs is missing, rather than silently inserting bad data.

Functions here only fetch + parse into plain dicts/lists. Writing to the
raw DB tables is done by the `load_*` functions so callers can inspect
parsed output before it touches the database.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from typing import Any, Iterable

from nhl_model.ingest.http import fetch_json

API_BASE = "https://api-web.nhle.com/v1"

GAME_TYPE_MAP = {1: "preseason", 2: "regular", 3: "playoff"}


# ---------------------------------------------------------------------------
# Fetchers
# ---------------------------------------------------------------------------

def fetch_schedule_for_date(game_date: date | str, force_refresh: bool = False) -> dict[str, Any]:
    d = game_date if isinstance(game_date, str) else game_date.isoformat()
    return fetch_json(
        f"{API_BASE}/schedule/{d}",
        cache_subdir="schedule",
        cache_key=d,
        force_refresh=force_refresh,
    )


def fetch_club_schedule_season(team_abbrev: str, season: str, force_refresh: bool = False) -> dict[str, Any]:
    """season like '20242025'."""
    return fetch_json(
        f"{API_BASE}/club-schedule-season/{team_abbrev}/{season}",
        cache_subdir="club_schedule",
        cache_key=f"{team_abbrev}_{season}",
        force_refresh=force_refresh,
    )


def fetch_boxscore(game_id: int, force_refresh: bool = False) -> dict[str, Any]:
    return fetch_json(
        f"{API_BASE}/gamecenter/{game_id}/boxscore",
        cache_subdir="boxscore",
        cache_key=str(game_id),
        force_refresh=force_refresh,
    )


def fetch_play_by_play(game_id: int, force_refresh: bool = False) -> dict[str, Any]:
    return fetch_json(
        f"{API_BASE}/gamecenter/{game_id}/play-by-play",
        cache_subdir="play_by_play",
        cache_key=str(game_id),
        force_refresh=force_refresh,
    )


def fetch_standings(as_of_date: date | str, force_refresh: bool = False) -> dict[str, Any]:
    d = as_of_date if isinstance(as_of_date, str) else as_of_date.isoformat()
    return fetch_json(
        f"{API_BASE}/standings/{d}",
        cache_subdir="standings",
        cache_key=d,
        force_refresh=force_refresh,
    )


# ---------------------------------------------------------------------------
# Parsers: raw JSON -> plain dict rows matching db/schema.sql columns
# ---------------------------------------------------------------------------

def parse_schedule_games(schedule_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a schedule payload's `gameWeek[].games[]` into game rows."""
    rows: list[dict[str, Any]] = []
    for week in schedule_payload.get("gameWeek", []):
        for g in week.get("games", []):
            rows.append(_parse_game_summary(g))
    return rows


def _parse_game_summary(g: dict[str, Any]) -> dict[str, Any]:
    home = g.get("homeTeam", {})
    away = g.get("awayTeam", {})
    game_state = g.get("gameState", "FUT")
    state_map = {
        "FUT": "scheduled", "PRE": "scheduled",
        "LIVE": "live", "CRIT": "live",
        "FINAL": "final", "OFF": "final",
        "PPD": "postponed",
    }
    period_descriptor = g.get("periodDescriptor", {}) or {}
    ot = period_descriptor.get("periodType") == "OT"
    so = period_descriptor.get("periodType") == "SO"
    return {
        "game_id": g["id"],
        "season": str(g.get("season", "")),
        "game_type": GAME_TYPE_MAP.get(g.get("gameType"), "regular"),
        "game_date": g.get("gameDate") or (g.get("startTimeUTC", "")[:10]),
        "start_time_utc": g.get("startTimeUTC"),
        "venue": (g.get("venue") or {}).get("default"),
        "neutral_site": int(bool(g.get("neutralSite", False))),
        "home_team_id": home.get("id"),
        "away_team_id": away.get("id"),
        "home_score": home.get("score"),
        "away_score": away.get("score"),
        # Regulation-only score requires the play-by-play/linescore, not the
        # schedule summary; left NULL here and filled in by load_boxscore.
        "home_score_reg": None,
        "away_score_reg": None,
        "went_ot": int(bool(ot)),
        "went_so": int(bool(so)),
        "game_state": state_map.get(game_state, "scheduled"),
    }


def parse_play_by_play_events(pbp_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a play-by-play payload's `plays[]` into event rows.

    Danger tiers and xG are NOT computed here - this module only captures
    what the NHL feed itself reports (coordinates, event type, strength,
    shooter/goalie, shot type). xG is attached later from MoneyPuck
    (features/xg_aggregate.py) or an in-house shot model, matched on
    game_id + period + period_time + coordinates.
    """
    game_id = pbp_payload.get("id")
    home_team_id = (pbp_payload.get("homeTeam") or {}).get("id")
    away_team_id = (pbp_payload.get("awayTeam") or {}).get("id")
    rows: list[dict[str, Any]] = []
    prior: dict[str, Any] | None = None

    for play in pbp_payload.get("plays", []):
        details = play.get("details", {}) or {}
        event_type = play.get("typeDescKey", "")
        period = (play.get("periodDescriptor") or {}).get("number", 0)
        period_time = play.get("timeInPeriod", "0:00")
        period_seconds = _mmss_to_seconds(period_time)
        game_seconds = (period - 1) * 20 * 60 + period_seconds if period else period_seconds

        team_id = details.get("eventOwnerTeamId")
        is_goal = event_type == "goal"
        is_shot_event = event_type in ("shot-on-goal", "missed-shot", "blocked-shot", "goal")

        row = {
            "game_id": game_id,
            "period": period,
            "period_time_seconds": period_seconds,
            "game_seconds": game_seconds,
            "event_type": event_type,
            "team_id": team_id,
            "strength_state": _strength_state(play, home_team_id, away_team_id, team_id),
            "home_score_state": details.get("homeScore"),
            "away_score_state": details.get("awayScore"),
            "x_coord": details.get("xCoord"),
            "y_coord": details.get("yCoord"),
            "shot_type": details.get("shotType"),
            "shooter_player_id": details.get("scoringPlayerId") or details.get("shootingPlayerId"),
            "goalie_player_id": details.get("goalieInNetId"),
            "is_goal": int(is_goal),
            "danger_tier": None,
            "xg": None,
            "xg_source": None,
            "prior_event_type": prior["event_type"] if prior else None,
            "prior_event_x": prior["x_coord"] if prior else None,
            "prior_event_y": prior["y_coord"] if prior else None,
            "seconds_since_prior": (game_seconds - prior["game_seconds"]) if prior else None,
            "is_rebound": int(
                bool(prior and prior["event_type"] in ("shot-on-goal", "goal") and (game_seconds - prior["game_seconds"]) <= 3)
            ),
            "is_rush": int(
                bool(prior and prior["event_type"] in ("takeaway", "giveaway", "faceoff") and (game_seconds - prior["game_seconds"]) <= 4)
            ),
        }
        if is_shot_event:
            rows.append(row)
        prior = {"event_type": event_type, "x_coord": details.get("xCoord"), "y_coord": details.get("yCoord"), "game_seconds": game_seconds}
    return rows


def _mmss_to_seconds(mmss: str) -> int:
    try:
        m, s = mmss.split(":")
        return int(m) * 60 + int(s)
    except (ValueError, AttributeError):
        return 0


def _strength_state(play: dict[str, Any], home_team_id: int | None, away_team_id: int | None, event_team_id: int | None) -> str | None:
    situation = play.get("situationCode")  # e.g. "1551" = away goalie/skaters, home skaters/goalie
    if not situation or len(situation) != 4 or event_team_id is None:
        return None
    away_goalie, away_skaters, home_skaters, home_goalie = (int(c) for c in situation)
    # A pulled goalie (either side) is bucketed as "EN" regardless of the
    # resulting skater counts, matching the empty_net strength_state used
    # in the team_game_stats/moneypuck aggregation layer.
    if away_goalie == 0 or home_goalie == 0:
        return "EN"
    is_home_event = event_team_id == home_team_id
    for_skaters, against_skaters = (home_skaters, away_skaters) if is_home_event else (away_skaters, home_skaters)
    return f"{for_skaters}v{against_skaters}"


# ---------------------------------------------------------------------------
# Loaders: upsert parsed rows into the raw DB layer
# ---------------------------------------------------------------------------

def load_games(conn: sqlite3.Connection, games: Iterable[dict[str, Any]]) -> int:
    n = 0
    now = datetime.utcnow().isoformat()
    for g in games:
        conn.execute(
            """
            INSERT INTO games (
                game_id, season, game_type, game_date, start_time_utc, venue,
                neutral_site, home_team_id, away_team_id, home_score, away_score,
                home_score_reg, away_score_reg, went_ot, went_so, game_state,
                created_at, updated_at
            ) VALUES (
                :game_id, :season, :game_type, :game_date, :start_time_utc, :venue,
                :neutral_site, :home_team_id, :away_team_id, :home_score, :away_score,
                :home_score_reg, :away_score_reg, :went_ot, :went_so, :game_state,
                :created_at, :updated_at
            )
            ON CONFLICT(game_id) DO UPDATE SET
                home_score=excluded.home_score, away_score=excluded.away_score,
                home_score_reg=excluded.home_score_reg, away_score_reg=excluded.away_score_reg,
                went_ot=excluded.went_ot, went_so=excluded.went_so,
                game_state=excluded.game_state, updated_at=excluded.updated_at
            """,
            {**g, "created_at": now, "updated_at": now},
        )
        n += 1
    return n


def load_events(conn: sqlite3.Connection, game_id: int, events: Iterable[dict[str, Any]]) -> int:
    """Replace all events for a game (play-by-play is fetched whole per game,
    so a delete+reinsert is simpler and safer than trying to diff)."""
    conn.execute("DELETE FROM events WHERE game_id = ?", (game_id,))
    n = 0
    for e in events:
        conn.execute(
            """
            INSERT INTO events (
                game_id, period, period_time_seconds, game_seconds, event_type, team_id,
                strength_state, home_score_state, away_score_state, x_coord, y_coord,
                shot_type, shooter_player_id, goalie_player_id, is_goal, danger_tier,
                xg, xg_source, prior_event_type, prior_event_x, prior_event_y,
                seconds_since_prior, is_rebound, is_rush
            ) VALUES (
                :game_id, :period, :period_time_seconds, :game_seconds, :event_type, :team_id,
                :strength_state, :home_score_state, :away_score_state, :x_coord, :y_coord,
                :shot_type, :shooter_player_id, :goalie_player_id, :is_goal, :danger_tier,
                :xg, :xg_source, :prior_event_type, :prior_event_x, :prior_event_y,
                :seconds_since_prior, :is_rebound, :is_rush
            )
            """,
            e,
        )
        n += 1
    return n
