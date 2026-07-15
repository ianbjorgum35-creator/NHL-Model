import sqlite3

import pytest

from nhl_model.db.db import SCHEMA_PATH
from nhl_model.validate import (
    check_duplicate_games, check_empty_net_goal_consistency, check_home_away_consistency,
    check_impossible_coordinates, check_missing_games, check_strength_state_validity,
)


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA_PATH.read_text())
    c.execute("INSERT INTO teams (team_id, franchise_id, abbrev, full_name) VALUES (1,1,'HOM','Home')")
    c.execute("INSERT INTO teams (team_id, franchise_id, abbrev, full_name) VALUES (2,2,'AWY','Away')")
    yield c
    c.close()


def test_no_issues_on_clean_data(conn):
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, game_date, home_team_id, away_team_id, home_score, away_score, game_state) "
        "VALUES (1, '20252026', 'regular', '2026-01-01', 1, 2, 3, 2, 'final')"
    )
    conn.commit()
    assert check_duplicate_games(conn) == []
    assert check_home_away_consistency(conn) == []
    assert check_missing_games(conn, [1]) == []


def test_detects_missing_game():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA_PATH.read_text())
    issues = check_missing_games(c, [42, 43])
    assert {i.game_id for i in issues} == {42, 43}


def test_detects_final_game_with_tied_score(conn):
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, game_date, home_team_id, away_team_id, home_score, away_score, game_state) "
        "VALUES (2, '20252026', 'regular', '2026-01-01', 1, 2, 3, 3, 'final')"
    )
    conn.commit()
    issues = check_home_away_consistency(conn)
    assert any(i.check == "final_game_tied" for i in issues)


def test_detects_impossible_coordinates(conn):
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, game_date, home_team_id, away_team_id, game_state) "
        "VALUES (3, '20252026', 'regular', '2026-01-01', 1, 2, 'final')"
    )
    conn.execute(
        "INSERT INTO events (game_id, period, period_time_seconds, game_seconds, event_type, x_coord, y_coord) "
        "VALUES (3, 1, 10, 10, 'shot-on-goal', 150.0, 0.0)"
    )
    conn.commit()
    issues = check_impossible_coordinates(conn)
    assert len(issues) == 1
    assert issues[0].game_id == 3


def test_valid_coordinates_pass(conn):
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, game_date, home_team_id, away_team_id, game_state) "
        "VALUES (4, '20252026', 'regular', '2026-01-01', 1, 2, 'final')"
    )
    conn.execute(
        "INSERT INTO events (game_id, period, period_time_seconds, game_seconds, event_type, x_coord, y_coord) "
        "VALUES (4, 1, 10, 10, 'shot-on-goal', 80.0, 20.0)"
    )
    conn.commit()
    assert check_impossible_coordinates(conn) == []


def test_detects_empty_net_goal_with_goalie_listed(conn):
    conn.execute("INSERT INTO players (player_id, full_name) VALUES (999, 'Test Goalie')")
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, game_date, home_team_id, away_team_id, game_state) "
        "VALUES (5, '20252026', 'regular', '2026-01-01', 1, 2, 'final')"
    )
    conn.execute(
        "INSERT INTO events (game_id, period, period_time_seconds, game_seconds, event_type, strength_state, goalie_player_id, is_goal) "
        "VALUES (5, 3, 1190, 3590, 'goal', 'EN', 999, 1)"
    )
    conn.commit()
    issues = check_empty_net_goal_consistency(conn)
    assert len(issues) == 1
