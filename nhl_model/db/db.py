"""SQLite connection + schema initialization.

The raw layer (games, events, rosters, shifts, goalie_games, odds) is
append-only from the ingest modules' point of view: corrections are made by
inserting/updating specific rows after validation (Step 6), never by
dropping and re-scraping blindly. The model-ready layer (team_game_stats,
feature_snapshots, predictions, bets) is fully rebuildable from the raw
layer at any time.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from nhl_model.config import DB_PATH

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create all tables if they don't already exist. Safe to re-run."""
    ddl = SCHEMA_PATH.read_text()
    conn = connect(db_path)
    try:
        conn.executescript(ddl)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def session(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on error."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
