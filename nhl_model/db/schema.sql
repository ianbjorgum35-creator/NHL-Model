-- NHL model database schema (SQLite).
--
-- Layering convention (enforced by the ingest/feature code, not by SQL):
--   raw tables       (games, events, rosters, shifts, goalie_games, odds)   -> never overwritten, append-only
--   clean tables     (same tables, after validation fixes are applied)     -> standardized identifiers/timestamps
--   model-ready      (team_game_stats, feature_snapshots)                  -> derived, rebuildable from raw+clean
--
-- All "rolling" features must be computed from data strictly before the
-- game they describe (see nhl_model/features/rolling.py). This schema does
-- not enforce that; it only stores whatever the feature layer computes.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Identifiers
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS teams (
    team_id       INTEGER PRIMARY KEY,   -- NHL API franchise/team id
    franchise_id  INTEGER,
    abbrev        TEXT NOT NULL,         -- current abbreviation
    full_name     TEXT NOT NULL,
    first_season  TEXT,
    last_season   TEXT                    -- NULL if still active under this identity
);

-- Historical abbreviations/names so joins never rely on the current abbrev
-- (handles relocations/renames, e.g. ARI -> UTA).
CREATE TABLE IF NOT EXISTS team_identity_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id       INTEGER NOT NULL REFERENCES teams(team_id),
    abbrev        TEXT NOT NULL,
    full_name     TEXT NOT NULL,
    start_date    TEXT NOT NULL,
    end_date      TEXT                    -- NULL = still current
);

CREATE TABLE IF NOT EXISTS players (
    player_id       INTEGER PRIMARY KEY,  -- NHL API player id
    full_name       TEXT NOT NULL,
    position        TEXT,                 -- L/R/C/D/G
    shoots_catches  TEXT,
    birth_date      TEXT
);

CREATE TABLE IF NOT EXISTS rosters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id       INTEGER NOT NULL REFERENCES players(player_id),
    team_id         INTEGER NOT NULL REFERENCES teams(team_id),
    season          TEXT NOT NULL,
    effective_date  TEXT NOT NULL,        -- date this assignment took effect
    end_date        TEXT,                 -- NULL = still on roster as of effective_date's info
    UNIQUE(player_id, team_id, season, effective_date)
);

-- ---------------------------------------------------------------------------
-- Games
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS games (
    game_id           INTEGER PRIMARY KEY,   -- NHL API game id (permanent)
    season            TEXT NOT NULL,
    game_type         TEXT NOT NULL,         -- preseason | regular | playoff
    game_date         TEXT NOT NULL,         -- local game date (ISO)
    start_time_utc    TEXT,
    venue             TEXT,
    neutral_site      INTEGER NOT NULL DEFAULT 0,
    home_team_id      INTEGER NOT NULL REFERENCES teams(team_id),
    away_team_id      INTEGER NOT NULL REFERENCES teams(team_id),
    home_score        INTEGER,              -- final score (incl. OT/SO)
    away_score        INTEGER,
    home_score_reg    INTEGER,              -- regulation-only score
    away_score_reg    INTEGER,
    went_ot           INTEGER NOT NULL DEFAULT 0,
    went_so           INTEGER NOT NULL DEFAULT 0,
    game_state        TEXT NOT NULL DEFAULT 'scheduled',  -- scheduled|live|final|postponed
    rescheduled_from  INTEGER REFERENCES games(game_id),
    source            TEXT NOT NULL DEFAULT 'nhl_api',
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_games_date ON games(game_date);
CREATE INDEX IF NOT EXISTS idx_games_teams ON games(home_team_id, away_team_id);

-- ---------------------------------------------------------------------------
-- Play-by-play events (shot-level detail; xg populated from MoneyPuck first,
-- later replaced by an in-house shot model without changing this schema)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS events (
    event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id             INTEGER NOT NULL REFERENCES games(game_id),
    period              INTEGER NOT NULL,
    period_time_seconds INTEGER NOT NULL,
    game_seconds        INTEGER NOT NULL,
    event_type          TEXT NOT NULL,      -- shot|missed_shot|blocked_shot|goal|penalty|faceoff|...
    team_id             INTEGER REFERENCES teams(team_id),
    strength_state      TEXT,               -- 5v5|5v4|4v5|4v4|3v3|EN|...
    home_score_state    INTEGER,
    away_score_state    INTEGER,
    x_coord             REAL,
    y_coord             REAL,
    shot_type           TEXT,
    shooter_player_id   INTEGER REFERENCES players(player_id),
    goalie_player_id    INTEGER REFERENCES players(player_id),
    is_goal             INTEGER NOT NULL DEFAULT 0,
    danger_tier         TEXT,               -- high|medium|low
    xg                  REAL,               -- expected-goal value for this attempt
    xg_source           TEXT,               -- moneypuck|in_house_v1|...
    prior_event_type    TEXT,
    prior_event_x       REAL,
    prior_event_y       REAL,
    seconds_since_prior REAL,
    is_rebound          INTEGER NOT NULL DEFAULT 0,
    is_rush             INTEGER NOT NULL DEFAULT 0,
    source              TEXT NOT NULL DEFAULT 'nhl_api'
);

CREATE INDEX IF NOT EXISTS idx_events_game ON events(game_id);
CREATE INDEX IF NOT EXISTS idx_events_team ON events(game_id, team_id);

-- ---------------------------------------------------------------------------
-- Shifts / on-ice time
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS shifts (
    shift_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id           INTEGER NOT NULL REFERENCES games(game_id),
    player_id         INTEGER NOT NULL REFERENCES players(player_id),
    team_id           INTEGER NOT NULL REFERENCES teams(team_id),
    period            INTEGER NOT NULL,
    start_seconds     INTEGER NOT NULL,
    end_seconds       INTEGER NOT NULL,
    duration_seconds  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_shifts_game_player ON shifts(game_id, player_id);

-- ---------------------------------------------------------------------------
-- Goalies
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS goalie_games (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id           INTEGER NOT NULL REFERENCES games(game_id),
    goalie_id         INTEGER NOT NULL REFERENCES players(player_id),
    team_id           INTEGER NOT NULL REFERENCES teams(team_id),
    is_starter        INTEGER NOT NULL DEFAULT 0,
    toi_seconds       INTEGER,
    shots_faced       INTEGER,
    goals_against     INTEGER,
    xga               REAL,              -- expected goals against while this goalie was on ice
    gsax              REAL,              -- xga - goals_against (goals saved above expected)
    rest_days         INTEGER,           -- days since this goalie's previous appearance
    games_last_7d     INTEGER,
    games_last_14d    INTEGER,
    UNIQUE(game_id, goalie_id)
);

CREATE INDEX IF NOT EXISTS idx_goalie_games_goalie ON goalie_games(goalie_id);

-- ---------------------------------------------------------------------------
-- Team-game aggregated statistics (model-ready layer, one row per
-- team/game/strength_state). strength_state = 'all' is the sum across states.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS team_game_stats (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id            INTEGER NOT NULL REFERENCES games(game_id),
    team_id            INTEGER NOT NULL REFERENCES teams(team_id),
    is_home            INTEGER NOT NULL,
    strength_state     TEXT NOT NULL,   -- 5v5|pp|pk|other_ev|empty_net|all
    toi_seconds        REAL NOT NULL,
    corsi_for          REAL, corsi_against REAL,
    fenwick_for        REAL, fenwick_against REAL,
    xgf                REAL, xga REAL,
    hd_xgf             REAL, hd_xga REAL,
    md_xgf             REAL, md_xga REAL,
    ld_xgf             REAL, ld_xga REAL,
    rebounds_for       REAL, rebounds_against REAL,
    rush_for           REAL, rush_against REAL,
    goals_for          REAL, goals_against REAL,
    penalties_drawn    REAL, penalties_taken REAL,
    UNIQUE(game_id, team_id, strength_state)
);

CREATE INDEX IF NOT EXISTS idx_tgs_team ON team_game_stats(team_id, strength_state);

-- ---------------------------------------------------------------------------
-- Odds
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS odds (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id          INTEGER NOT NULL REFERENCES games(game_id),
    captured_at      TEXT NOT NULL,      -- UTC timestamp of this snapshot
    snapshot_type    TEXT NOT NULL,      -- opener|snapshot|close|manual
    sportsbook       TEXT NOT NULL,
    market           TEXT NOT NULL,      -- moneyline|puckline|total
    side             TEXT NOT NULL,      -- home|away|over|under
    line             REAL,               -- spread (puckline) or total line; NULL for moneyline
    price_american   INTEGER NOT NULL,
    price_decimal    REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_odds_game ON odds(game_id, market, captured_at);

-- ---------------------------------------------------------------------------
-- Feature snapshots (exact model inputs available at a given checkpoint)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS feature_snapshots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id       INTEGER NOT NULL REFERENCES games(game_id),
    checkpoint    TEXT NOT NULL,   -- opening|market_open|gameday_morning|lineup_confirmed|goalie_confirmed|pregame
    captured_at   TEXT NOT NULL,
    feature_json  TEXT NOT NULL,   -- JSON blob of the exact feature vector used
    UNIQUE(game_id, checkpoint)
);

-- ---------------------------------------------------------------------------
-- Predictions
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS predictions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id            INTEGER NOT NULL REFERENCES games(game_id),
    checkpoint         TEXT NOT NULL,
    model_version      TEXT NOT NULL,
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    lambda_home        REAL NOT NULL,
    lambda_away        REAL NOT NULL,
    home_win_prob_reg  REAL NOT NULL,   -- regulation-only home win prob
    away_win_prob_reg  REAL NOT NULL,
    tie_prob_reg       REAL NOT NULL,
    home_win_prob      REAL NOT NULL,   -- final (incl. OT/SO) home win prob
    away_win_prob      REAL NOT NULL,
    score_matrix_json  TEXT NOT NULL,
    puckline_json      TEXT NOT NULL,
    totals_json        TEXT NOT NULL,
    fair_odds_json      TEXT NOT NULL,
    n_simulations      INTEGER NOT NULL,
    UNIQUE(game_id, checkpoint, model_version)
);

-- ---------------------------------------------------------------------------
-- Bets and results
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS bets (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id            INTEGER REFERENCES predictions(id),
    game_id                  INTEGER NOT NULL REFERENCES games(game_id),
    market                   TEXT NOT NULL,
    side                     TEXT NOT NULL,
    line                     REAL,
    price_taken_american     INTEGER NOT NULL,
    model_prob_at_placement  REAL NOT NULL,
    edge_at_placement        REAL NOT NULL,
    stake                    REAL NOT NULL,
    closing_price_american   INTEGER,
    clv                      REAL,
    result                   TEXT NOT NULL DEFAULT 'pending',  -- win|loss|push|pending
    placed_at                TEXT NOT NULL DEFAULT (datetime('now')),
    settled_at               TEXT
);

CREATE INDEX IF NOT EXISTS idx_bets_game ON bets(game_id);
