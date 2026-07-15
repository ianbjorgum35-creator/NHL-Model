"""Odds ingestion: manual entry (the default, no-cost path) plus an optional
wrapper around The Odds API for a handful of automated snapshots.

Per Step 4 of the build plan, odds ingestion is deliberately a replaceable,
optional module: the rest of the pipeline (ratings, simulation, pricing)
must keep working with zero rows in the `odds` table. This module only
writes odds; nothing downstream should require it to run first.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

import requests

from nhl_model.pricing.novig import american_to_decimal

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
ODDS_API_SPORT_KEY = "icehockey_nhl"


def record_manual_odds(
    conn: sqlite3.Connection,
    *,
    game_id: int,
    sportsbook: str,
    market: str,          # moneyline | puckline | total
    side: str,             # home | away | over | under
    price_american: int,
    line: float | None = None,
    snapshot_type: str = "manual",
    captured_at: str | None = None,
) -> int:
    """Insert one manually-entered odds quote. This is the recommended path
    while validating the model, per Step 4's no-cost odds strategy.
    """
    captured_at = captured_at or datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """
        INSERT INTO odds (game_id, captured_at, snapshot_type, sportsbook, market, side, line, price_american, price_decimal)
        VALUES (:game_id, :captured_at, :snapshot_type, :sportsbook, :market, :side, :line, :price_american, :price_decimal)
        """,
        {
            "game_id": game_id, "captured_at": captured_at, "snapshot_type": snapshot_type,
            "sportsbook": sportsbook, "market": market, "side": side, "line": line,
            "price_american": price_american, "price_decimal": american_to_decimal(price_american),
        },
    )
    return cur.lastrowid


def fetch_odds_api_snapshot(api_key: str, regions: str = "us", markets: str = "h2h,spreads,totals", timeout: float = 15.0) -> list[dict[str, Any]]:
    """One-shot pull from The Odds API's free tier (500 credits/month).

    Deliberately not looped or scheduled here - Step 4 says to spend the
    free allowance on a few planned snapshots (e.g. market open and
    pregame) rather than polling continuously. Call this explicitly from
    the daily workflow, not on a timer.
    """
    resp = requests.get(
        f"{ODDS_API_BASE}/sports/{ODDS_API_SPORT_KEY}/odds",
        params={"apiKey": api_key, "regions": regions, "markets": markets, "oddsFormat": "american"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def load_odds_api_snapshot(
    conn: sqlite3.Connection,
    events: list[dict[str, Any]],
    game_id_lookup: dict[tuple[str, str, str], int],
    snapshot_type: str = "snapshot",
) -> int:
    """Parse and store an Odds API snapshot.

    game_id_lookup maps (home_team_name, away_team_name, iso_date) -> our
    internal game_id, since the Odds API identifies games by team names and
    commence time rather than the NHL's own game id.
    """
    n = 0
    captured_at = datetime.now(timezone.utc).isoformat()
    for event in events:
        home_name, away_name = event.get("home_team"), event.get("away_team")
        commence_date = (event.get("commence_time") or "")[:10]
        game_id = game_id_lookup.get((home_name, away_name, commence_date))
        if game_id is None:
            continue
        for bookmaker in event.get("bookmakers", []):
            book_name = bookmaker.get("key", "unknown")
            for market in bookmaker.get("markets", []):
                market_key = market.get("key")
                market_name = {"h2h": "moneyline", "spreads": "puckline", "totals": "total"}.get(market_key)
                if market_name is None:
                    continue
                for outcome in market.get("outcomes", []):
                    side = _outcome_to_side(outcome, home_name, away_name, market_name)
                    price_american = outcome.get("price")
                    if side is None or price_american is None:
                        continue
                    conn.execute(
                        """
                        INSERT INTO odds (game_id, captured_at, snapshot_type, sportsbook, market, side, line, price_american, price_decimal)
                        VALUES (:game_id, :captured_at, :snapshot_type, :sportsbook, :market, :side, :line, :price_american, :price_decimal)
                        """,
                        {
                            "game_id": game_id, "captured_at": captured_at, "snapshot_type": snapshot_type,
                            "sportsbook": book_name, "market": market_name, "side": side,
                            "line": outcome.get("point"), "price_american": price_american,
                            "price_decimal": american_to_decimal(price_american),
                        },
                    )
                    n += 1
    return n


def _outcome_to_side(outcome: dict[str, Any], home_name: str | None, away_name: str | None, market_name: str) -> str | None:
    name = outcome.get("name")
    if market_name == "total":
        return name.lower() if name else None  # "Over" / "Under"
    if name == home_name:
        return "home"
    if name == away_name:
        return "away"
    return None
