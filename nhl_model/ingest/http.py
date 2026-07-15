"""Polite, cached HTTP fetching shared by the ingest modules.

The NHL's api-web.nhle.com endpoints are unofficially documented and can
change without notice, and the NHL's terms prohibit unauthorized automated
scraping/harvesting. This module exists to make ingestion deliberately
conservative: every response is cached to the raw layer and re-fetched only
when the caller explicitly asks for a refresh, requests are throttled, and
failures are surfaced rather than retried aggressively.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from nhl_model.config import RAW_DIR

DEFAULT_MIN_INTERVAL_SECONDS = 1.0
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_MAX_RETRIES = 3

_last_request_ts: float = 0.0


def _throttle(min_interval: float) -> None:
    global _last_request_ts
    elapsed = time.monotonic() - _last_request_ts
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _last_request_ts = time.monotonic()


def cache_path(subdir: str, key: str) -> Path:
    safe_key = key.replace("/", "_").replace("?", "_").replace("&", "_")
    d = RAW_DIR / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe_key}.json"


def fetch_json(
    url: str,
    *,
    cache_subdir: str,
    cache_key: str,
    force_refresh: bool = False,
    min_interval: float = DEFAULT_MIN_INTERVAL_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch JSON, serving from the raw-layer cache unless force_refresh.

    Caching to disk means re-running an ingest job never re-hits the
    network for games that are already final, which keeps polling volume
    low and gives us the "untouched raw source" layer required by Step 3.
    """
    path = cache_path(cache_subdir, cache_key)
    if path.exists() and not force_refresh:
        return json.loads(path.read_text())

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        _throttle(min_interval)
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "nhl-model-research/0.1"})
            resp.raise_for_status()
            data = resp.json()
            path.write_text(json.dumps(data))
            return data
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    assert last_exc is not None
    raise last_exc
