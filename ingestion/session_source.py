"""Where a session's timing comes from: FastF1 if it can, OpenF1 if not.

FastF1 was the only source until Formula 1 put its archive behind a login
in October 2026 (ingestion/openf1/session_tables.py has the details). A
session counts as ingested from either, and bronze prefers FastF1's copy
where there are both.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import requests

from ingestion.config import IngestionConfig
from ingestion.openf1 import session_tables

logger = logging.getLogger(__name__)

FASTF1_HOSTS = ("https://livetiming.formula1.com", "https://livetiming-mirror.fastf1.dev")
SOURCES = ("fastf1", session_tables.DERIVED_SOURCE)


def session_ingested(config: IngestionConfig, season: int, round_number: int, session_type: str) -> bool:
    """results.parquet is the last table either source writes."""
    return any(
        (config.raw_data_root / source / str(season) / str(round_number) / session_type / "results.parquet").exists()
        for source in SOURCES
    )


@lru_cache(maxsize=None)
def fastf1_is_open(season: int) -> bool:
    """Whether FastF1's servers will answer for this season without a login.
    Asked once per season: a closed archive fails every one of a session's
    dozen requests, for every session, each counted against its hourly
    limit."""
    if season < session_tables.FIRST_SEASON:
        return True  # nothing to fall back on, so always worth trying
    for host in FASTF1_HOSTS:
        try:
            if requests.get(f"{host}/static/{season}/Index.json", timeout=15).ok:
                return True
        except requests.RequestException:
            continue
    logger.info("FastF1's archive is closed for %s without an F1TV login; using OpenF1", season)
    return False


def ingest_from_openf1(season: int, race: dict, session_type: str, config: IngestionConfig) -> bool:
    if season < session_tables.FIRST_SEASON:
        return False
    keys = _session_keys(season, race["date"], config)
    if session_type not in keys:
        logger.info("OpenF1 has no %s for %s round %s", session_type, season, race["round"])
        return False
    return session_tables.ingest_session(season, int(race["round"]), race, session_type, keys[session_type], config)


@lru_cache(maxsize=None)
def _session_keys(season: int, race_date: str, config: IngestionConfig) -> dict[str, int]:
    return session_tables.weekend_session_keys(season, race_date, config)
