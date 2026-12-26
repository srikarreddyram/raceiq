"""Races already run: a report on any one of them, and stats across them all.

GET /races/{race_id}/report   race_history/report.py
GET /stats                    what can be asked
GET /stats/{key}              one stat, ranked, with filters: race_history/stats.py
"""

from __future__ import annotations

from typing import Literal

import duckdb
from fastapi import APIRouter, Depends, HTTPException, Query

from race_history import stats
from race_history.report import report
from serving.api.db import get_db
from serving.api.schemas import RaceReport, StatAnswer, StatInfo, StatRow

router = APIRouter(tags=["history"])

NOT_BUILT = "The race history tables aren't built yet. Build them with: uv run python -m pipelines.gold.run"


def _info(s: stats.Stat) -> StatInfo:
    return StatInfo(**{k: getattr(s, k) for k in ("key", "group", "name", "what", "unit", "digits", "low_first", "signed")}, by=stats.rankable(s))


@router.get("/races/{race_id}/report", response_model=RaceReport)
def get_race_report(race_id: str, con: duckdb.DuckDBPyConnection = Depends(get_db)) -> RaceReport:
    try:
        return RaceReport(**report(con, race_id))
    except LookupError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except duckdb.CatalogException as exc:
        raise HTTPException(503, detail=NOT_BUILT) from exc


@router.get("/stats", response_model=list[StatInfo])
def list_stats() -> list[StatInfo]:
    return [_info(s) for s in stats.CATALOG]


@router.get("/stats/{key}", response_model=StatAnswer)
def get_stat(
    key: str,
    by: Literal["driver", "team", "circuit", "season", "race"] = "driver",
    first: int = Query(2018, description="First season counted"),
    last: int = Query(2100, description="Last season counted"),
    circuit: str | None = None,
    weather: Literal["all", "dry", "wet"] = "all",
    limit: int = Query(60, ge=1, le=200),
    con: duckdb.DuckDBPyConnection = Depends(get_db),
) -> StatAnswer:
    try:
        answer = stats.query(con, key, by, first, last, circuit, weather, limit)
        names = stats.names(con)
    except LookupError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except duckdb.CatalogException as exc:
        raise HTTPException(503, detail=NOT_BUILT) from exc
    stat = answer["stat"]

    def name(row: dict) -> str:
        if by == "race" and row["driver_id"]:
            return f"{names['driver'].get(row['driver_id'], row['driver_id'])}, {names['race'].get(row['race_id'], row['race_id'])}"
        return names.get(by, {}).get(row["id"], row["id"])

    of = "undercuts" if stat.weight else "starts" if stat.table == stats.CARS else "races"
    return StatAnswer(stat=_info(stat), by=by, races=answer["races"], of=of, least=answer["least"], rows=[StatRow(name=name(r), **r) for r in answer["rows"]])
