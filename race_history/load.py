"""One race's laps and results, cleaned the same way for everything here."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from models.common.data import is_classified

WET_TYRES = ("INTERMEDIATE", "WET")
TYRES = {"HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", *WET_TYRES}
# On the entry list, never raced: no start to gain places from.
NOT_STARTED = ("Did not start", "Withdrew", "Illness", "Did not qualify", "Did not prequalify")

_LAPS = """
SELECT race_id, driver_id, team_id, lap_number AS lap, current_position AS pos, gap_to_leader AS gap, gap_to_car_ahead AS ahead,
       lap_time_seconds AS t, compound, tyre_age, stint_number AS stint, is_pit_lap AS pit, pit_stop_duration AS pit_s,
       safety_car_active AS sc, vsc_active AS vsc, red_flag_active AS red, yellow_active AS yellow, track_temp, air_temp, rainfall_flag AS rain
FROM gold.lap_features
"""
_RESULTS = """
SELECT season || '_' || round AS race_id, season, round, driver_id, driver_code AS code, constructor_id AS team_id, grid, position, status,
       laps_completed AS laps, points, finish_time_millis / 1000.0 AS time_s
FROM bronze.ergast_results
"""


@dataclass
class Race:
    race_id: str
    laps: pd.DataFrame  # one row per car per lap, in order
    results: pd.DataFrame  # one row per car, in finishing order, indexed by driver_id

    @property
    def total(self) -> int:
        return int(self.laps["lap"].max()) if len(self.laps) else 0


def _clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps["compound"] = laps["compound"].where(laps["compound"].isin(TYRES))
    # DuckDB hands nullable integers back; plain floats keep comparisons with a missing value False instead of <NA>.
    for number in ("stint", "tyre_age", "pit_s", "pos", "gap", "ahead", "t"):
        laps[number] = laps[number].astype("float64")
    for flag in ("pit", "sc", "vsc", "red", "yellow", "rain"):
        laps[flag] = laps[flag].fillna(False).astype(bool)
    laps["green"] = ~(laps["sc"] | laps["vsc"] | laps["red"] | laps["yellow"])
    return laps.sort_values(["driver_id", "lap"])


def _clean_results(results: pd.DataFrame) -> pd.DataFrame:
    r = results.copy()
    r["classified"] = r["status"].map(is_classified)
    r["started"] = ~(r["status"].isin(NOT_STARTED) & (r["laps"].fillna(0) == 0))
    r["pit_lane_start"] = r["grid"] == 0
    # A pit-lane start is recorded as grid 0: those cars go off last.
    r["grid_rank"] = r["grid"].where(r["grid"] > 0, 100 + r["position"]).rank(method="first").astype(int)
    return r.sort_values("position").set_index("driver_id")


def load(con: duckdb.DuckDBPyConnection, race_id: str) -> Race:
    results = con.execute(f"SELECT * FROM ({_RESULTS}) WHERE race_id = ?", [race_id]).df()
    if results.empty:
        raise LookupError(f"No result for race {race_id!r}")
    laps = con.execute(f"{_LAPS} WHERE race_id = ?", [race_id]).df()
    return Race(race_id, _clean_laps(laps), _clean_results(results))


def load_all(con: duckdb.DuckDBPyConnection) -> list[Race]:
    """Every race with a result, oldest first. Italy 2018 has a result and no laps."""
    laps = dict(tuple(_clean_laps(con.execute(_LAPS).df()).groupby("race_id")))
    none = con.execute(f"{_LAPS} LIMIT 0").df()
    out = []
    for race_id, results in con.execute(f"{_RESULTS} ORDER BY season, round").df().groupby("race_id", sort=False):
        out.append(Race(race_id, laps[race_id] if race_id in laps else _clean_laps(none), _clean_results(results)))
    return out


def grid_of(race: Race, column: str) -> pd.DataFrame:
    """laps x cars, for one column; NaN where a car has no such lap."""
    wide = race.laps.pivot_table(index="lap", columns="driver_id", values=column, aggfunc="first", dropna=False)
    return wide.reindex(index=range(1, race.total + 1), columns=race.results.index)


def median_racing_lap(race: Race) -> pd.Series:
    clean = race.laps[race.laps["green"] & ~race.laps["pit"] & (race.laps["lap"] > 1)]
    return clean.groupby("driver_id")["t"].median().reindex(race.results.index).astype(np.float64)
