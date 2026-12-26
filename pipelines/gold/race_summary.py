"""gold.race_results and gold.race_summary: every race already run, one row
per car and one per race, from race_history/.

Places gained by cause, race pace on equal terms, stops, undercuts and laps
led. Reads gold.lap_features and the official results; nothing here feeds the
models, which must not see how a race turned out.
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd

from race_history.load import load_all
from race_history.summary import summarise

logger = logging.getLogger(__name__)


def build(con: duckdb.DuckDBPyConnection) -> None:
    cars, races = zip(*(summarise(race) for race in load_all(con)))
    results = pd.concat([c for c in cars], ignore_index=True)
    summary = pd.DataFrame(list(races))
    circuits = con.execute("SELECT season, round, circuit_id, race_name AS name, date FROM bronze.ergast_schedule").df()
    summary = summary.merge(circuits, on=["season", "round"], how="left")
    results = results.merge(summary[["race_id", "circuit_id", "wet"]], on="race_id", how="left")
    for name, table in (("race_results", results), ("race_summary", summary)):
        con.register("_table", table)
        con.execute(f"CREATE OR REPLACE TABLE gold.{name} AS SELECT * FROM _table")
        con.unregister("_table")
        logger.info("gold.%s: %s rows", name, len(table))
