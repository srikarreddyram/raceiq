"""Each race boiled down to one row per car and one row for the race.

`pipelines/gold/race_summary.py` stores these for every race, and `stats`
answers its questions from them, so a number on the Stats page and the same
number in a race report come from the same place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race
from race_history.pace import race_pace
from race_history.places import CAUSES, account
from race_history.stops import LONG_STOP_S, neutralised, pit_stops, undercuts, usual_time
from race_history.tyres import TyreFit, fit_tyres, race_wear, stop_cost

CLEAR_WEAR_SE = 0.03  # s/lap per lap; a race whose wear is vaguer than this gets no figure
GAINS = [f"gain_{c}" for c in CAUSES]


def was_wet(race: Race) -> bool:
    """Most of the field on wet-weather tyres at some point, as race_plan/wet.py counts it."""
    known = race.laps[race.laps["compound"].notna()]
    return bool(len(known) and known["compound"].isin(WET_TYRES).groupby(known["lap"]).mean().max() >= 0.5)


def leaders(race: Race) -> pd.Series:
    """Who led at the end of each lap."""
    first = race.laps[race.laps["pos"] == 1].drop_duplicates("lap").set_index("lap")["driver_id"]
    return first.sort_index()


def dry_tyres(race: Race, curve: bool = True) -> TyreFit | None:
    """The tyre comparison, for races that stayed dry. On a drying track each
    lap suits a different tyre and temperature, and the sums give nonsense
    (Imola 2021: slicks that got quicker with every lap)."""
    return None if was_wet(race) else fit_tyres(race, curve=curve)


def summarise(race: Race, tyres: TyreFit | None = None) -> tuple[pd.DataFrame, dict]:
    """`tyres` saves fitting them again when the caller has done it."""
    r = race.results
    tyres = tyres or dry_tyres(race, curve=False)
    wear, wear_se = race_wear(tyres)
    gains, swaps = account(race)
    stops = pit_stops(race)
    fights = undercuts(race, stops)
    usual = usual_time(stops)
    pace = race_pace(race)
    led = leaders(race).value_counts()
    racing = race.laps[~race.laps["pit"]]
    best = racing.groupby("driver_id")["t"].min()

    cars = r[["season", "round", "code", "team_id", "grid", "grid_rank", "position", "status", "classified", "started", "laps", "points"]].copy()
    cars = cars.join(gains.rename(columns={c: f"gain_{c}" for c in CAUSES})).join(pace)
    normal = stops[(stops["kind"] == "tyres") & (stops["under"] == "green") & (stops["pit_s"] < LONG_STOP_S)]
    has_laps = race.total > 0
    cars["stops"] = stops[stops["kind"] == "tyres"].groupby("driver_id").size().reindex(r.index).fillna(0) if has_laps else np.nan
    cars["pit_vs_field"] = normal.groupby("driver_id")["pit_s"].mean() - usual
    cars["best_lap"] = best
    cars["fastest_lap"] = cars["best_lap"] == best.min() if has_laps else np.nan
    cars["laps_led"] = led.reindex(r.index).fillna(0) if has_laps else np.nan
    under = fights[fights["kind"] == "undercut"]
    cars["undercuts"] = under.groupby("chaser").size().reindex(r.index).fillna(0) if has_laps else np.nan
    cars["undercuts_worked"] = under[under["worked"].eq(True)].groupby("chaser").size().reindex(r.index).fillna(0) if has_laps else np.nan

    # Race pace against the teammate, where both have one.
    mates = cars["pace"].groupby(cars["team_id"])
    cars["pace_vs_teammate"] = np.where(mates.transform("count") == 2, 2 * (cars["pace"] - mates.transform("mean")), np.nan)
    cars["tyre_care"] = tyres.care["care"].reindex(cars.index) if tyres else np.nan
    cars["race_id"] = race.race_id

    spans = neutralised(race)
    order = leaders(race)
    runner_up = r["time_s"].iloc[1] - r["time_s"].iloc[0] if len(r) > 1 and r["classified"].iloc[:2].all() else np.nan
    starters = r[r["started"]]
    summary = {
        "race_id": race.race_id,
        "season": int(r["season"].iloc[0]),
        "round": int(r["round"].iloc[0]),
        "laps": race.total or int(r["laps"].max()),
        "winner_id": r.index[0],
        "winner_team_id": r["team_id"].iloc[0],
        "winner_grid": int(r["grid"].iloc[0]),
        "margin_s": float(runner_up) if pd.notna(runner_up) and runner_up >= 0 else np.nan,
        "starters": len(starters),
        "not_classified": int((~starters["classified"]).sum()),
        "wet": was_wet(race) if has_laps else None,
        "lead_changes": int((order != order.shift(1)).sum() - 1) if has_laps else np.nan,
        "leaders": int(order.nunique()) if has_laps else np.nan,
        "passes": int(swaps["pass"].sum()) if has_laps else np.nan,
        "sc_laps": sum(s["to"] - s["from"] + 1 for s in spans if s["kind"] == "sc") if has_laps else np.nan,
        "vsc_laps": sum(s["to"] - s["from"] + 1 for s in spans if s["kind"] == "vsc") if has_laps else np.nan,
        "red_flags": sum(s["kind"] == "red" for s in spans) if has_laps else np.nan,
        # Finishers only: an early retirement would drag the average down.
        "stops_per_car": float(cars.loc[cars["classified"], "stops"].mean()) if has_laps else np.nan,
        "pit_lane_s": usual,
        "stop_cost_s": stop_cost(race),
        "tyre_wear": wear if wear_se <= CLEAR_WEAR_SE else np.nan,
        "undercuts": len(under) if has_laps else np.nan,
        "undercuts_worked": int(under["worked"].eq(True).sum()) if has_laps else np.nan,
        "track_temp": float(race.laps["track_temp"].mean()) if has_laps else np.nan,
    }
    return cars.reset_index(), summary
