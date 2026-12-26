"""Pit stops, what they cost, and whether stopping first or last paid.

A stop is a visit that changed the tyres while the race was running. Tyre
changes under a red flag cost nothing, and a drive-through changes no tyres;
both are kept apart so they don't count as stops or skew the times.

`pit_s` is time in the pit lane, entry line to exit line. The stationary time
isn't in the data, and pit lanes differ in length, so cars are compared with
the rest of the field at the same race.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race

LONG_STOP_S = 60.0  # past this the car was being repaired, or parked
CLOSE_S = 3.0  # directly behind by less than this, a stop can take the place
ANSWER_LAPS = 8  # the other car has to stop within this many laps for it to be the same fight
COLUMNS = ["driver_id", "lap", "kind", "under", "tyre_off", "tyre_on", "age_off", "pit_s"]


def pit_stops(race: Race) -> pd.DataFrame:
    laps = race.laps
    if laps.empty:
        return pd.DataFrame(columns=COLUMNS)
    by_car = laps.groupby("driver_id")
    nxt = by_car[["compound", "stint", "red", "lap"]].shift(-1)
    visit = laps[laps["pit"] & laps["pit_s"].notna() & nxt["lap"].notna()].copy()
    after = nxt.loc[visit.index]
    red = visit["red"] | after["red"].eq(True)
    changed = (after["stint"] != visit["stint"]) & after["stint"].notna()
    visit["kind"] = np.select([red, changed], ["red_flag", "tyres"], "no_tyres")
    visit["under"] = np.select([visit["red"], visit["sc"], visit["vsc"]], ["red", "sc", "vsc"], "green")
    visit["tyre_on"] = after["compound"]
    visit = visit.rename(columns={"compound": "tyre_off", "tyre_age": "age_off"})
    return visit[COLUMNS].sort_values(["lap", "driver_id"]).reset_index(drop=True)


def usual_time(stops: pd.DataFrame) -> float:
    """The field's median time in the pit lane for a normal green-flag stop."""
    normal = stops[(stops["kind"] == "tyres") & (stops["under"] == "green") & (stops["pit_s"] < LONG_STOP_S)]
    return float(normal["pit_s"].median()) if len(normal) else float("nan")


def undercuts(race: Race, stops: pd.DataFrame) -> pd.DataFrame:
    """Every fight settled in the pits: one car directly behind another and
    within CLOSE_S, one of them stops, and the other answers within
    ANSWER_LAPS. `chaser` is the car behind. If it stopped first that's an
    undercut, if it stayed out longer an overcut; `worked` is whether it came
    out ahead. Dry tyres and green flags throughout."""
    cols = ["lap", "chaser", "target", "kind", "worked", "answer_lap"]
    if race.laps.empty or stops.empty:
        return pd.DataFrame(columns=cols)
    pos = race.laps.pivot_table(index="lap", columns="driver_id", values="pos", aggfunc="first")
    ahead = race.laps.pivot_table(index="lap", columns="driver_id", values="ahead", aggfunc="first")
    calm = race.laps.assign(calm=~(race.laps["sc"] | race.laps["vsc"] | race.laps["red"])).groupby("lap")["calm"].mean() > 0.5
    real = stops[(stops["kind"] == "tyres") & ~stops["tyre_on"].isin(WET_TYRES) & ~stops["tyre_off"].isin(WET_TYRES)]
    when = {car: sorted(g["lap"]) for car, g in real.groupby("driver_id")}
    out = []
    for lap in range(2, race.total):
        before = pos.loc[lap - 1].dropna() if lap - 1 in pos.index else pd.Series(dtype=float)
        order = before.sort_values().index.tolist()
        for target, chaser in zip(order, order[1:]):
            gap = ahead.at[lap - 1, chaser] if chaser in ahead.columns else np.nan
            if not gap <= CLOSE_S:
                continue
            first = [c for c in (chaser, target) if lap in when.get(c, [])]
            if len(first) != 1:  # neither stopped, or both did
                continue
            other = target if first[0] == chaser else chaser
            answer = next((x for x in when.get(other, []) if lap < x <= lap + ANSWER_LAPS), None)
            again = any(lap < x <= (answer or 0) for x in when[first[0]])
            if answer is None or again or answer + 1 not in pos.index or not calm.reindex(range(lap, answer + 2)).fillna(False).all():
                continue
            a, b = pos.at[answer + 1, chaser], pos.at[answer + 1, target]
            if np.isnan(a) or np.isnan(b):
                continue
            out.append((lap, chaser, target, "undercut" if first[0] == chaser else "overcut", bool(a < b), answer))
    return pd.DataFrame(out, columns=cols)


def neutralised(race: Race) -> list[dict]:
    """Safety cars, virtual safety cars and red flags as spans of laps. A lap
    counts when at least a third of the field was under it."""
    if race.laps.empty:
        return []
    share = race.laps.groupby("lap")[["red", "sc", "vsc"]].mean() >= 1 / 3
    kind = np.select([share["red"], share["sc"], share["vsc"]], ["red", "sc", "vsc"], "")
    spans: list[dict] = []
    for lap, k in zip(share.index, kind):
        if not k:
            continue
        if spans and spans[-1]["kind"] == k and spans[-1]["to"] == lap - 1:
            spans[-1]["to"] = int(lap)
        else:
            spans.append({"kind": str(k), "from": int(lap), "to": int(lap)})
    return spans
