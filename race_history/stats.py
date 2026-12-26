"""The stats engine: one question at a time, over every race since 2018.

A question is a stat, what to rank (drivers, teams, circuits, seasons, or
single races), and filters: seasons, a circuit, wet or dry. Each stat is a
column of gold.race_results (a car in a race) or gold.race_summary (a race)
and a way of adding it up, so a new stat is one entry in CATALOG.

Averages and rates come with a 95% range, because two drivers a tenth apart
over 20 races usually can't be told apart, and with the number of races they
rest on. Anything resting on too few is returned with ranked=False and listed
after the rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import t as student

CARS, RACES = "race_results", "race_summary"
BY = ("driver", "team", "circuit", "season", "race")
ID_COLUMN = {"driver": "driver_id", "team": "team_id", "circuit": "circuit_id", "season": "season", "race": "race_id"}


@dataclass(frozen=True)
class Stat:
    key: str
    group: str
    name: str
    what: str  # one plain sentence: what's counted, and the catch if there is one
    table: str
    value: str  # SQL over the table's columns
    how: str  # total | mean | median | share: how races add up
    where: str = "TRUE"  # rows that can count at all
    unit: str = ""  # "", "%", "s", "places"
    digits: int = 1
    low_first: bool = False  # smaller is better, or simply comes first
    signed: bool = False
    weight: str | None = None  # share of these, instead of share of rows
    least: int = 10  # fewer than this and it isn't ranked; see _minimum for narrow filters
    single: bool = True  # makes sense for one race on its own


_FIN = "classified"
_LAPS = "gain_start IS NOT NULL"  # there is lap data: every race but Italy 2018
CATALOG = [
    Stat("wins", "Results", "Wins", "Grands Prix won.", CARS, "position = 1", "total", digits=0, least=1, single=False),
    Stat("podiums", "Results", "Podiums", "Finishes in the top three.", CARS, "position <= 3", "total", digits=0, least=1, single=False),
    Stat("win_rate", "Results", "Win rate", "Share of starts that ended in a win.", CARS, "position = 1", "share", "started", "%", single=False),
    Stat("podium_rate", "Results", "Podium rate", "Share of starts that ended in the top three.", CARS, "position <= 3", "share", "started", "%", single=False),
    Stat("points", "Results", "Points per race", "Grand Prix points per start. Sprint points aren't included.", CARS, "points", "mean", "started", digits=1, single=False),
    Stat("finish", "Results", "Average finish", "Average place in races the car finished.", CARS, "position", "mean", _FIN, low_first=True, single=False),
    Stat("grid", "Results", "Average grid place", "Average starting place, with a pit-lane start counted as last.", CARS, "grid_rank", "mean", "started", low_first=True, single=False),
    Stat("retirements", "Results", "Retirement rate", "Share of starts that didn't reach the flag, disqualifications included.", CARS, "NOT classified", "share", "started", "%", single=False),
    Stat("gained", "Racecraft", "Places gained in the race", "Grid place against finishing place, in races the car finished.", CARS, "grid_rank - position", "mean", _FIN, "places", 1, signed=True),
    Stat("start", "Racecraft", "Places gained on lap 1", "Grid against the end of lap 1. Starting at the front leaves nothing to gain, so front-runners score low.", CARS, "gain_start", "mean", f"started AND {_LAPS}", "places", 2, signed=True),
    Stat("on_track", "Racecraft", "Places gained on track", "Places won minus places lost by passing, away from the start and the pits.", CARS, "gain_on_track", "mean", f"{_FIN} AND {_LAPS}", "places", 2, signed=True),
    Stat("passes", "Racecraft", "Passes made", "Cars passed at racing speed under green flags, after lap 1. Counted at the line, so a place won and lost within a lap doesn't show.", CARS, "passes", "mean", f"started AND {_LAPS}", digits=1),
    Stat("led", "Racecraft", "Laps led", "Laps finished in the lead.", CARS, "laps_led", "total", _LAPS, digits=0, least=1),
    Stat("pace", "Pace", "Race pace against the quickest", "Seconds a lap behind the race's quickest car, on equal tyres at the same point of the race.", CARS, "pace", "median", "pace IS NOT NULL", "s", 2, low_first=True, single=False),
    Stat("teammate", "Pace", "Race pace against the teammate", "Seconds a lap against the other car in the team, on equal tyres. Below zero is quicker.", CARS, "pace_vs_teammate", "median", "pace_vs_teammate IS NOT NULL", "s", 2, low_first=True, signed=True, single=False),
    Stat("fastest_laps", "Pace", "Fastest laps", "Races in which the car set the quickest lap of anyone, points or not.", CARS, "fastest_lap", "total", _LAPS, digits=0, least=1, single=False),
    Stat("pit_time", "Pit stops", "Pit-lane time against the field", "Seconds in the pit lane against that race's usual stop, green flags only. Penalties served at a stop count.", CARS, "pit_vs_field", "median", "pit_vs_field IS NOT NULL", "s", 2, low_first=True, signed=True, single=False),
    Stat("tyre_care", "Pit stops", "Tyre wear against the field", "Seconds a lap lost with each lap on a set, beyond what the same tyres cost everyone else. Below zero is kinder to its tyres. Dry races only.", CARS, "tyre_care", "median", "tyre_care IS NOT NULL", "s", 3, low_first=True, signed=True, single=False),
    Stat("stops_gain", "Pit stops", "Places gained at stops", "Places won minus places lost while either car was stopping.", CARS, "gain_stops", "mean", f"{_FIN} AND {_LAPS}", "places", 2, signed=True),
    Stat("undercut", "Pit stops", "Undercuts that worked", "Stopping first from within three seconds behind, and coming out ahead once the other car had stopped too.", CARS, "undercuts_worked", "share", "undercuts > 0", "%", 0, weight="undercuts", single=False),
    Stat("race_passes", "Races", "Passes per race", "Passes at racing speed under green flags, after lap 1, by the whole field.", RACES, "passes", "mean", "passes IS NOT NULL", digits=0, least=2),
    Stat("lead_changes", "Races", "Lead changes", "Times the leader at the line changed, pit stops included.", RACES, "lead_changes", "mean", "lead_changes IS NOT NULL", digits=1, least=2),
    Stat("margin", "Races", "Winning margin", "The winner's lead at the flag. Leaves out races where a time wasn't published for second place.", RACES, "margin_s", "median", "margin_s IS NOT NULL", "s", 1, low_first=True, least=2),
    Stat("from_pole", "Races", "Won from first on the grid", "Share of races won by the car that started first.", RACES, "winner_grid = 1", "share", unit="%", digits=0, least=2, single=False),
    Stat("safety_car", "Races", "Races with a safety car", "Share of races with a full safety car. Virtual ones aren't counted.", RACES, "sc_laps > 0", "share", "sc_laps IS NOT NULL", "%", 0, least=2, single=False),
    Stat("race_retirements", "Races", "Cars that didn't finish", "Cars per race that started and weren't classified.", RACES, "not_classified", "mean", digits=1, least=2),
    Stat("race_stops", "Races", "Stops per car", "Tyre stops by cars that finished. Free changes under a red flag aren't counted.", RACES, "stops_per_car", "mean", "stops_per_car IS NOT NULL", digits=2, least=2),
    Stat("tyre_wear", "Races", "Tyre wear", "Seconds a lap lost with each lap on a set, averaged over the compounds used. Dry races only.", RACES, "tyre_wear", "mean", "tyre_wear IS NOT NULL", "s", 3, least=2),
    Stat("stop_cost", "Races", "What a pit stop costs", "Seconds lost by stopping under green flags, against staying out.", RACES, "stop_cost_s", "median", "stop_cost_s IS NOT NULL", "s", 1, low_first=True, least=2),
    Stat("pit_lane", "Races", "Time in the pit lane", "The usual stop, from pit entry to pit exit, under green flags.", RACES, "pit_lane_s", "median", "pit_lane_s IS NOT NULL", "s", 1, low_first=True, least=2),
    Stat("race_undercut", "Races", "Undercuts that worked", "Share of undercuts from within three seconds that took the place.", RACES, "undercuts_worked", "share", "undercuts > 0", "%", 0, weight="undercuts", least=5, single=False),
]
STATS = {s.key: s for s in CATALOG}


def rankable(stat: Stat) -> list[str]:
    """What a stat can rank. A race-wide one has no driver to give it to."""
    # Teammates cancel out within a team, so that one is for drivers only.
    by = ["circuit", "season"] if stat.table == RACES else ["driver"] if stat.key == "teammate" else ["driver", "team"]
    return by + (["race"] if stat.single else [])


def _minimum(stat: Stat, races: int) -> int:
    """How much a rank has to rest on. Nobody has started ten races at one
    circuit since 2018, so a narrow question asks for a third of its races."""
    return min(stat.least, max(2, ceil(races / 3))) if stat.least > 1 else 1


def _range(stat: Stat, x: np.ndarray, w: np.ndarray) -> tuple[float | None, float | None]:
    """95% range for the long-run value: Wilson for a share, Student's t for a
    mean, order statistics for a median. A total is a count, so it has none."""
    n = len(x)
    # A share rests on its tries, not its races: a circuit visited once can still have seen six undercuts.
    if stat.how == "total" or (w.sum() if stat.weight else n) < 3:
        return None, None
    if stat.how == "share":
        k, m, z = float(x.sum()), float(w.sum()), 1.96
        p, d = k / m, 1 + z * z / m
        mid, half = (p + z * z / (2 * m)) / d, z * sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
        return max(mid - half, 0.0), min(mid + half, 1.0)
    if stat.how == "median":
        s, half = np.sort(x), 0.98 * sqrt(n)
        lo, hi = int(np.floor(n / 2 - half)), int(np.ceil(n / 2 + half))
        return (float(s[lo - 1]), float(s[hi])) if lo >= 1 and hi < n else (None, None)
    half = float(student.ppf(0.975, n - 1) * np.std(x, ddof=1) / sqrt(n))
    return float(x.mean()) - half, float(x.mean()) + half


def _add_up(stat: Stat, x: np.ndarray, w: np.ndarray) -> float:
    if stat.how == "total":
        return float(x.sum())
    if stat.how == "share":
        return float(x.sum() / w.sum())
    return float(np.median(x) if stat.how == "median" else x.mean())


def _place(rows: list[dict]) -> list[dict]:
    """Numbers the ranked rows, giving equal values the same place: 1, 2, 2, 4."""
    done = 0
    for i, r in enumerate(rows):
        if r["ranked"]:
            level = done and abs(r["value"] - rows[i - 1]["value"]) < 1e-9
            r["rank"] = rows[i - 1]["rank"] if level else done + 1
            done += 1
        else:
            r["rank"] = None
    return rows


def query(
    con: duckdb.DuckDBPyConnection,
    key: str,
    by: str,
    first: int = 2018,
    last: int = 2100,
    circuit: str | None = None,
    weather: str = "all",
    limit: int = 50,
) -> dict:
    stat = STATS.get(key)
    if stat is None:
        raise LookupError(f"No stat called {key!r}")
    if by not in rankable(stat):
        raise ValueError(f"{stat.name} can't be ranked by {by}")
    if weather not in ("all", "wet", "dry"):
        raise ValueError("weather is all, wet or dry")
    where, params = [f"({stat.where})", "season BETWEEN ? AND ?"], [first, last]
    if circuit:
        where.append("circuit_id = ?")
        params.append(circuit)
    if weather != "all":
        where.append("wet" if weather == "wet" else "NOT wet")
    # Races, in either table, are named by race; a car's row also needs its driver.
    who = ", driver_id, team_id" if stat.table == CARS else ", winner_id AS driver_id, winner_team_id AS team_id"
    rows = con.execute(
        f"SELECT race_id, season, circuit_id{who}, CAST({stat.value} AS DOUBLE) AS x, CAST({stat.weight or 1} AS DOUBLE) AS w "
        f"FROM gold.{stat.table} WHERE {' AND '.join(where)} ORDER BY season, round",
        params,
    ).df()
    rows = rows[rows["x"].notna()]
    races = int(rows["race_id"].nunique())
    least = _minimum(stat, races)
    out: list[dict] = []
    if by == "race":
        rows = rows.sort_values("x", ascending=stat.low_first, kind="stable").head(limit)
        for r in rows.itertuples():
            out.append({"id": r.race_id, "race_id": r.race_id, "driver_id": r.driver_id if stat.table == CARS else None, "team_id": r.team_id if stat.table == CARS else None,
                        "value": float(r.x), "low": None, "high": None, "n": 1, "ranked": True, "seasons": []})
        return {"stat": stat, "by": by, "races": races, "least": 1, "rows": _place(out)}
    for ident, g in rows.groupby(ID_COLUMN[by]):
        x, w = g["x"].to_numpy(), g["w"].to_numpy()
        n = int(w.sum()) if stat.weight else len(g)
        low, high = _range(stat, x, w)
        seasons = [{"season": int(s), "value": _add_up(stat, h["x"].to_numpy(), h["w"].to_numpy()), "n": len(h)} for s, h in g.groupby("season")] if by != "season" else []
        out.append({"id": str(ident), "race_id": None, "driver_id": str(ident) if by == "driver" else None,
                    "team_id": str(ident) if by == "team" else (g["team_id"].iloc[-1] if by == "driver" else None),
                    "value": _add_up(stat, x, w), "low": low, "high": high, "n": n, "ranked": by == "season" or n >= least, "seasons": seasons})
    if by == "season":
        out.sort(key=lambda r: int(r["id"]))
        for r in out:
            r["rank"] = None  # listed in order of year, not of value
    else:
        if stat.how == "total":
            out = [r for r in out if r["value"] > 0]
        out.sort(key=lambda r: (not r["ranked"], r["value"] if stat.low_first else -r["value"], -r["n"]))
        out = _place(out)
    return {"stat": stat, "by": by, "races": races, "least": least, "rows": out[:limit]}


def names(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, str]]:
    """Names for every id that can come back, over all seasons."""
    drivers = con.execute("SELECT driver_id, arg_max(given_name || ' ' || family_name, season) FROM silver.drivers GROUP BY 1").fetchall()
    circuits = con.execute("SELECT circuit_id, name FROM silver.circuits").fetchall()
    races = con.execute("SELECT race_id, season || ' ' || name FROM gold.race_summary").fetchall()
    return {"driver": dict(drivers), "circuit": dict(circuits), "race": dict(races)}
