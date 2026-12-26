"""A whole session from OpenF1, in the shape FastF1 delivers it.

Since mid-October 2026 Formula 1's timing archive — where FastF1 gets
everything — answers 401 to anyone without an F1TV login, and FastF1's
public mirror doesn't have 2025 or 2026. OpenF1 publishes the same timing
feed, free and without a login, for sessions from 2023 on. This turns its
records into the five tables ingestion/fastf1/ingest.py writes (laps,
weather, track_status, results, race_meta), so everything from bronze up
reads them without knowing the difference.

They are written under data/raw/fastf1_from_openf1/, not data/raw/fastf1/:
these are derived, not what a source returned, and where a session exists
in both, bronze uses FastF1's (pipelines/bronze/fastf1_loader.py).

What maps directly: lap and sector times, weather. What has
to be worked out, and how:

  track status   OpenF1 has no such table. It's rebuilt from the race
                 director's messages (track_status), then stamped on each
                 lap by FastF1's own rule: every status the lap overlapped.
  pit in / out   a pit record is timed at the pit EXIT, so the entry is
                 that minus the time spent in the lane.
  tyre stints    the right tyres in the right order, but often on the
                 wrong laps; the pit stops place them (_stint_laps).
  position       order across the line at the end of each lap, which is
                 how FastF1 computes it too.
  is_accurate    FastF1's checks, less the one that needs its internal
                 millisecond clock.

What it can't give: a car that retires INTO the pits has no exit, so its
last lap isn't marked as a pit lap; and whether a set was new, beyond its
age being zero.

One race in seventeen (Australia 2026) has every OpenF1 lap numbered one
too low, which nothing in OpenF1 itself reveals. The official result
does: it names each driver's fastest lap by number and time. A race that
fails that check is refused (check_lap_numbers), not written.

Measured on the 16 other races of 2026 held from both, lap for lap:
lap times 98% identical (the rest are lap 1, which FastF1 takes from the
official timing), compound and tyre age 99%, pit laps 99.8%, position
97%, safety car, VSC and red flag laps 99.5% or better. Where position
differs most, at Sepang, the official result agrees with OpenF1.

`compare` scores all of it against sessions held from both sources; run
it before trusting a new season's feed:

    uv run python -m ingestion.openf1.session_tables compare 2026

`rebuild` makes a season's tables again from the raw files on disk, for
when the conversion itself has changed.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ingestion.config import IngestionConfig, load_config
from ingestion.http import get_json
from ingestion.raw_writer import write_json, write_table

logger = logging.getLogger(__name__)

DERIVED_SOURCE = "fastf1_from_openf1"
FIRST_SEASON = 2023  # OpenF1's history starts here

# Race sessions keep their place in openf1/ (bronze.openf1_* is races only,
# and car_profiles/speed_profile.py matches those to races by date — a
# Saturday session in there would be read as Sunday's race). Everything
# else goes beside it.
RACE_RAW_SOURCE = "openf1"
OTHER_RAW_SOURCE = "openf1_sessions"

SESSION_NAMES = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SQ",  # 2023's name for it
    "Sprint": "S",
    "Qualifying": "Q",
    "Race": "R",
}
RACE_LIKE = ("R", "S")
# `pit` is legitimately empty for a session nobody stopped in.
ENDPOINTS = ("laps", "stints", "drivers", "weather", "race_control", "pit")
REQUIRED = ("laps", "stints", "drivers")
REQUEST_SPACING_SECONDS = 1.0

CLEAR, YELLOW, SAFETY_CAR, RED, VSC, VSC_ENDING = "1", "2", "4", "5", "6", "7"
STATUS_MESSAGES = {
    CLEAR: "AllClear", YELLOW: "Yellow", SAFETY_CAR: "SCDeployed", RED: "Red", VSC: "VSCDeployed", VSC_ENDING: "VSCEnding",
}
SECTOR_SUM_TOLERANCE_SECONDS = 0.003
FLAG_TIME_SLACK_SECONDS = 5.0
MIN_LAP_NUMBER_AGREEMENT = 0.8  # 2026's races are all at 100%, or at 0%
LONGEST_TIMED_LAP_SECONDS = 150.0  # FastF1 3.8 gives anything slower no lap time, so never calls it accurate


# --------------------------------------------------------------------------
# Fetching

def weekend_session_keys(season: int, race_date: str, config: IngestionConfig) -> dict[str, int]:
    """{our session code: OpenF1 session_key} for the weekend whose race is
    on `race_date`. Empty if OpenF1 doesn't have it."""
    sessions = get_json(f"{config.openf1_base_url}/sessions", config, params={"year": season})
    race = next((s for s in sessions if s["session_name"] == "Race" and s["date_start"].startswith(race_date)), None)
    if race is None:
        return {}
    return {
        SESSION_NAMES[s["session_name"]]: int(s["session_key"])
        for s in sessions
        if s["meeting_key"] == race["meeting_key"] and s["session_name"] in SESSION_NAMES
    }


def fetch_raw(session_key: int, session_type: str, config: IngestionConfig) -> dict[str, list[dict[str, Any]]]:
    """Every endpoint the tables need, from disk where already fetched."""
    source = RACE_RAW_SOURCE if session_type == "R" else OTHER_RAW_SOURCE
    raw: dict[str, list[dict[str, Any]]] = {}
    for name in ENDPOINTS:
        path = config.raw_data_root / source / str(session_key) / f"{name}.json"
        if path.exists():
            raw[name] = json.loads(path.read_text())["payload"]
            continue
        try:
            payload = get_json(f"{config.openf1_base_url}/{name}", config, params={"session_key": session_key})
        except requests.HTTPError as error:
            # OpenF1 answers 404 for "no records", which is an answer.
            if error.response is None or error.response.status_code != 404:
                raise
            payload = []
        raw[name] = payload
        if payload:
            write_json(config.raw_data_root, source, f"{session_key}/{name}", payload)
        time.sleep(REQUEST_SPACING_SECONDS)
    return raw


# --------------------------------------------------------------------------
# Building the tables

def _dates(records: list[dict], key: str) -> pd.Series:
    return pd.to_datetime(pd.Series([r.get(key) for r in records], dtype=object), format="ISO8601", utc=True)


def session_zero(raw: dict[str, list[dict]]) -> pd.Timestamp:
    """The earliest moment anything was recorded. FastF1 counts from its
    own start of the stream; nothing downstream uses more than times
    relative to each other within a session, so any common zero will do."""
    firsts = [
        _dates(raw.get(name) or [], key).min()
        for name, key in (("weather", "date"), ("race_control", "date"), ("laps", "date_start"))
    ]
    return min(t for t in firsts if pd.notna(t))


def track_status(race_control: list[dict], zero: pd.Timestamp) -> pd.DataFrame:
    """The race director's messages as a sequence of track states.

    A safety car, VSC or red flag holds until the track is declared clear
    (or green); inside one, sector yellows change nothing. Otherwise the
    track is yellow while any sector is.
    """
    records = sorted(race_control, key=lambda r: r["date"])
    seconds = (_dates(records, "date") - zero).dt.total_seconds() if records else []
    states: list[tuple[float, str]] = [(0.0, CLEAR)]
    neutralised: str | None = None
    yellow_sectors: set = set()

    for at, r in zip(seconds, records):
        flag, scope, message = r.get("flag"), r.get("scope"), (r.get("message") or "").upper()
        if r.get("category") == "SafetyCar":
            if "ENDING" in message:
                neutralised = VSC_ENDING if neutralised == VSC else neutralised
            elif "DEPLOYED" in message:
                neutralised = VSC if ("VIRTUAL" in message or "VSC" in message) else SAFETY_CAR
        elif flag == "RED" or message.startswith("RED FLAG"):
            # Some races carry it only as a message ("RED FLAG - RACE
            # SUSPENDED"), with no flag set: three of 2026's.
            neutralised = RED
        elif scope == "Track" and flag in ("CLEAR", "GREEN"):
            neutralised = None
            yellow_sectors.clear()
        elif scope == "Sector" and flag in ("YELLOW", "DOUBLE YELLOW"):
            yellow_sectors.add(r.get("sector"))
        elif scope == "Sector" and flag == "CLEAR":
            yellow_sectors.discard(r.get("sector"))
        state = neutralised or (YELLOW if yellow_sectors else CLEAR)
        if state != states[-1][1]:
            states.append((float(at), state))

    return pd.DataFrame(
        {
            "Time": pd.to_timedelta([s[0] for s in states], unit="s"),
            "Status": [s[1] for s in states],
            "Message": [STATUS_MESSAGES[s[1]] for s in states],
        }
    )


def _status_per_lap(start: pd.Series, end: pd.Series, status: pd.DataFrame) -> pd.Series:
    """Every status each lap overlapped, in order — FastF1's
    Laps._add_track_status_to_laps, whose three cases come to "the two
    intervals touch"."""
    at = status["Time"].dt.total_seconds().to_numpy()
    until = np.append(at[1:], np.inf)
    codes = status["Status"].to_numpy()
    out = []
    for s, e in zip(start.to_numpy(float), end.to_numpy(float)):
        s, e = (e if np.isnan(s) else s), (s if np.isnan(e) else e)
        overlapped = codes[(at <= e) & (until >= s)] if not np.isnan(s) else []
        out.append("".join(dict.fromkeys(overlapped)))
    return pd.Series(out, index=start.index, dtype=object)


def _stint_laps(stints: list[dict], stop_laps: list[int], last_lap: int) -> list[tuple[dict, int, int]]:
    """Each of one car's stints with the laps it covers.

    OpenF1 lists the right tyres in the right order but often on the wrong
    laps — off by one through three 2026 races, and at Sepang, wet and
    neutralised, not close (Verstappen's third stint "3 to 9" was 34 to
    43). Its pit stops are on the right laps. So when there is one more
    stint than stops, the stops say where stints begin and end; only when
    the two don't add up is OpenF1's own lap range used.
    """
    stints = sorted(stints, key=lambda s: s["stint_number"])
    if stop_laps and len(stints) == len(stop_laps) + 1:
        edges = [0, *stop_laps, max(last_lap, stop_laps[-1])]
        return [(s, edges[i] + 1, edges[i + 1]) for i, s in enumerate(stints)]
    return [(s, s["lap_start"], s["lap_end"]) for s in stints if s.get("lap_start") is not None and s.get("lap_end") is not None]


def _tyres(laps: pd.DataFrame, stints: list[dict], pit_in: pd.Series) -> pd.DataFrame:
    """Compound, age, stint and freshness for each lap, from the stint that
    covers it. OpenF1's `tyre_age_at_start` is laps already on the set;
    FastF1 counts the current lap too."""
    n = len(laps)
    stint_no, age, fresh = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    compound = np.full(n, None, dtype=object)
    lap_no = laps["lap_number"].to_numpy()
    for driver, rows in laps.groupby("driver_number").indices.items():
        stops = sorted(int(x) for x in lap_no[rows][pit_in.to_numpy()[rows] == pit_in.to_numpy()[rows]])
        own = [s for s in stints if s["driver_number"] == driver]
        for s, first, last in _stint_laps(own, stops, int(lap_no[rows].max())):
            on = rows[(lap_no[rows] >= first) & (lap_no[rows] <= last)]
            stint_no[on], compound[on] = s["stint_number"], s.get("compound")
            used = s.get("tyre_age_at_start")
            if used is not None:
                age[on], fresh[on] = used + lap_no[on] - first + 1, used == 0
    return pd.DataFrame({"Stint": stint_no, "Compound": compound, "TyreLife": age, "FreshTyre": fresh}, index=laps.index)


def _after_the_flag(raw: dict[str, list[dict]], laps: pd.DataFrame, start: pd.Series, zero: pd.Timestamp) -> pd.Series:
    """Laps begun once the race was over. OpenF1 sometimes opens one for
    the winner's cool-down lap, and the longest lap count in a race is read
    as its distance. The flag's own time is only good to a second or two,
    so just before it a lap also has to be untimed to be dropped."""
    flags = [r for r in raw["race_control"] if r.get("flag") == "CHEQUERED"]
    if not flags:
        return pd.Series(False, index=laps.index)
    flag = (_dates(flags, "date").max() - zero).total_seconds()
    return (start >= flag) | ((start >= flag - FLAG_TIME_SLACK_SECONDS) & laps["lap_duration"].isna())


def _timedelta(seconds: pd.Series) -> pd.Series:
    return pd.to_timedelta(seconds.astype(float), unit="s")


def build_laps(raw: dict[str, list[dict]], status: pd.DataFrame, zero: pd.Timestamp, session_type: str) -> pd.DataFrame:
    laps = pd.DataFrame(raw["laps"]).sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    drivers = {d["driver_number"]: d for d in raw["drivers"]}
    car = laps["driver_number"]

    start = (pd.to_datetime(laps["date_start"], format="ISO8601", utc=True) - zero).dt.total_seconds()
    if session_type in RACE_LIKE:
        over = _after_the_flag(raw, laps, start, zero)
        laps, start, car = laps[~over].reset_index(drop=True), start[~over].reset_index(drop=True), car[~over].reset_index(drop=True)
    duration = laps["lap_duration"].astype(float)
    # A lap with no time of its own still ends where the next one starts.
    end = (start + duration).fillna(start.groupby(car).shift(-1))

    pit = pd.DataFrame(raw["pit"] or [], columns=["driver_number", "lap_number", "date", "lane_duration", "pit_duration"])
    pit["out"] = (pd.to_datetime(pit["date"], format="ISO8601", utc=True) - zero).dt.total_seconds()
    # `pit_duration` is the same figure's older name; early seasons have only that.
    pit["in"] = pit["out"] - pit["lane_duration"].astype(float).fillna(pit["pit_duration"].astype(float))
    pit = pit.drop_duplicates(["driver_number", "lap_number"], keep="last").set_index(["driver_number", "lap_number"])
    pit_in = pd.Series(pd.MultiIndex.from_arrays([car, laps["lap_number"]]).map(pit["in"].to_dict()), index=laps.index, dtype=float)
    pit_out = pd.Series(pd.MultiIndex.from_arrays([car, laps["lap_number"] - 1]).map(pit["out"].to_dict()), index=laps.index, dtype=float)
    # Leaving the garage for the first time has no pit record, only the
    # out-lap flag; the lap starts as the car leaves.
    out_lap = laps["is_pit_out_lap"].fillna(False).astype(bool)
    pit_out = pit_out.fillna(start.where(out_lap))
    if session_type not in RACE_LIKE:
        # Practice and qualifying have no pit records at all: a lap before
        # an out-lap ended in the garage.
        pit_in = pit_in.fillna(end.where(out_lap.groupby(car).shift(-1, fill_value=False)))

    out = pd.DataFrame(
        {
            "Time": _timedelta(end),
            "Driver": car.map(lambda n: drivers.get(n, {}).get("name_acronym")),
            "DriverNumber": car.astype(str),
            "LapTime": _timedelta(duration),
            "LapNumber": laps["lap_number"].astype(float),
            "PitOutTime": _timedelta(pit_out),
            "PitInTime": _timedelta(pit_in),
            "Sector1Time": _timedelta(laps["duration_sector_1"]),
            "Sector2Time": _timedelta(laps["duration_sector_2"]),
            "Sector3Time": _timedelta(laps["duration_sector_3"]),
            "Team": car.map(lambda n: drivers.get(n, {}).get("team_name")),
            "LapStartTime": _timedelta(start),
        }
    )
    out = out.join(_tyres(laps, raw["stints"], pit_in if session_type in RACE_LIKE else pit_in * np.nan))
    out["TrackStatus"] = _status_per_lap(start, end, status)
    out["Position"] = end.groupby(laps["lap_number"]).rank(method="first") if session_type in RACE_LIKE else np.nan

    sectors = laps[["duration_sector_1", "duration_sector_2", "duration_sector_3"]].astype(float)
    previous_status = out["TrackStatus"].groupby(car).shift(1)
    out["IsAccurate"] = (
        pit_in.isna() & pit_out.isna()
        & out["TrackStatus"].isin([CLEAR, YELLOW, CLEAR + YELLOW, YELLOW + CLEAR])
        & (duration <= LONGEST_TIMED_LAP_SECONDS) & sectors.notna().all(axis=1)
        & ((sectors.sum(axis=1) - duration).abs() <= SECTOR_SUM_TOLERANCE_SECONDS + 1e-9)
        & (previous_status != SAFETY_CAR)
    )
    return out.dropna(subset=["Driver"]).reset_index(drop=True)


def build_weather(raw: dict[str, list[dict]], zero: pd.Timestamp) -> pd.DataFrame:
    w = pd.DataFrame(raw["weather"])
    if w.empty:
        return w
    return pd.DataFrame(
        {
            "Time": _timedelta((pd.to_datetime(w["date"], format="ISO8601", utc=True) - zero).dt.total_seconds()),
            "AirTemp": w["air_temperature"].astype(float),
            "Humidity": w["humidity"].astype(float),
            "Pressure": w["pressure"].astype(float),
            "Rainfall": w["rainfall"].fillna(0).astype(float) > 0,
            "TrackTemp": w["track_temperature"].astype(float),
            "WindDirection": w["wind_direction"],
            "WindSpeed": w["wind_speed"].astype(float),
        }
    ).sort_values("Time").reset_index(drop=True)


def build_results(raw: dict[str, list[dict]]) -> pd.DataFrame:
    """Who took part. Finishing positions, grid, status and points come
    from Ergast everywhere downstream, as they did when FastF1 supplied
    this table, so they are left empty rather than half-filled."""
    d = pd.DataFrame(raw["drivers"])
    return pd.DataFrame(
        {
            "DriverNumber": d["driver_number"].astype(str),
            "Abbreviation": d["name_acronym"],
            "FullName": d["first_name"].str.cat(d["last_name"], sep=" "),
            "TeamName": d["team_name"],
            "GridPosition": np.nan,
            "ClassifiedPosition": "",
            "Status": "",
            "Points": np.nan,
            "Laps": np.nan,
        }
    )


def build_tables(raw: dict[str, list[dict]], season: int, round_number: int, race: dict, session_type: str) -> dict[str, pd.DataFrame]:
    zero = session_zero(raw)
    status = track_status(raw["race_control"], zero)
    names = {code: name for name, code in reversed(SESSION_NAMES.items())}
    tables = {
        "race_meta": pd.DataFrame(
            [
                {
                    # The locality, which is how silver finds the circuit.
                    "circuit_id": race["Circuit"]["Location"]["locality"],
                    "name": race["raceName"],
                    "date": pd.Timestamp(race["date"]),
                    "session_type": names[session_type],
                }
            ]
        ),
        "laps": build_laps(raw, status, zero, session_type),
        "weather": build_weather(raw, zero),
        "track_status": status,
        "results": build_results(raw),
    }
    for frame in tables.values():
        frame["season"], frame["round"] = season, round_number
    return tables


def ingest_session(season: int, round_number: int, race: dict, session_type: str, session_key: int, config: IngestionConfig) -> bool:
    """Fetch one session and write its tables. False if OpenF1 doesn't have
    enough of it yet; results.parquet is written last, since its presence
    is what marks a session as ingested."""
    raw = fetch_raw(session_key, session_type, config)
    missing = [name for name in REQUIRED if not raw[name]]
    if missing:
        logger.info("OpenF1 has no %s yet for %s round %s %s", ", ".join(missing), season, round_number, session_type)
        return False
    if session_type == "R":
        check_lap_numbers(raw, season, round_number, config)
    tables = build_tables(raw, season, round_number, race, session_type)
    for name in ("race_meta", "laps", "weather", "track_status", "results"):
        if tables[name].empty:
            logger.warning("No %s for %s round %s %s", name, season, round_number, session_type)
            continue
        write_table(config.raw_data_root, DERIVED_SOURCE, f"{season}/{round_number}/{session_type}/{name}", tables[name])
    logger.info("%s round %s %s: %s laps from OpenF1", season, round_number, session_type, len(tables["laps"]))
    return True


def _lap_seconds(text: str) -> float:
    minutes, _, seconds = text.rpartition(":")
    return (int(minutes) * 60 if minutes else 0) + float(seconds)


def lap_number_agreement(raw: dict[str, list[dict]], official: list[dict]) -> float | None:
    """Share of drivers whose officially fastest lap has, in OpenF1, the
    same number and the same time. None if there's nothing to compare."""
    number = {d["name_acronym"]: d["driver_number"] for d in raw["drivers"]}
    times = {(lap["driver_number"], lap["lap_number"]): lap["lap_duration"] for lap in raw["laps"]}
    hits = []
    for entry in official:
        fastest, driver = entry.get("FastestLap"), number.get(entry["Driver"].get("code"))
        if not fastest or "Time" not in fastest or driver is None:
            continue
        ours = times.get((driver, int(fastest["lap"])))
        hits.append(ours is not None and abs(ours - _lap_seconds(fastest["Time"]["time"])) < 0.0015)
    return float(np.mean(hits)) if hits else None


def check_lap_numbers(raw: dict[str, list[dict]], season: int, round_number: int, config: IngestionConfig) -> None:
    """Refuse a race whose laps are misnumbered. Before the official result
    is out there's nothing to check against, and that is only logged."""
    path = config.raw_data_root / "ergast" / str(season) / str(round_number) / "results.json"
    races = json.loads(path.read_text())["payload"]["MRData"]["RaceTable"]["Races"] if path.exists() else []
    agreement = lap_number_agreement(raw, races[0].get("Results", [])) if races else None
    if agreement is None:
        logger.warning("%s round %s: no official fastest laps yet, so OpenF1's lap numbers are unchecked", season, round_number)
    elif agreement < MIN_LAP_NUMBER_AGREEMENT:
        raise ValueError(
            f"OpenF1's lap numbers for {season} round {round_number} don't match the official result "
            f"({agreement:.0%} of fastest laps agree), so the race wasn't written"
        )


# --------------------------------------------------------------------------
# Checking it against FastF1

def _seconds(col: pd.Series) -> pd.Series:
    return col.dt.total_seconds()


def compare_laps(ours: pd.DataFrame, theirs: pd.DataFrame) -> dict[str, float]:
    """How well one session's laps agree with FastF1's, lap for lap."""
    key = ["DriverNumber", "LapNumber"]
    m = theirs.merge(ours, on=key, how="outer", suffixes=("_f", "_o"), indicator=True)
    both = m[m["_merge"] == "both"]

    def pit(side: str) -> pd.Series:
        return both[f"PitInTime_{side}"].notna() | both[f"PitOutTime_{side}"].notna()

    def has(side: str, code: str) -> pd.Series:
        return both[f"TrackStatus_{side}"].fillna("").str.contains(code)

    dt = (_seconds(both["LapTime_o"]) - _seconds(both["LapTime_f"])).abs().dropna()
    tyres = both.dropna(subset=["Compound_f"])
    aged = both.dropna(subset=["TyreLife_f", "TyreLife_o"])
    placed = both.dropna(subset=["Position_f", "Position_o"])
    out = {
        "laps": len(theirs),
        "missing": int((m["_merge"] == "left_only").sum()),
        "extra": int((m["_merge"] == "right_only").sum()),
        "lap_time": float((dt <= 0.001).mean()) if len(dt) else np.nan,
        "compound": float((tyres["Compound_f"] == tyres["Compound_o"]).mean()),
        "tyre_age": float((aged["TyreLife_f"] == aged["TyreLife_o"]).mean()),
        "stint": float((both["Stint_f"] == both["Stint_o"]).mean()),
        "fresh": float((both["FreshTyre_f"].astype(bool) == both["FreshTyre_o"].astype(bool)).mean()),
        "pit": float((pit("f") == pit("o")).mean()),
        "position": float((placed["Position_f"] == placed["Position_o"]).mean()) if len(placed) else np.nan,
        "accurate": float((both["IsAccurate_f"].astype(bool) == both["IsAccurate_o"].astype(bool)).mean()),
    }
    for name, codes in (("yellow", "2"), ("sc", "4"), ("vsc", "[67]"), ("red", "5")):
        out[name] = float((has("f", codes) == has("o", codes)).mean())
    return out


def _calendar(season: int, config: IngestionConfig) -> list[dict]:
    schedule = json.loads((config.raw_data_root / "ergast" / str(season) / "schedule.json").read_text())
    return schedule["payload"]["MRData"]["RaceTable"]["Races"]


def rebuild(season: int, config: IngestionConfig) -> int:
    """Re-derive every session already built from OpenF1."""
    done = 0
    for race in _calendar(season, config):
        folder = config.raw_data_root / DERIVED_SOURCE / str(season) / str(int(race["round"]))
        built = sorted(p.parent.name for p in folder.glob("*/results.parquet"))
        if not built:
            continue
        keys = weekend_session_keys(season, race["date"], config)
        time.sleep(REQUEST_SPACING_SECONDS)
        done += sum(ingest_session(season, int(race["round"]), race, session, keys[session], config) for session in built if session in keys)
    return done


def compare(season: int, config: IngestionConfig) -> pd.DataFrame:
    """Every race of a season held from both sources."""
    rows = []
    for race in _calendar(season, config):
        rnd = int(race["round"])
        theirs = config.raw_data_root / "fastf1" / str(season) / str(rnd) / "R" / "laps.parquet"
        if not theirs.exists():
            continue
        keys = weekend_session_keys(season, race["date"], config)
        time.sleep(REQUEST_SPACING_SECONDS)
        if "R" not in keys:
            continue
        raw = fetch_raw(keys["R"], "R", config)
        if any(not raw[name] for name in REQUIRED):
            continue
        ours = build_tables(raw, season, rnd, race, "R")["laps"]
        rows.append({"round": rnd, **compare_laps(ours, pd.read_parquet(theirs))})
    return pd.DataFrame(rows)


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("compare", "rebuild"):
        print(__doc__)
        return
    if sys.argv[1] == "rebuild":
        print(f"rebuilt {rebuild(int(sys.argv[2]), load_config())} sessions; now run: uv run python -m ingestion.refresh_weekend --rebuild-only")
        return
    df = compare(int(sys.argv[2]), load_config())
    if df.empty:
        print("No race is held from both sources.")
        return
    print(df.round(3).to_string(index=False))
    shares = df.drop(columns=["round", "laps", "missing", "extra"])
    print("\nmean agreement, weighted by laps:")
    print((shares.mul(df["laps"], axis=0).sum() / df["laps"].sum()).round(4).to_string())


if __name__ == "__main__":
    main()
