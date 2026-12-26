"""Sessions built from OpenF1 when FastF1's archive is closed
(ingestion/openf1/session_tables.py, ingestion/session_source.py)."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from ingestion.config import load_config
from ingestion.openf1 import session_tables as st
from ingestion.session_source import session_ingested
from pipelines.bronze.fastf1_loader import _session_files

ZERO = pd.Timestamp("2026-10-25T20:00:00Z")


def _message(minute: int, **fields) -> dict:
    return {"date": f"2026-10-25T20:{minute:02d}:00+00:00", "category": "Flag", "flag": None, "scope": None, "sector": None, "message": "", **fields}


def _codes(messages: list[dict]) -> str:
    return "".join(st.track_status(messages, ZERO)["Status"])


def test_yellow_lasts_until_every_sector_is_clear():
    assert _codes([
        _message(1, flag="YELLOW", scope="Sector", sector=4),
        _message(2, flag="DOUBLE YELLOW", scope="Sector", sector=5),
        _message(3, flag="CLEAR", scope="Sector", sector=4),
        _message(4, flag="CLEAR", scope="Sector", sector=5),
    ]) == "121"


def test_a_safety_car_holds_until_the_track_is_clear():
    messages = [
        _message(1, flag="YELLOW", scope="Sector", sector=4),
        _message(2, category="SafetyCar", message="SAFETY CAR DEPLOYED"),
        _message(3, flag="CLEAR", scope="Sector", sector=4),
        _message(4, category="SafetyCar", message="SAFETY CAR IN THIS LAP"),
        _message(5, flag="CLEAR", scope="Track", message="TRACK CLEAR"),
    ]
    assert _codes(messages) == "1241"


@pytest.mark.parametrize("wording", ["VSC", "VIRTUAL SAFETY CAR"])
def test_a_virtual_safety_car_is_not_a_safety_car(wording):
    messages = [
        _message(1, category="SafetyCar", message=f"{wording} DEPLOYED"),
        _message(2, category="SafetyCar", message=f"{wording} ENDING"),
        _message(3, flag="CLEAR", scope="Track", message="TRACK CLEAR"),
    ]
    assert _codes(messages) == "1671"


@pytest.mark.parametrize("fields", [{"flag": "RED", "scope": "Track", "message": "RED FLAG"}, {"category": "Other", "message": "RED FLAG - RACE SUSPENDED"}])
def test_a_red_flag_counts_with_or_without_the_flag_field(fields):
    messages = [
        _message(1, **fields),
        _message(2, category="Other", message="INCIDENT INVOLVING CAR 6 (HAD) NOTED - RED FLAG INFRINGEMENT"),
        _message(3, flag="GREEN", scope="Track", message="GREEN LIGHT - PIT EXIT OPEN"),
    ]
    assert _codes(messages) == "151"


def test_a_lap_carries_every_status_it_overlapped():
    status = pd.DataFrame({"Time": pd.to_timedelta([0, 100, 150], unit="s"), "Status": ["1", "4", "1"]})
    laps = st._status_per_lap(pd.Series([0.0, 90.0, 160.0]), pd.Series([90.0, 160.0, 250.0]), status)
    assert laps.tolist() == ["1", "14", "1"]


def _stint(number, first, last, compound, age=0):
    return {"stint_number": number, "driver_number": 81, "lap_start": first, "lap_end": last, "compound": compound, "tyre_age_at_start": age}


def test_pit_stops_place_the_stints_when_the_two_add_up():
    # Piastri, Canada 2026: OpenF1's own lap ranges are one lap early.
    stints = [_stint(1, 1, 0, "INTERMEDIATE"), _stint(2, 1, 11, "MEDIUM"), _stint(3, 12, 50, "MEDIUM", 4), _stint(4, 51, 66, "SOFT", 4)]
    placed = [(s["compound"], a, b) for s, a, b in st._stint_laps(stints, [1, 12, 51], 66)]
    assert placed == [("INTERMEDIATE", 1, 1), ("MEDIUM", 2, 12), ("MEDIUM", 13, 51), ("SOFT", 52, 66)]


def test_openf1s_own_stint_laps_are_used_when_they_do_not():
    stints = [_stint(1, 1, 20, "MEDIUM"), _stint(2, 21, 50, "HARD")]
    assert [(a, b) for _, a, b in st._stint_laps(stints, [], 50)] == [(1, 20), (21, 50)]


def _race(lap_offset: int = 0) -> dict:
    """Two cars, four laps, one stop each: 90 s laps, the second car 5 s back."""
    laps, pits, stints = [], [], []
    for number, gap in ((1, 0), (81, 5)):
        for lap in range(1, 5):
            start = ZERO + pd.Timedelta(seconds=gap + 90 * (lap - 1))
            laps.append({
                "driver_number": number, "lap_number": lap + lap_offset, "date_start": start.isoformat(), "lap_duration": 90.0 + lap / 1000,
                "duration_sector_1": 30.0, "duration_sector_2": 30.0, "duration_sector_3": 30.0 + lap / 1000, "is_pit_out_lap": lap == 3,
            })
        out = ZERO + pd.Timedelta(seconds=gap + 90 * 2 + 10)
        pits.append({"driver_number": number, "lap_number": 2 + lap_offset, "date": out.isoformat(), "lane_duration": 22.0, "pit_duration": 22.0})
        stints += [{**_stint(1, 1, 2, "MEDIUM"), "driver_number": number}, {**_stint(2, 3, 4, "HARD", 3), "driver_number": number}]
    drivers = [
        {"driver_number": 1, "name_acronym": "NOR", "team_name": "McLaren", "first_name": "Lando", "last_name": "Norris"},
        {"driver_number": 81, "name_acronym": "PIA", "team_name": "McLaren", "first_name": "Oscar", "last_name": "Piastri"},
    ]
    return {"laps": laps, "stints": stints, "drivers": drivers, "pit": pits, "race_control": [], "weather": []}


def test_a_race_comes_out_in_fastf1s_shape():
    raw = _race()
    zero = st.session_zero(raw)
    laps = st.build_laps(raw, st.track_status([], zero), zero, "R").set_index(["Driver", "LapNumber"])
    assert laps.loc[("NOR", 3), "Compound"] == "HARD"
    assert laps.loc[("NOR", 3), "TyreLife"] == 4  # three laps old when fitted, and this one
    assert not laps.loc[("NOR", 3), "FreshTyre"] and laps.loc[("NOR", 1), "FreshTyre"]
    assert laps["Position"].xs("NOR").eq(1).all() and laps["Position"].xs("PIA").eq(2).all()
    in_lap, out_lap = laps.loc[("PIA", 2)], laps.loc[("PIA", 3)]
    assert (out_lap["PitOutTime"] - in_lap["PitInTime"]).total_seconds() == pytest.approx(22.0)
    assert laps["IsAccurate"].xs("NOR").tolist() == [True, False, False, True]


def test_a_lap_after_the_chequered_flag_is_not_part_of_the_race():
    raw = _race()
    end = ZERO + pd.Timedelta(seconds=360)
    raw["laps"].append({**raw["laps"][3], "lap_number": 5, "date_start": end.isoformat(), "lap_duration": None})
    raw["race_control"] = [{"date": (end + pd.Timedelta(seconds=1)).isoformat(), "category": "Flag", "flag": "CHEQUERED", "scope": "Track", "message": "CHEQUERED FLAG"}]
    zero = st.session_zero(raw)
    laps = st.build_laps(raw, st.track_status(raw["race_control"], zero), zero, "R")
    assert laps.groupby("Driver")["LapNumber"].max().to_dict() == {"NOR": 4, "PIA": 4}


def _official(lap: int, time: str) -> list[dict]:
    return [{"Driver": {"code": code}, "FastestLap": {"lap": str(lap), "Time": {"time": time}}} for code in ("NOR", "PIA")]


def test_misnumbered_laps_are_caught_by_the_official_fastest_laps():
    official = _official(4, "1:30.004")
    assert st.lap_number_agreement(_race(), official) == 1.0
    assert st.lap_number_agreement(_race(lap_offset=-1), official) == 0.0
    assert st.lap_number_agreement(_race(), []) is None


def test_a_misnumbered_race_is_refused(tmp_path):
    config = replace(load_config(), raw_data_root=tmp_path)
    folder = tmp_path / "ergast" / "2026" / "18"
    folder.mkdir(parents=True)
    payload = {"MRData": {"RaceTable": {"Races": [{"Results": _official(4, "1:30.004")}]}}}
    (folder / "results.json").write_text(json.dumps({"payload": payload}))
    st.check_lap_numbers(_race(), 2026, 18, config)
    with pytest.raises(ValueError, match="lap numbers"):
        st.check_lap_numbers(_race(lap_offset=-1), 2026, 18, config)


def _write(root, source, session, tables=("laps", "results")):
    folder = root / source / "2026" / "18" / session
    folder.mkdir(parents=True)
    for table in tables:
        (folder / f"{table}.parquet").write_text("")


def test_fastf1_is_preferred_and_sources_never_mix_within_a_session(tmp_path):
    config = replace(load_config(), raw_data_root=tmp_path)
    _write(tmp_path, "fastf1", "R")
    _write(tmp_path, st.DERIVED_SOURCE, "R", ("laps", "results", "track_status"))
    _write(tmp_path, st.DERIVED_SOURCE, "Q")
    assert [(s, p.parent.name) for s, p in _session_files(tmp_path, "laps")] == [("fastf1", "R"), ("openf1", "Q")]
    # FastF1's race has no track status here; OpenF1's isn't borrowed for it.
    assert _session_files(tmp_path, "track_status") == []
    assert session_ingested(config, 2026, 18, "Q") and not session_ingested(config, 2026, 18, "FP1")
