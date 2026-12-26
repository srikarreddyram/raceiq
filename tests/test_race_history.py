"""The history engine (race_history/): places, pace, stops, stats, reports."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from models.common.db import get_connection
from race_history import stats
from race_history.load import load, load_all
from race_history.pace import race_pace
from race_history.places import CAUSES, account, timing_faults
from race_history.stops import neutralised, pit_stops, undercuts
from serving.api.routers.history import get_race_report, get_stat, list_stats


@pytest.fixture(scope="module")
def con():
    con = get_connection()
    yield con
    con.close()


@pytest.fixture(scope="module")
def races(con):
    return load_all(con)


def ask(con, key, by="driver", **filters):
    """GET /stats/{key}, with the endpoint's own defaults."""
    asked = {"first": 2018, "last": 2100, "circuit": None, "weather": "all", "limit": 60, **filters}
    return get_stat(key, by, con=con, **asked).model_dump(mode="json", by_alias=True)


def read(con, race_id):
    return get_race_report(race_id, con).model_dump(mode="json", by_alias=True)


def test_every_place_is_accounted_for_in_every_race(races):
    for race in races:
        gains, _ = account(race)
        if not race.total:
            assert gains.isna().all().all()
            continue
        net = race.results["grid_rank"] - race.results["position"]
        assert (gains[list(CAUSES)].sum(axis=1) == net).all(), race.race_id
        # One car's gain is another's loss.
        assert (gains[list(CAUSES)].sum() == 0).all(), race.race_id


def test_causes_match_races_everyone_remembers(con):
    # Abu Dhabi 2021: Verstappen passed Hamilton on the last lap.
    _, swaps = account(load(con, "2021_22"))
    last = swaps[(swaps.lap == 58) & (swaps.gained == "max_verstappen") & (swaps.lost == "hamilton")]
    assert last.cause.tolist() == ["on_track"]
    # Spa 2024: Russell won on the road and was disqualified; it cost every place in the field.
    gains, _ = account(load(con, "2024_14"))
    assert gains.loc["russell", "penalties"] == -19 and gains.loc["hamilton", "penalties"] == 1
    # Monaco barely has any passing; Las Vegas has plenty.
    assert account(load(con, "2024_8"))[0].passes.sum() < 10 < 50 < account(load(con, "2023_21"))[0].passes.sum()


def test_only_sepang_has_laps_that_contradict_the_result(races):
    assert {r.race_id: timing_faults(r) for r in races if timing_faults(r)} == {"2026_16": ["leclerc"]}


def test_race_pace_agrees_with_qualifying_better_than_raw_lap_times(con, races):
    grid_like, raw = [], []
    for race in races[-46:]:
        pace = race_pace(race)["pace"]
        if len(pace) < 10:
            continue
        assert pace.min() == 0
        laps = race.laps[race.laps.green & ~race.laps.pit]
        median = laps.groupby("driver_id").t.median().reindex(pace.index)
        order = con.execute(
            "SELECT driver_id, position FROM bronze.ergast_qualifying WHERE season || '_' || round = ?", [race.race_id]
        ).df().set_index("driver_id").position.reindex(pace.index)
        grid_like.append(pace.corr(order, method="spearman"))
        raw.append(median.corr(order, method="spearman"))
    assert sum(grid_like) / len(grid_like) > sum(raw) / len(raw)


def test_stops_leave_out_free_changes_and_drive_throughs(con):
    # São Paulo 2024: Verstappen won without a stop, changing tyres under the red flag.
    race = load(con, "2024_21")
    mine = pit_stops(race).query("driver_id == 'max_verstappen'")
    assert mine.kind.tolist() == ["red_flag"]
    assert [s["kind"] for s in neutralised(race)] == ["vsc", "sc", "red", "sc"]


def test_an_undercut_needs_the_place_to_change_hands(races):
    for race in races[-24:]:
        for f in undercuts(race, pit_stops(race)).itertuples():
            at = race.laps[race.laps.lap == f.answer_lap + 1].set_index("driver_id").pos
            assert f.worked == (at[f.chaser] < at[f.target])


def test_win_counts_match_the_results(con):
    wins = dict(con.execute("SELECT driver_id, count(*) FROM bronze.ergast_results WHERE position = 1 GROUP BY 1").fetchall())
    rows = stats.query(con, "wins", "driver")["rows"]
    assert {r["id"]: r["value"] for r in rows} == wins


def test_a_narrow_question_lowers_the_minimum_and_a_wide_one_does_not(con):
    wide = stats.query(con, "finish", "driver")
    assert wide["least"] == 10 and all(r["ranked"] == (r["n"] >= 10) for r in wide["rows"])
    # Nobody has ten starts at one circuit, so a third of its races is enough.
    narrow = stats.query(con, "finish", "driver", circuit="monaco")
    assert narrow["least"] == 3 and any(r["ranked"] for r in narrow["rows"])
    ranked = [r["ranked"] for r in narrow["rows"]]
    assert ranked == sorted(ranked, reverse=True)


def test_ranges_hold_the_value(con):
    for key, by in [("win_rate", "driver"), ("pace", "driver"), ("start", "team"), ("race_passes", "circuit")]:
        for r in stats.query(con, key, by)["rows"]:
            assert r["low"] is None or r["low"] - 1e-9 <= r["value"] <= r["high"] + 1e-9


def test_equal_values_share_a_rank(con):
    rows = [r for r in stats.query(con, "wins", "driver")["rows"]]
    for i, r in enumerate(rows):
        assert r["rank"] == 1 + sum(o["value"] > r["value"] for o in rows), (i, r["id"])
    thin = [r for r in stats.query(con, "win_rate", "driver")["rows"] if not r["ranked"]]
    assert thin and all(r["rank"] is None for r in thin)
    assert all(r["rank"] is None for r in stats.query(con, "race_passes", "season")["rows"])


def test_the_planner_and_the_stats_count_the_same_wet_races(con):
    from race_plan.wet import wet_race_facts

    assert wet_race_facts().wet_races == con.execute("SELECT count(*) FROM gold.race_summary WHERE wet").fetchone()[0]


def test_every_stat_answers_for_everything_it_can_rank(con):
    catalog = list_stats()
    assert len(catalog) == len(stats.CATALOG)
    for s in catalog:
        for by in s.by:
            rows = ask(con, s.key, by, limit=5)["rows"]
            assert rows and all(row["name"] for row in rows), (s.key, by)


def test_questions_that_make_no_sense_say_so(con):
    for status, question in [
        (422, lambda: ask(con, "teammate", "team")),
        (404, lambda: ask(con, "nonsense")),
        (404, lambda: read(con, "1999_1")),
    ]:
        with pytest.raises(HTTPException) as refused:
            question()
        assert refused.value.status_code == status
    # A question with no races behind it is an empty answer, not a crash.
    assert ask(con, "wins", circuit="sepang", last=2020)["rows"] == []


@pytest.mark.parametrize("race_id", ["2018_14", "2019_11", "2020_8", "2021_12", "2022_10", "2023_3", "2024_8", "2025_2", "2026_16", "2026_21"])
def test_reports_on_ordinary_and_odd_races(con, race_id):
    report = read(con, race_id)
    assert report["story"][0]["title"] == "The win"
    text = " ".join(line["text"] for line in report["story"])
    for ugly in ("nan", "None", "  ", "—", "_"):
        assert ugly not in text, (ugly, text)
    assert [c["position"] for c in report["cars"]] == sorted(c["position"] for c in report["cars"])
    for car in report["cars"]:
        assert len(car["places"]) == len(car["gaps"])
        assert all(a["to"] < b["from"] for a, b in zip(car["stints"], car["stints"][1:]))
    if race_id == "2018_14":  # a result and no laps
        assert not report["has_laps"] and report["cars"][0]["gains"] is None


def test_the_story_of_monza_2020(con):
    story = {s["title"]: s["text"] for s in read(con, "2020_8")["story"]}
    assert story["The win"].startswith("Gasly won from 10th on the grid, 0.4 s ahead of Sainz")
    assert story["The lead"] == "Gasly took it for good on lap 28, when Hamilton stopped."
