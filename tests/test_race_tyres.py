"""How the tyres worked in each race (race_history/tyres.py, shape.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.common.db import get_connection
from race_history.load import Race, load, load_all
from race_history.pace import fit_pace, race_pace
from race_history.places import account
from race_history.shape import crossover, phases, stints, strategies
from race_history.stops import neutralised, pit_stops
from race_history.summary import dry_tyres, was_wet
from race_history.tyres import fit_tyres, race_wear, stop_cost, stops_by_wear, usage


@pytest.fixture(scope="module")
def con():
    con = get_connection()
    yield con
    con.close()


@pytest.fixture(scope="module")
def races(con):
    return [r for r in load_all(con) if r.total]


def runs_of(race: Race) -> dict[str, list[dict]]:
    stops = pit_stops(race)
    free = stops[stops["kind"] == "red_flag"]
    return {d: stints(g, set(free.loc[free["driver_id"] == d, "lap"] + 1)) for d, g in race.laps.groupby("driver_id")}


def test_two_halves_of_a_field_agree_on_wear_within_their_ranges(races):
    """The ranges are only worth printing if they're honest. Each half of the
    field is measured without seeing the other."""
    rows = []
    for race in [r for r in races if not was_wet(r)][::3]:
        cars = sorted(race.laps["driver_id"].unique())
        a, b = (fit_tyres(Race(race.race_id, race.laps[race.laps["driver_id"].isin(half)], race.results), curve=False) for half in (cars[::2], cars[1::2]))
        if a and b:
            both = a.table.join(b.table, lsuffix="_a", rsuffix="_b", how="inner")
            rows.append(both[["wear_a", "wear_se_a", "wear_b", "wear_se_b"]])
    d = pd.concat(rows).dropna()
    apart = (d["wear_a"] - d["wear_b"]).abs() / np.hypot(d["wear_se_a"], d["wear_se_b"])
    assert len(d) > 80
    assert (apart < 1.96).mean() > 0.87  # 95% if perfect
    assert d["wear_a"].corr(d["wear_b"], method="spearman") > 0.45


def test_worn_tyres_are_slower_in_nearly_every_dry_race(con):
    wear = con.execute("SELECT tyre_wear FROM gold.race_summary WHERE tyre_wear IS NOT NULL").df()["tyre_wear"]
    assert len(wear) > 150
    assert (wear > 0).mean() > 0.95
    assert con.execute("SELECT count(*) FROM gold.race_summary WHERE wet AND tyre_wear IS NOT NULL").fetchone()[0] == 0


def test_tyre_care_carries_over_from_odd_rounds_to_even_ones(con):
    d = con.execute("SELECT season, driver_id, round % 2 AS half, avg(tyre_care) AS care, count(tyre_care) AS n FROM gold.race_results GROUP BY 1, 2, 3").df()
    w = d[d["n"] >= 5].pivot_table(index=["season", "driver_id"], columns="half", values="care").dropna()
    assert len(w) > 100
    assert w[0].corr(w[1]) > 0.3


def test_stops_by_wear_beats_always_saying_one(con):
    usual = con.execute(
        "SELECT race_id, mode(stops) AS usual FROM gold.race_results WHERE classified GROUP BY 1"
    ).df().set_index("race_id")["usual"]
    r = con.execute("SELECT race_id, tyre_wear, stop_cost_s, laps FROM gold.race_summary WHERE NOT wet AND red_flags = 0 AND tyre_wear > 0 AND stop_cost_s IS NOT NULL").df()
    best = [int(np.argmin(stops_by_wear(x.tyre_wear, x.stop_cost_s, x.laps))) + 1 for x in r.itertuples()]
    real = r["race_id"].map(usual)
    right, always_one = (pd.Series(best) == real).mean(), (real == 1).mean()
    assert right > 0.65 and right > always_one + 0.1


def test_wet_races_get_no_wear_figure(con):
    race = load(con, "2023_13")  # Zandvoort: rain on lap 1 and again near the end
    assert was_wet(race) and dry_tyres(race) is None
    first, second = crossover(race, race_pace(race)["pace"])[:2]
    assert (first["from"], first["to"], first["quicker"]) == (3, 7, "wet-weather tyres")
    assert first["by"] > 15
    assert second["from"] == 8 and second["quicker"] == "slicks"


def test_a_race_everyone_remembers_for_its_tyres(con):
    fit = dry_tyres(load(con, "2023_1"))  # Bahrain, abrasive
    assert race_wear(fit)[0] > 0.08
    soft = fit.table.loc["SOFT"]
    assert fit.reference == "HARD" and soft["level"] + 1.96 * soft["level_se"] < 0
    assert 18 < stop_cost(load(con, "2023_1")) < 30


def test_a_red_flag_change_is_not_a_typical_stint(con):
    race = load(con, "2024_8")  # Monaco: red flag on lap 1, then nearly nobody stopped
    used = usage(race, runs_of(race)).set_index("compound")
    assert pd.isna(used.at["HARD", "typical"]) or used.at["HARD", "typical"] > 10
    assert used.at["HARD", "longest"] == 77


def test_phases_and_plans_leave_nothing_out(races):
    for race in races:
        stops, (_, swaps), (_, paced) = pit_stops(race), account(race), fit_pace(race)
        parts = phases(race, neutralised(race), stops, swaps, paced)
        assert [p["from"] for p in parts] == [1, *(p["to"] + 1 for p in parts[:-1])] and parts[-1]["to"] == race.total, race.race_id
        assert sum(p["stops"] for p in parts) == (stops["kind"] == "tyres").sum()
        assert sum(p["passes"] for p in parts) == swaps["pass"].sum()
        runs = runs_of(race)
        plans = strategies(race.results, runs)
        told = [d for p in plans for d in p["drivers"]]
        known = [d for d in race.results.index[race.results["classified"]] if runs.get(d) and all(s["compound"] for s in runs[d])]
        assert sorted(told) == sorted(known), race.race_id
