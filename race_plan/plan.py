"""A pre-race weekend plan, rather than a mid-race pit call.

strategy_engine/ answers "it's lap 20, what now?". This answers the
question a strategist actually has on Saturday night: which compounds do
we start on and run, roughly when do we stop, and how long do we hold out
for a safety car before giving up and pitting anyway.

Three things that differ from the in-race engine:

1. **The starting compound is a decision, not a given.** The in-race
   engine takes the tyre you're already on as fixed. Here every legal
   starting compound is planned out separately and the plans are compared
   against each other, which is what makes this a compound
   *recommendation* rather than a pit-timing one.

2. **Grid position is the starting track position.** Taken from Ergast's
   `grid` rather than lap 1's classified position, because a plan made
   before the race can't know what happened at turn 1 — and because
   strategy from P10 genuinely differs from strategy from P1, which is
   the point of feeding it in.

3. **Stops are windows, not laps.** A single "pit on lap 27" is false
   precision: the simulation usually can't separate lap 26 from lap 28 in
   any meaningful way. The window here is the span of pit laps across
   every candidate whose score lands within a tolerance of the best one —
   so its width is an honest read of how sharp the call actually is. A
   one-lap window means the timing really matters; an eight-lap window
   means it doesn't, and the strategist should spend their attention
   elsewhere.

Tyre-set allocation across the weekend lives in
race_plan/tyre_allocation.py and is printed alongside this plan: what the
race needs is reserved first, then qualifying, and the remainder is the
practice budget.

Usage:
    uv run python -m race_plan.plan --race-id 2026_7 --driver leclerc
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from models.common.data import load_race_features
from models.common.db import get_connection
from race_plan.field import starting_gap_for_position
from race_plan.vsc_threshold import WaitWindow, compute_wait_window
from race_plan.wet import WetPlan, build_wet_plan
from strategy_engine.scoring.score import StrategyScore, score_strategy
from strategy_engine.search.candidates import generate_candidates
from strategy_engine.tyre_pace import field_plan_cost, plan_cost, race_wear
from strategy_engine.simulation.monte_carlo import (
    _deterministic_tyre_plan,
    build_shared_context,
    race_model,
    simulate_strategies,
    simulate_typical_strategy,
)
from strategy_engine.state import DRY_COMPOUNDS, RaceState
from strategy_engine.tyre_baselines import StopPatterns, typical_max_stint_length

# How far below the best strategy's score a candidate can land and still
# count as "the same call". Sets the width of every reported pit window,
# so it's the one number that decides whether this tool sounds more
# certain than it is.
WINDOW_SCORE_TOLERANCE = 0.05

# Wet compounds are a response to conditions on the day, not something a
# dry-weather plan should pre-commit to.
PLANNABLE_STARTING_COMPOUNDS = DRY_COMPOUNDS

SCREEN_SIMULATIONS = 150
PLAN_FINALISTS = 24

# What the plan's strategy is really worth, measured. The simulation
# credits the recommended plan with more than real races bear out. From
# race_plan/grid_sensitivity.py --strategy-edge, the 374 classified starts
# in 2025's 21 races without rain or a red flag: the typical-strategy
# expected finish is off by 2.33 places on average (0.33 optimistic); the
# recommended plan's own number by 2.87 (1.96 optimistic). The simulation
# credits the plan with 1.63 places over a typical strategy; drivers who
# really ran its stop count beat those who didn't by 0.03 +/- 0.33.
#
# Where the credit comes from: almost all of it is the plan's stop laps
# against a field drawing real stop patterns at random — the best of ~250
# candidates against the average of what teams have done, poor strategies
# included. It is NOT rivals failing to respond: letting them cover nearby
# stops at the measured rate left the credit where it was
# (monte_carlo.COVERS). And the plan's pit laps are about as close to the
# laps real cars stop on as the field's own habit is (grid_sensitivity
# --pit-windows), so "optimised" stop laps are not worth places in real
# races. Printed with every plan, and shown on the Race Weekend page.
STRATEGY_EDGE_EVIDENCE = (
    "The simulation rates this plan better than a typical strategy here, but real races don't bear the difference out: "
    "across 2025, drivers who ran the recommended number of stops finished no better than those who didn't "
    "(0.03 ± 0.33 places), against 1.6 places credited. Run the plan; expect the finish above."
)


@dataclass
class PlannedStop:
    stop_number: int
    compound: str
    window_open: int
    window_close: int
    nominal_lap: int
    wait: WaitWindow | None = None

    @property
    def window_width(self) -> int:
        return self.window_close - self.window_open


@dataclass
class RacePlan:
    race_id: str
    driver_id: str
    team_id: str
    circuit_id: str
    grid_position: int
    total_laps: int
    track_temp: float
    air_temp: float
    rain_expected: bool
    historical_sc_rate: float | None
    starting_compound: str
    stops: list[PlannedStop]
    expected_finish: float
    win_probability: float
    points_probability: float
    expected_points: float
    considered: list[dict] = field(default_factory=list)
    cold_start_circuit: bool = False
    # Planning an unrun race (race_plan/future.py): where the conditions
    # came from, and whether the grid slot was chosen or expected.
    is_future: bool = False
    conditions_source: str = "measured"
    conditions_note: str = "Measured during the race."
    rain_probability: float | None = None
    grid_is_expected: bool = False
    laps_known: bool = True
    prior_races_at_circuit: int | None = None
    historical_overtaking_rate: float | None = None
    circuit_baseline_track_temp: float | None = None
    # The same car on a typical strategy for this circuit — the validated
    # number (race_plan/grid_sensitivity.py). expected_finish above is the
    # recommended plan's, which carries the simulation's strategy credit.
    # What to do if the track is wet (race_plan/wet.py). None when rain is
    # unlikely enough that the dry plan above is the plan.
    wet: "WetPlan | None" = None
    typical_expected_finish: float | None = None
    typical_win_probability: float | None = None
    typical_points_probability: float | None = None
    typical_expected_points: float | None = None
    rival_stops_source: str = "rule"
    # How the start tyre was picked (choose_start_tyre): "simulation", or
    # "most common start here" when the simulation couldn't separate the
    # options — with the share of cars at this circuit that started on it.
    start_tyre_basis: str = "simulation"
    start_tyre_share: float | None = None
    # What cars have actually started on here most often, whatever the plan
    # picked. The simulation can't price an undercut, so where it does have a
    # preference it leans to a late stop on hards that teams rarely make
    # (choose_start_tyre) — the page shows the two side by side.
    usual_start_compound: str | None = None
    usual_start_share: float | None = None

    @property
    def compound_choice_is_decisive(self) -> bool:
        """True only if the best starting compound actually beats the next
        one by more than simulation noise. Three compounds separated by
        0.002 of score is a tie, and printing the top one as a
        recommendation would be inventing a decision the model didn't make.
        """
        if len(self.considered) < 2:
            return True
        best, second = self.considered[0]["strategy_score"], self.considered[1]["strategy_score"]
        return (best - second) > 0.02 * max(best, 1e-9)

    @property
    def compound_sequence(self) -> list[str]:
        return [self.starting_compound] + [stop.compound for stop in self.stops]


def _grid_position(race_id: str, driver_id: str) -> int | None:
    season, rnd = race_id.split("_")
    con = get_connection()
    try:
        row = con.execute(
            "SELECT grid FROM bronze.ergast_results WHERE season = ? AND round = ? AND driver_id = ?",
            [int(season), int(rnd), driver_id],
        ).fetchone()
    finally:
        con.close()
    if row is None or row[0] is None:
        return None
    grid = int(row[0])
    # Ergast records a pit-lane start as grid 0. That's a real starting
    # position, just not one that sorts with the others — treated as last.
    return grid if grid > 0 else 20


@lru_cache(maxsize=1)
def _cached_race_features() -> pd.DataFrame:
    """One Gold load per process.

    `load_race_features()` pulls ~205k rows, and anything that builds many
    plans in a loop — the overtaking calibration sweep, a batch of drivers —
    was paying that cost per call. Cached here rather than inside
    models/common/data.py, which other callers expect to return fresh data.
    """
    return load_race_features()


def _starting_state(race_id: str, driver_id: str, grid_override: int | None = None) -> tuple[RaceState, pd.DataFrame]:
    df = _cached_race_features()
    race_rows = df[df.race_id == race_id]
    if race_rows.empty:
        raise ValueError(f"No Gold rows for race_id={race_id!r}")

    driver_rows = race_rows[race_rows.driver_id == driver_id]
    if driver_rows.empty:
        raise ValueError(f"{driver_id!r} has no laps in {race_id!r}")

    total_laps = int(race_rows.lap_number.max())
    first_lap = driver_rows.sort_values("lap_number").iloc[0].copy()
    # Before lap 1 every car is on its first stint, whatever the timing
    # data recorded — and sometimes it recorded nothing: FastF1 has no
    # stint or tyre age for 15 of 20 cars at Miami 2025, which used to drop
    # the whole race from every pre-race plan and check.
    if pd.isna(first_lap["stint_number"]):
        first_lap["stint_number"] = 1
    if pd.isna(first_lap["tyre_age"]):
        first_lap["tyre_age"] = 1.0
    state = RaceState.from_gold_row(first_lap, race_total_laps=total_laps)

    # Lap 1 has no field average: FastF1 records no lap time for the
    # standing-start lap, so AVG() over that lap is undefined. Left as NaN
    # it poisons the pace calculation, and a NaN gap silently scores this
    # driver P1 in every simulation (see monte_carlo's guard). The race's
    # own median green-flag field average is the pace *scale* of this
    # circuit — how long a lap takes here — which a plan needs and which
    # no amount of pre-race care can invent for a first-time venue.
    if state.field_avg_lap_time_seconds is None or pd.isna(state.field_avg_lap_time_seconds):
        fallback = race_rows.loc[~race_rows.is_pit_lap, "field_avg_lap_time_seconds"].median()
        state = replace(state, field_avg_lap_time_seconds=float(fallback))

    # `grid_override` is the "what if we start P8?" question a strategist asks
    # before qualifying is known.
    grid = grid_override if grid_override is not None else _grid_position(race_id, driver_id)
    if grid is not None:
        # The plan is made before the start, so track position is the grid
        # slot — a pre-race plan that inherited lap 1's measured gaps would
        # be quietly using the result of a start it's supposed to be
        # planning for.
        #
        # The gap comes from the same grid-slot table the rivals' does
        # (race_plan/field.py). It used to be 0.0 for our driver at every
        # grid slot while rivals got their slot's measured gap — so a P16
        # starter was placed level with the leader, the sticky-track-position
        # rule counted no rival as having started ahead, and the grid was
        # worth almost nothing in every plan.
        state = replace(
            state,
            current_position=float(grid),
            gap_to_leader=starting_gap_for_position(grid),
            tyre_age=0.0,
            stint_number=1,
        )
    return state, race_rows


def _plan_for_starting_compound(
    state: RaceState,
    compound: str,
    rivals: list,
    n_simulations: int,
    seed: int,
    race_id: str,
    pace_anchor: float,
    stop_patterns: StopPatterns | None = None,
) -> tuple[StrategyScore, list[StrategyScore]] | None:
    """Score every candidate strategy that starts on `compound`.

    `pace_anchor` is this driver's season-to-date pace delta — the same
    quantity the rivals are projected from. Measured tyre wear decides how
    the candidates differ from each other (strategy_engine/tyre_pace.py),
    and the anchor sets the level, so our driver and the field are
    measured with one estimator rather than two.

    Two-stage, like the in-race engine: every candidate is screened at
    SCREEN_SIMULATIONS, and the best PLAN_FINALISTS are re-scored at the
    full count. The pit windows are read off those finalists, which is
    where every near-optimal candidate lives. One plan took 22 s before.
    """
    start_state = replace(
        state,
        compound=compound,
        compounds_used_this_race={compound},
        # A plan is made from before lap 1, so the whole race is ahead.
        current_lap=0,
    )
    # Empirical feasibility, not the Tyre Degradation model's — planning a
    # whole race from the grid needs stint lengths teams actually run, and
    # the model's are ~40% short (see _stint_feasible_empirical).
    candidates = generate_candidates(start_state, feasibility="empirical", exclude_race_id=race_id)
    if not candidates:
        return None

    rng = np.random.default_rng(seed)

    # The spread between candidates comes from measured tyre wear (see
    # strategy_engine/tyre_pace.py for why not the LSTM); the level comes
    # from the anchor, the same season form every rival is projected from.
    #
    # The anchor is what this car does on the plans the field really runs
    # here, so a candidate is charged what its tyres cost over and above
    # THOSE (tyre_pace.field_plan_cost) — not over the average of whatever
    # candidates happen to be generated, which moved our car's level with
    # the candidate list. No patterns (a new venue): the candidate average.
    wear = race_wear(race_id)
    costs = np.array([plan_cost(_deterministic_tyre_plan(start_state, c), wear) for c in candidates])
    reference = (
        field_plan_cost(stop_patterns, start_state.race_total_laps, wear) if stop_patterns is not None else costs.mean()
    )
    pace = dict(zip(candidates, pace_anchor + (costs - reference)))

    def score_all(strategies: list, n: int) -> list[StrategyScore]:
        # Pre-race uncertainty, not the in-race figure: nothing about any
        # car's pace today has been observed yet.
        shared = build_shared_context(
            start_state, rivals, n, rng, pre_race=True, stop_patterns=stop_patterns, **race_model(None, race_wear(race_id))
        )
        results = simulate_strategies(start_state, strategies, rivals, shared, [pace[c] for c in strategies])
        return [score_strategy(r) for r in results]

    finalists = candidates
    if len(candidates) > PLAN_FINALISTS and n_simulations > SCREEN_SIMULATIONS:
        screened = sorted(zip(score_all(candidates, SCREEN_SIMULATIONS), candidates), key=lambda x: -x[0].strategy_score)
        finalists = [c for _, c in screened[:PLAN_FINALISTS]]
    scored = score_all(finalists, n_simulations)
    scored.sort(key=lambda s: s.strategy_score, reverse=True)
    return scored[0], scored


# The planner makes fewer stops than teams (about 1.2 a car against 1.6),
# and that is a disagreement, not a bug to tune away. Where it prefers a
# one-stop it does so clearly — Austria 2025: best one-stop P3.81, best
# two-stop P4.27; Hungary 2025: P4.84 against P6.04 — and real results
# side with it: in the 59 races of 2022-26 with both one- and two-
# stoppers, one-stoppers finished 2.0 +/- 0.2 places better than expected
# relative to two-stoppers, and 1.0 +/- 0.4 better even in the 18 races
# most of the field two-stopped. Some two-stops are forced by damage or a
# puncture, so that overstates the gap; nothing in it says the extra stop
# pays. Tried and not the cause: stronger tyre wear (up to 2x), the
# compounds' fresh-tyre pace, and the real cost of a stop (the old figure
# overcharged by 2 s on average). The one known blind spot: a tyre-life
# limit set for a race (Qatar 2025's 25 laps) isn't in the data, so the
# planner can plan a one-stop the rules didn't allow.
#
# Starting tyres whose best plans score within this fraction of the top
# one are a tie — the same tolerance compound_choice_is_decisive uses.
START_TIE_TOLERANCE = 0.02


def choose_start_tyre(results: dict, stop_patterns: StopPatterns | None) -> tuple[str, str, float | None]:
    """The tyre to start on: the simulation's best, unless it can't tell
    the options apart — then the one most cars have started on at this
    circuit (stop_patterns: real cars, this regulation era where there's
    enough of it).

    Why a tie-break and not the simulation's top score: in its cost model
    the ORDER of stints costs nothing (hard-then-medium and
    medium-then-hard, same lengths, price the same), so the start tyre
    falls out of when it likes to stop. With one constant pace per car
    there's no undercut, and a car that stops early rejoins behind cars it
    can't pass — so it likes late stops, and only a hard lasts that long.
    It told 43 of 60 sampled 2025 cars to start on hards, where 4 did; its
    choice matched the car's real start 18% of the time. Real results don't
    say the hard start is wrong (hard starters finished 0.5 +/- 0.3 places
    better than medium starters against expectation, 59 races of 2022-26),
    but nor do they say it's right — and inside the simulation's noise
    it isn't a decision, so the planner doesn't pretend it is.

    Measured on the same sampled cars (three per clean race, 2025 and
    2026): the starting tyres tied for 37% of 2025 cars and 43% of 2026's,
    and the plan's start tyre matched the car's real one 20% -> 30% of the
    time on 2025 and 14% -> 38% on 2026. Stop counts don't change, and
    finishing accuracy can't — only tied options are swapped. Where the
    simulation's preference clears the noise, it still prefers late stops
    on hards and matches the real start 18-19% of the time: that part is
    the missing undercut, not something a tie-break can fix.
    """
    ranked = sorted(results.items(), key=lambda kv: -kv[1][0].strategy_score)
    top_compound, (top, _) = ranked[0]
    tied = [c for c, (b, _) in ranked if top.strategy_score - b.strategy_score <= START_TIE_TOLERANCE * max(top.strategy_score, 1e-9)]
    if len(tied) < 2 or stop_patterns is None:
        return top_compound, "simulation", None
    starts = Counter(stints[0] for stints in stop_patterns.compounds if stints)
    total = sum(starts.values())
    if not total:
        return top_compound, "simulation", None
    # Among the tied tyres, the one most cars started on here; the
    # simulation's score only breaks a tie in that count.
    pick = max(tied, key=lambda c: (starts.get(c, 0), results[c][0].strategy_score))
    return pick, "most common start here", starts.get(pick, 0) / total


def usual_start(stop_patterns: StopPatterns | None) -> tuple[str | None, float | None]:
    """The tyre most cars have started on at this circuit, and their share."""
    starts = Counter(stints[0] for stints in stop_patterns.compounds if stints) if stop_patterns is not None else Counter()
    if not starts:
        return None, None
    compound, n = starts.most_common(1)[0]
    return compound, n / sum(starts.values())


def _windows_from_candidates(best: StrategyScore, scored: list[StrategyScore]) -> list[PlannedStop]:
    """Turn the near-optimal candidates into one window per stop.

    Only candidates with the same compound sequence as the best plan count
    — a two-stop on hards and a two-stop on softs are different calls, and
    merging their pit laps into one span would describe a plan nobody
    would actually run.
    """
    best_compounds = [compound for _, compound in best.pit_plan]
    cutoff = best.strategy_score * (1 - WINDOW_SCORE_TOLERANCE)

    comparable = [
        s
        for s in scored
        if s.strategy_score >= cutoff and [c for _, c in s.pit_plan] == best_compounds
    ]

    stops = []
    for index, (nominal_lap, compound) in enumerate(best.pit_plan):
        laps_at_this_stop = [s.pit_plan[index][0] for s in comparable if len(s.pit_plan) > index]
        stops.append(
            PlannedStop(
                stop_number=index + 1,
                compound=compound,
                window_open=min(laps_at_this_stop) if laps_at_this_stop else nominal_lap,
                window_close=max(laps_at_this_stop) if laps_at_this_stop else nominal_lap,
                nominal_lap=nominal_lap,
            )
        )
    return stops


def build_race_plan(
    race_id: str,
    driver_id: str,
    n_simulations: int = 2000,
    seed: int = 42,
    grid_override: int | None = None,
    track_temp: float | None = None,
    rain: bool | None = None,
) -> RacePlan:
    """Plan one driver's race — run or unrun.

    A completed race starts from its own first lap and measured weather
    (with optional what-if overrides). An upcoming one starts from the
    circuit's history, a forecast or typical conditions, the expected grid
    and the current entry list (race_plan/future.py).
    """
    from race_plan.field import build_pre_race_field, driver_race_pace, stop_patterns_for_race
    from race_plan.future import future_setup, has_race_data, race_hourly_forecast

    con = get_connection()
    try:
        run = has_race_data(con, race_id)
    finally:
        con.close()

    future_meta: dict = {}
    wet_plan = None
    if run:
        state, race_rows = _starting_state(race_id, driver_id, grid_override)
        # Pre-race field, not the in-race snapshot: see race_plan/field.py for
        # what reusing the lap-1 snapshot does to this plan.
        rivals = build_pre_race_field(race_id, exclude_driver_id=driver_id)
        # Our own expected pace, from the identical source the rivals use.
        pace_anchor = driver_race_pace(race_id, driver_id)
        measured_track = float(race_rows.track_temp.mean())
        conditions = {
            "track_temp": track_temp if track_temp is not None else measured_track,
            "air_temp": float(race_rows.air_temp.mean()),
            "rain_expected": rain if rain is not None else bool(race_rows.rainfall_flag.max()),
            "source": "override" if (track_temp is not None or rain is not None) else "measured",
            "note": "Set by hand, over the conditions measured on the day."
            if (track_temp is not None or rain is not None)
            else "Measured during the race.",
            "rain_probability": None,
        }
        if rain is not None:
            wet_plan = build_wet_plan(1.0, None, "override", 1.0) if rain else None
        else:
            # A race already run: it was wet or it wasn't — rain on the
            # track's sensor, or the field on wet-weather tyres (a track can
            # be soaked with the sensor reading dry: Turkey 2020 and 2021).
            raining = race_rows.groupby("lap_number")["rainfall_flag"].max().fillna(False).astype(bool)
            wet_tyres = race_rows.assign(w=race_rows["compound"].isin(["INTERMEDIATE", "WET"])).groupby("lap_number")["w"].mean()
            wet_at_start = bool(raining[raining.index <= 3].any() or wet_tyres.get(1, 0.0) >= 0.5)
            if raining.any() or (wet_tyres >= 0.5).any():
                wet_plan = build_wet_plan(1.0 if wet_at_start else 0.0, None, "measured", 1.0)
        if conditions["source"] == "override":
            baseline = state.circuit_baseline_track_temp
            state = replace(
                state,
                track_temp=conditions["track_temp"],
                rainfall_flag=conditions["rain_expected"],
                condition_delta=(conditions["track_temp"] - baseline) if baseline is not None else state.condition_delta,
            )
    else:
        state, rivals, cond, priors, pace_anchor, entry = future_setup(race_id, driver_id, grid_override, track_temp, rain)
        conditions = {
            "track_temp": cond.track_temp,
            "air_temp": cond.air_temp,
            "rain_expected": cond.rain_expected,
            "source": cond.source,
            "note": cond.note,
            "rain_probability": cond.rain_probability,
        }
        if rain is not None:
            wet_plan = build_wet_plan(1.0, None, "override", 1.0) if rain else None
        else:
            hourly = race_hourly_forecast(entry)
            wet_plan = build_wet_plan(cond.rain_probability, hourly, "forecast" if cond.source == "forecast" else "typical")
        future_meta = {
            "is_future": True,
            "grid_is_expected": grid_override is None and not entry["qualifying_run"],
            "laps_known": priors["laps_known"],
            "prior_races_at_circuit": priors["prior_races"],
        }

    # The field's stops: real patterns from this circuit (see
    # tyre_baselines.historical_stop_patterns), the rule only at a venue
    # without enough history.
    stop_patterns = stop_patterns_for_race(race_id)

    results = {}
    for compound in PLANNABLE_STARTING_COMPOUNDS:
        outcome = _plan_for_starting_compound(
            state, compound, rivals, n_simulations, seed, race_id, pace_anchor, stop_patterns
        )
        if outcome is not None:
            results[compound] = outcome

    if not results:
        raise RuntimeError(f"No feasible race plan found for {driver_id} at {race_id}")

    starting_compound, start_basis, start_share = choose_start_tyre(results, stop_patterns)
    best, scored = results[starting_compound]
    stops = _windows_from_candidates(best, scored)

    # Our car as one of the field, on a real car's stops here — see
    # STRATEGY_EDGE_EVIDENCE for why this, not the plan's own number, is
    # the one to lean on.
    typical_state = replace(state, compound=starting_compound, current_lap=0)
    typical_rng = np.random.default_rng(seed)
    typical_shared = build_shared_context(
        typical_state, rivals, n_simulations, typical_rng, pre_race=True, stop_patterns=stop_patterns,
        **race_model(None, race_wear(race_id)),
    )
    typical = score_strategy(
        simulate_typical_strategy(typical_state, rivals, typical_shared, pace_anchor, stop_patterns, typical_rng)
    )

    # Attach the "how long do we hold out for a caution" call to each stop.
    # The hard bound is tyre life: a caution being worth waiting for never
    # justifies running a stint past what the compound can actually do here.
    stint_start = 0
    stint_compound = starting_compound
    for stop in stops:
        latest_safe = int(
            min(
                state.race_total_laps,
                stint_start + typical_max_stint_length(state.circuit_id, stint_compound, race_id),
            )
        )
        # Bounded by the pit window as well as by tyre life: the gamble on
        # offer is "pit at the window's open, or hold to its close hoping
        # for a caution". Telling a strategist to hold past the window this
        # same plan just recommended would be incoherent.
        stop.wait = compute_wait_window(
            state,
            compound=stint_compound,
            stint_start_lap=stint_start,
            earliest_lap=max(stop.window_open, stint_start + 1),
            latest_safe_lap=max(min(latest_safe, stop.window_close), stop.window_open),
            exclude_race_id=race_id,
        )
        stint_start = stop.nominal_lap
        stint_compound = stop.compound

    considered = [
        {
            "starting_compound": compound,
            "plan": outcome[0].label,
            "strategy_score": outcome[0].strategy_score,
            "expected_finish": outcome[0].expected_finish,
            "expected_points": outcome[0].expected_points,
        }
        for compound, outcome in sorted(results.items(), key=lambda kv: -kv[1][0].strategy_score)
    ]

    habit, habit_share = usual_start(stop_patterns)
    return RacePlan(
        cold_start_circuit=bool(
            state.historical_sc_rate is None or pd.isna(state.historical_sc_rate)
        ),
        race_id=race_id,
        driver_id=driver_id,
        team_id=state.team_id,
        circuit_id=state.circuit_id,
        grid_position=int(state.current_position),
        total_laps=state.race_total_laps,
        track_temp=float(conditions["track_temp"]),
        air_temp=float(conditions["air_temp"]),
        rain_expected=bool(conditions["rain_expected"]),
        historical_overtaking_rate=state.historical_overtaking_rate,
        circuit_baseline_track_temp=state.circuit_baseline_track_temp,
        conditions_source=conditions["source"],
        conditions_note=conditions["note"],
        rain_probability=conditions["rain_probability"],
        **future_meta,
        historical_sc_rate=state.historical_sc_rate,
        starting_compound=starting_compound,
        stops=stops,
        expected_finish=best.expected_finish,
        win_probability=best.win_probability,
        points_probability=best.points_probability,
        expected_points=best.expected_points,
        considered=considered,
        typical_expected_finish=typical.expected_finish,
        typical_win_probability=typical.win_probability,
        typical_points_probability=typical.points_probability,
        typical_expected_points=typical.expected_points,
        rival_stops_source=stop_patterns.source if stop_patterns is not None else "rule",
        start_tyre_basis=start_basis,
        start_tyre_share=start_share,
        usual_start_compound=habit,
        usual_start_share=habit_share,
        wet=wet_plan,
    )


def format_plan(plan: RacePlan) -> str:
    lines = []
    lines.append(f"RACE PLAN — {plan.driver_id.upper()} ({plan.team_id}) — {plan.race_id} @ {plan.circuit_id}")
    lines.append("=" * 78)
    rain = "rain expected" if plan.rain_expected else "dry"
    sc = (
        "no prior races here"
        if plan.historical_sc_rate is None or pd.isna(plan.historical_sc_rate)
        else f"{plan.historical_sc_rate * 100:.0f}% historically"
    )
    lines.append(
        f"Grid P{plan.grid_position} · {plan.total_laps} laps · track {plan.track_temp:.0f}C / "
        f"air {plan.air_temp:.0f}C · {rain} · safety car {sc}"
    )
    if plan.cold_start_circuit:
        lines.append(
            "COLD START  first race at this circuit — no safety-car rate, pit loss or stint history. "
            "Circuit inputs fall back to cross-circuit averages."
        )
    lines.append("")
    if plan.compound_choice_is_decisive:
        lines.append(f"START ON   {plan.starting_compound}")
    elif plan.start_tyre_basis != "simulation":
        share = f", {plan.start_tyre_share * 100:.0f}% of starts here" if plan.start_tyre_share is not None else ""
        lines.append(f"START ON   {plan.starting_compound}  (a tie in the simulation — the most common start here{share})")
    else:
        lines.append(
            f"START ON   {plan.starting_compound}  (NOT DECISIVE — all compounds within noise, see below)"
        )
    lines.append(f"SEQUENCE   {' -> '.join(plan.compound_sequence)}")
    lines.append("")

    for stop in plan.stops:
        lines.append(f"STOP {stop.stop_number} — fit {stop.compound}")
        width = "single lap" if stop.window_width == 0 else f"{stop.window_width + 1} laps wide"
        lines.append(f"  pit window      laps {stop.window_open}-{stop.window_close}  (target {stop.nominal_lap}, {width})")
        if stop.wait is not None:
            w = stop.wait
            if w.has_window:
                lines.append(
                    f"  caution gamble  hold to lap {w.pull_the_plug_lap}, then pit regardless "
                    f"(caution saves {w.caution_saving_seconds:.0f}s, {w.per_lap_caution_probability * 100:.1f}%/lap)"
                )
            else:
                lines.append(f"  caution gamble  none — pit on window, don't wait")
            lines.append(f"                  {w.reason}")
        lines.append("")

    if plan.typical_expected_finish is not None:
        lines.append(
            f"EXPECTED   P{plan.typical_expected_finish:.1f} · {plan.typical_win_probability * 100:.1f}% win · "
            f"{plan.typical_points_probability * 100:.0f}% points · {plan.typical_expected_points:.1f} pts  "
            f"(on a typical strategy here — the validated number)"
        )
    lines.append(
        f"THIS PLAN  P{plan.expected_finish:.1f} in the simulation · {plan.win_probability * 100:.1f}% win · "
        f"{plan.points_probability * 100:.0f}% points · {plan.expected_points:.1f} pts"
    )
    lines.append(f"           {STRATEGY_EDGE_EVIDENCE}")
    lines.append("")
    lines.append("STARTING COMPOUNDS CONSIDERED")
    for row in plan.considered:
        marker = ">" if row["starting_compound"] == plan.starting_compound else " "
        lines.append(
            f" {marker} {row['starting_compound']:<7} score {row['strategy_score']:.3f} · "
            f"P{row['expected_finish']:.1f} · {row['expected_points']:.1f} pts · {row['plan']}"
        )
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build a pre-race weekend plan")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--n-simulations", type=int, default=2000)
    args = parser.parse_args()

    plan = build_race_plan(args.race_id, args.driver, n_simulations=args.n_simulations)
    print(format_plan(plan))

    # The allocation follows the race plan rather than being decided
    # separately: what the race needs is what gets reserved first.
    from race_plan.tyre_allocation import format_allocation, recommend_tyre_allocation

    print()
    print(
        format_allocation(
            recommend_tyre_allocation(args.race_id, args.driver, plan.compound_sequence)
        )
    )


if __name__ == "__main__":
    main()
