"""POST /predict/laptime, /predict/strategy/optimal, /simulate — PRD
Section 14.

Every endpoint here takes a `(race_id, lap_number, driver_id)` pointer
into real historical data rather than a fully live race state — honestly,
because that's the only race state this project actually has: there's no
live telemetry feed integrated (PRD Section 4 scopes that out), and no
race is happening right now to source a genuinely live state from. A
future live-serving version would replace `RaceState.from_gold_row` with
a request payload built from real-time telemetry; the strategy engine
underneath (search -> simulate -> score -> recommend) doesn't change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from models.common.data import load_race_features
from strategy_engine.engine import candidate_pace_overrides, recommend_strategy
from strategy_engine.field import build_field_snapshot_from_gold, driver_recent_pace
from strategy_engine.oracles import predict_next_lap_time
from strategy_engine.scoring.score import score_strategy
from strategy_engine.search.candidates import Strategy
from strategy_engine.simulation.monte_carlo import build_shared_context, race_model, simulate_strategy
from strategy_engine.state import RaceState
from strategy_engine.tyre_pace import race_wear, tyre_adjusted_rivals
from serving.api.schemas import (
    CarNow,
    LapTimePredictionRequest,
    LapTimePredictionResponse,
    RecommendedStrategy,
    ScoredStrategy,
    SimulateRequest,
    SimulateResponse,
    StrategyRecommendation,
    StrategyRequest,
)

router = APIRouter(tags=["predictions"])


TYRES = {"HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD", "INTERMEDIATE", "WET"}


def missing_tyre_data(row: pd.Series) -> bool:
    """The timing feed never said what was on the car for about 1 lap in
    130 (most of Miami 2025's opening stint, for one). There's no call to
    make without it, and guessing a compound would be worse than saying so."""
    return bool(pd.isna(row["stint_number"]) or pd.isna(row["tyre_age"]) or row["compound"] not in TYRES)


def _load_state(race_id: str, lap_number: int, driver_id: str) -> RaceState:
    df = load_race_features()
    race_total_laps = df.loc[df.race_id == race_id, "lap_number"].max()
    if np.isnan(race_total_laps):
        raise HTTPException(status_code=404, detail=f"Unknown race_id: {race_id!r}")

    row = df[(df.race_id == race_id) & (df.lap_number == lap_number) & (df.driver_id == driver_id)]
    # On the lap a car retires the feed gives it no position: it has no race left to call.
    if row.empty or pd.isna(row.iloc[0]["current_position"]):
        raise HTTPException(
            status_code=404,
            detail=f"No data for driver_id={driver_id!r} at race_id={race_id!r} lap {lap_number}",
        )
    missing = missing_tyre_data(row.iloc[0])
    if missing:
        raise HTTPException(status_code=404, detail=f"No tyre data for driver_id={driver_id!r} at race_id={race_id!r} lap {lap_number}")
    return RaceState.from_gold_row(row.iloc[0], race_total_laps=int(race_total_laps))


def _seconds(value: float | None) -> float | None:
    """NaN isn't valid JSON, and a missing gap (nobody ahead) is a real answer."""
    return None if value is None or not np.isfinite(value) else float(value)


@router.post("/predict/laptime", response_model=LapTimePredictionResponse)
def predict_laptime(request: LapTimePredictionRequest) -> LapTimePredictionResponse:
    state = _load_state(request.race_id, request.lap_number, request.driver_id)
    predicted = predict_next_lap_time(state)
    return LapTimePredictionResponse(
        driver_id=request.driver_id,
        lap_number=request.lap_number,
        predicted_next_lap_time_seconds=predicted,
        actual_current_lap_time_seconds=state.lap_time_seconds,
    )


@router.post("/predict/strategy/optimal", response_model=StrategyRecommendation)
def predict_strategy_optimal(request: StrategyRequest) -> StrategyRecommendation:
    state = _load_state(request.race_id, request.lap_number, request.driver_id)
    rivals = build_field_snapshot_from_gold(request.race_id, request.lap_number, request.driver_id)

    try:
        recommendation, n_candidates = recommend_strategy(
            state,
            rivals,
            n_simulations=request.n_simulations,
            pace_anchor=driver_recent_pace(request.race_id, request.lap_number, request.driver_id),
            season=int(request.race_id.split("_")[0]),
            exclude_race_id=request.race_id,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return StrategyRecommendation(
        circuit_id=recommendation["circuit_id"],
        driver_id=recommendation["driver_id"],
        team_id=recommendation["team_id"],
        current_lap=recommendation["current_lap"],
        laps_remaining=recommendation["laps_remaining"],
        now=CarNow(
            position=int(state.current_position),
            compound=state.compound,
            tyre_age=int(state.tyre_age),
            gap_ahead=_seconds(state.gap_to_car_ahead),
            driver_ahead=state.rival_ahead.driver_id if state.rival_ahead is not None else None,
            gap_behind=_seconds(state.gap_to_car_behind),
        ),
        n_simulations=request.n_simulations,
        n_candidates_evaluated=n_candidates,
        win_probability_model_estimate=recommendation["model_cross_checks"]["win_probability_model_estimate"],
        expected_finish_model_estimate=recommendation["model_cross_checks"]["expected_finish_model_estimate"],
        recommended_strategy=RecommendedStrategy(**recommendation["recommended_strategy"]),
        reasoning=recommendation["reasoning"],
        alternatives=[ScoredStrategy(**alt) for alt in recommendation["alternatives"]],
    )


@router.post("/simulate", response_model=SimulateResponse)
def simulate(request: SimulateRequest) -> SimulateResponse:
    state = _load_state(request.race_id, request.lap_number, request.driver_id)
    rivals = build_field_snapshot_from_gold(request.race_id, request.lap_number, request.driver_id)

    strategy = Strategy(
        pit_plan=tuple(request.pit_plan),
        label=", ".join(f"Pit lap {lap} -> {compound}" for lap, compound in request.pit_plan) or "No further stops",
    )
    # Same pace treatment as the engine's own candidates, so a user-built
    # plan and the engine's pick are directly comparable (see
    # engine.candidate_pace_overrides and strategy_engine/tyre_pace.py).
    season = int(request.race_id.split("_")[0])
    wear = race_wear(request.race_id)
    rivals = tyre_adjusted_rivals(rivals, state, season, wear)
    rng = np.random.default_rng()
    shared = build_shared_context(state, rivals, request.n_simulations, rng, **race_model(season, wear))
    anchor = driver_recent_pace(request.race_id, request.lap_number, request.driver_id)
    (pace,) = candidate_pace_overrides(state, [strategy], anchor, season, wear)
    result = simulate_strategy(state, strategy, rivals, shared, pace_deviation_override=pace)
    scored = score_strategy(result)

    return SimulateResponse(
        action=scored.label,
        win_probability=scored.win_probability,
        podium_probability=scored.podium_probability,
        points_probability=scored.points_probability,
        expected_finish=scored.expected_finish,
        expected_points=scored.expected_points,
        risk_score=scored.risk_score,
        finish_distribution=scored.finish_distribution,
    )
