"""Human-readable reasoning and the final recommendation payload — PRD
Section 12.6/12.7.

Every bullet here is generated from a value the engine actually computed
— nothing is templated filler. A statistic that isn't available (no
circuit history yet, no rival ahead) simply produces no bullet about it,
rather than a generic placeholder sentence.
"""

from __future__ import annotations

import math
import re

from strategy_engine.oracles import (
    predict_expected_finish_now,
    predict_remaining_tyre_life,
    predict_win_probability_now,
)
from strategy_engine.scoring.score import StrategyScore
from strategy_engine.state import RaceState

# Large gaps between a classifier's static estimate and the simulation's
# own output for the recommended strategy are worth flagging rather than
# silently ignoring — see predict_win_probability_now/predict_expected_finish_now's
# docstrings. Position threshold is in finishing places, not a fraction.
_WIN_PROBABILITY_DISAGREEMENT_THRESHOLD = 0.15
_EXPECTED_FINISH_DISAGREEMENT_THRESHOLD = 3.0


def _name(driver_id: str) -> str:
    """"max_verstappen" -> "Verstappen": the engine only knows ids, people don't."""
    return driver_id.split("_")[-1].title()


def _plan_in_words(label: str) -> str:
    """The strategy label ("Pit lap 39 -> HARD") as a sentence would put it."""
    stops = re.findall(r"lap (\d+) -> (\w+)", label)
    if not stops:
        return "no further stops"
    return ", then ".join(f"lap {lap} for {compound.lower()}s" for lap, compound in stops)


def _alternative_line(top: StrategyScore, alternative: StrategyScore) -> str:
    """The runner-up against the pick. Which of the two is steadier is
    compared, not assumed: this used to call every alternative "lower risk",
    including the ones whose spread was wider."""
    spread, top_spread = math.sqrt(alternative.risk_score), math.sqrt(top.risk_score)
    if abs(spread - top_spread) < 0.05:
        steadiness = "just as steady"
    elif spread < top_spread:
        steadiness = f"steadier (finishes spread by {spread:.1f} places, not {top_spread:.1f})"
    else:
        steadiness = f"less predictable (finishes spread by {spread:.1f} places, not {top_spread:.1f})"
    points = alternative.expected_points - top.expected_points
    worth = "worth the same points" if abs(points) < 0.05 else f"worth {abs(points):.1f} {'more' if points > 0 else 'fewer'} points"
    return f"Next best is {_plan_in_words(alternative.label)}: {worth} on average, and {steadiness}."


def build_reasoning(
    state: RaceState,
    top: StrategyScore,
    alternative: StrategyScore | None,
    static_win_probability: float,
    static_expected_finish: float,
) -> list[str]:
    bullets: list[str] = []

    remaining_life = predict_remaining_tyre_life(state)
    bullets.append(
        f"The {state.compound.lower()}s are {state.tyre_age:.0f} laps old, with about {remaining_life:.0f} laps left in them."
    )

    if state.rival_ahead is not None and state.gap_to_car_ahead is not None:
        rival = state.rival_ahead
        bullets.append(
            f"{_name(rival.driver_id)} is {state.gap_to_car_ahead:.1f} s ahead on {rival.tyre_age:.0f}-lap-old {rival.compound.lower()}s."
        )

    # `is not None` isn't enough: a first-time venue (Madring 2026) carries
    # NaN here, which printed as "nan% of prior races".
    if state.historical_sc_rate is not None and math.isfinite(state.historical_sc_rate):
        bullets.append(
            f"{state.historical_sc_rate * 100:.0f}% of past races here had a safety car; "
            f"{top.safety_car_encounter_rate * 100:.0f}% of these simulations do from this lap on."
        )
    else:
        bullets.append("First race at this circuit, so there's no safety-car or track-temperature history to lean on.")

    if state.condition_delta is not None and math.isfinite(state.condition_delta) and abs(state.condition_delta) >= 1:
        direction = "warmer" if state.condition_delta > 0 else "cooler"
        bullets.append(f"The track is {abs(state.condition_delta):.0f} °C {direction} than usual here.")

    # The two classifiers are trained separately from the simulation, so a
    # large gap means one of them is wrong. It's said, not hidden.
    if abs(static_win_probability - top.win_probability) >= _WIN_PROBABILITY_DISAGREEMENT_THRESHOLD:
        bullets.append(
            f"The win-probability model disagrees: it gives {static_win_probability * 100:.0f}% from here, "
            f"against the simulation's {top.win_probability * 100:.0f}%."
        )
    if abs(static_expected_finish - top.expected_finish) >= _EXPECTED_FINISH_DISAGREEMENT_THRESHOLD:
        bullets.append(
            f"The finishing-position model disagrees: it expects P{static_expected_finish:.1f} from here, "
            f"against the simulation's P{top.expected_finish:.1f}."
        )

    if alternative is not None:
        bullets.append(_alternative_line(top, alternative))

    return bullets


def build_recommendation(
    state: RaceState, ranked: list[StrategyScore], n_simulations: int
) -> dict:
    top = ranked[0]
    alternatives = ranked[1:4]
    static_win_probability = predict_win_probability_now(state)
    static_expected_finish = predict_expected_finish_now(state)

    return {
        "circuit_id": state.circuit_id,
        "driver_id": state.driver_id,
        "team_id": state.team_id,
        "current_lap": state.current_lap,
        "laps_remaining": state.laps_remaining,
        "n_simulations": n_simulations,
        "circuit_context": {
            "historical_sc_rate": state.historical_sc_rate,
            "condition_delta": state.condition_delta,
        },
        "model_cross_checks": {
            # The Win Probability and Final Race Position classifiers' own
            # estimates for the driver's actual current state, independent
            # of the simulation below — see oracles.py's docstrings.
            "win_probability_model_estimate": static_win_probability,
            "expected_finish_model_estimate": static_expected_finish,
        },
        "recommended_strategy": {
            "action": top.label,
            "pit_plan": [list(stop) for stop in top.pit_plan],
            "win_probability": top.win_probability,
            "podium_probability": top.podium_probability,
            "points_probability": top.points_probability,
            "expected_finish": top.expected_finish,
            "expected_points": top.expected_points,
            "risk_score": top.risk_score,
            "strategy_score": top.strategy_score,
            "safety_car_encounter_rate": top.safety_car_encounter_rate,
            "finish_distribution": top.finish_distribution,
        },
        "reasoning": build_reasoning(
            state, top, alternatives[0] if alternatives else None, static_win_probability, static_expected_finish
        ),
        "alternatives": [
            {
                "action": alt.label,
                "pit_plan": [list(stop) for stop in alt.pit_plan],
                "win_probability": alt.win_probability,
                "podium_probability": alt.podium_probability,
                "expected_finish": alt.expected_finish,
                "expected_points": alt.expected_points,
                "risk_score": alt.risk_score,
                "strategy_score": alt.strategy_score,
            }
            for alt in alternatives
        ],
    }
