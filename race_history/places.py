"""Where each car won and lost its places.

Between the grid and the result every change of order is a pair of cars
swapping, and each swap has one cause. Taking the pairs one lap at a time and
naming the cause of each gives an account that has to balance: a car's causes
add up to its grid place minus its finishing place, exactly, in every race.

The causes, first match wins:

  retired    one of the two dropped out, on this lap or just before it. That
             includes the lap a car limps round on before parking.
  start      the grid against the end of lap 1.
  red_flag   the lap was stopped. Tyres are free and the order is reset.
  stops      one of the two was on its way into or out of the pits.
  on_track   none of the above: one car passed the other.
  penalties  the official result against the order at the flag. Time
             penalties and disqualifications, nearly always.

A pass counts towards `passes` only if both cars were lapping at racing
speed under green flags; places picked up from a spin or a puncture are in
`on_track` but aren't overtakes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from race_history.load import Race, grid_of, median_racing_lap

CAUSES = ("start", "on_track", "stops", "red_flag", "retired", "penalties")
RACING_SPEED = 1.07  # of the car's own median green lap
# A penalty can't make a finisher quicker. If the official time beats the lap data by more than this, the laps are wrong.
TIMING_FAULT_S = 5.0


def _ahead_of(order: np.ndarray) -> np.ndarray:
    return order[:, None] < order[None, :]


def account(race: Race) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per car: places gained by each cause, passes made and suffered. Per
    swap: the lap, the car that gained, the car that lost, and the cause.
    Without laps there is nothing to account with, so the figures are missing."""
    r = race.results
    if not race.total:
        blank = pd.DataFrame(np.nan, index=r.index, columns=[*CAUSES, "passes", "passed"])
        return blank, pd.DataFrame(columns=["lap", "gained", "lost", "cause", "pass"])
    cars = r.index.to_numpy()
    n, total = len(cars), race.total
    gained = {c: np.zeros(n, int) for c in CAUSES}
    made, suffered = np.zeros(n, int), np.zeros(n, int)
    swaps: list[tuple[int, str, str, str, bool]] = []

    pos = grid_of(race, "pos").to_numpy(float)
    pit = grid_of(race, "pit").eq(True).to_numpy()
    red = grid_of(race, "red").eq(True).to_numpy()
    green = grid_of(race, "green").eq(True).to_numpy()
    quick = grid_of(race, "t").to_numpy(float) <= RACING_SPEED * median_racing_lap(race).to_numpy()
    last = np.array([np.flatnonzero(~np.isnan(pos[:, i])).max() + 1 if (~np.isnan(pos[:, i])).any() else 0 for i in range(n)])
    finished = r["classified"].to_numpy()

    ahead = _ahead_of(r["grid_rank"].to_numpy())

    def move(new: np.ndarray, cause_of, lap: int) -> None:
        nonlocal ahead
        for i, j in zip(*np.nonzero(new & ~ahead)):  # i is now ahead of j
            cause = cause_of(i, j)
            gained[cause][i] += 1
            gained[cause][j] -= 1
            racing = bool(cause == "on_track" and green[lap - 1, [i, j]].all() and quick[lap - 1, [i, j]].all())
            if racing:
                made[i] += 1
                suffered[j] += 1
            swaps.append((lap, cars[i], cars[j], cause, racing))
        ahead = new

    for lap in range(1, total + 1):
        here = ~np.isnan(pos[lap - 1])
        gone = ~finished & (last < lap)
        both = here[:, None] & here[None, :]
        new = np.where(both, _ahead_of(np.where(here, pos[lap - 1], np.inf)), ahead)
        # A car still running is ahead of one that has dropped out. A lapped car that has taken the flag keeps its place.
        new = np.where(~gone[:, None] & gone[None, :], True, np.where(gone[:, None] & ~gone[None, :], False, new))
        dropping = ~finished & (last <= lap)

        def cause_of(i: int, j: int) -> str:
            if dropping[i] or dropping[j]:
                return "retired"
            if lap == 1:
                return "start"
            if red[lap - 1, i] or red[lap - 1, j]:
                return "red_flag"
            if pit[lap - 1, i] or pit[lap - 1, j]:
                return "stops"
            return "on_track"

        move(new, cause_of, lap)

    # Anyone who dropped out on the last lap is behind everyone who finished.
    new = np.where(finished[:, None] & ~finished[None, :], True, np.where(~finished[:, None] & finished[None, :], False, ahead))
    disqualified = (r["status"] == "Disqualified").to_numpy()

    def after_flag(i: int, j: int) -> str:
        # Between two cars that didn't finish, or one that did and one that didn't, it's how retirements are listed.
        return "penalties" if (finished[i] and finished[j]) or disqualified[i] or disqualified[j] else "retired"

    move(new, after_flag, total)
    move(_ahead_of(r["position"].to_numpy()), after_flag, total)

    out = pd.DataFrame(gained, index=r.index)
    out["passes"], out["passed"] = made, suffered
    return out, pd.DataFrame(swaps, columns=["lap", "gained", "lost", "cause", "pass"])


def timing_faults(race: Race) -> list[str]:
    """Finishers whose laps can't be squared with the official result: their
    official gap to the winner is smaller than the one in the lap data."""
    if not race.total:
        return []
    r = race.results
    on_lead_lap = r[r["classified"] & r["time_s"].notna() & (r["laps"] == r["laps"].max())]
    if on_lead_lap.empty or on_lead_lap.iloc[0]["position"] != 1:
        return []
    at_flag = race.laps[race.laps["lap"] == race.total].set_index("driver_id")["gap"].reindex(on_lead_lap.index)
    winner = on_lead_lap.index[0]
    official = on_lead_lap["time_s"] - on_lead_lap["time_s"].iloc[0]
    measured = at_flag - at_flag[winner]
    # If the winner had a penalty themselves everyone's gap shrinks together; that isn't a fault in one car's laps.
    shift = float((official - measured).median())
    too_quick = (official - measured - min(shift, 0.0)) < -TIMING_FAULT_S
    # Ergast's times slip too (Ocon and Stroll, Abu Dhabi 2020). It only matters when the order is wrong with it.
    last = race.laps[race.laps["lap"] == race.total].set_index("driver_id")["pos"].reindex(on_lead_lap.index)
    return on_lead_lap.index[too_quick & (last - on_lead_lap["position"] >= 2)].tolist()
