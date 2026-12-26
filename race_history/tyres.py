"""How the tyres worked in one race: which compound was quicker, how fast each
one wore, who looked after them, and which plans came off.

The laps are compared the way race_history/pace.py does it. Every car on a
given lap has the same fuel used, track and weather, so with a constant per
car and a constant per lap, what's left between two cars is their tyres. A
car's own stops then show what a new set was worth. Laps spent within 1.5 s
of the car ahead get their own term, since dirty air slows a car whatever it
is on.

Checked over every dry race (tests/test_race_tyres.py repeats it on some): splitting each field into two halves and measuring both, the wear
rates rank much the same way (0.57) and agree within their 95% ranges 95% of
the time. The gap between new compounds is much harder to see: its ranges are
honest too (95%), but typically +/- 0.45 s a lap, so four gaps in five can't
be told from zero and the report says so. How a car treats its tyres against
the field carries over from a season's odd rounds to its even ones
(correlation 0.41 for the same driver), so that isn't noise either.

The ranges come from leaving out one car at a time. The usual shortcut,
errors clustered by car, failed the same check: its ranges were about half
as wide as they should be.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race
from race_history.pace import MIN_CARS, clean_laps

CLOSE_S = 1.5  # behind another car by less than this, the lap was driven in its air
MIN_COMPOUND_CARS = 3
MIN_COMPOUND_LAPS = 20
BIN = 5  # laps of tyre age per point on the tyre-life curve
SOFTEST_FIRST = ("HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
_REFERENCE_LAPS = (2, 3, 4)  # laps either side of a stop that set the car's normal pace, as in strategy_engine/pit_loss.py


@dataclass
class TyreFit:
    """One race's tyres, dry or wet. `table` has a row per compound: `level`,
    a new set's pace against a new set of `reference` (s/lap, positive is
    slower), and `wear`, seconds a lap lost with each lap of age; each with
    its standard error."""

    reference: str
    table: pd.DataFrame
    curve: pd.DataFrame  # compound, age_from, age_to, pace, se, laps
    care: pd.DataFrame  # per car: extra wear against the field (s/lap per lap), and its error


def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s)[0]


def _solve(y: np.ndarray, Z: np.ndarray, car: np.ndarray, lap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares of y on Z with a constant per car and per lap. Returns
    the coefficients, what's left over, and which columns the race can
    actually tell apart from those constants."""
    n_cars, n_laps = car.max() + 1, lap.max() + 1
    W = np.column_stack([y, Z])
    count = np.zeros((n_cars, n_laps))
    np.add.at(count, (car, lap), 1)
    share = count / np.maximum(count.sum(1), 1)[:, None]

    def without_cars(M: np.ndarray) -> np.ndarray:
        total = np.zeros((n_cars, M.shape[1]))
        np.add.at(total, car, M)
        return M - (total / np.maximum(count.sum(1), 1)[:, None])[car]

    by_car = without_cars(W)
    by_lap = np.zeros((n_laps, W.shape[1]))
    np.add.at(by_lap, lap, by_car)
    effects = np.linalg.pinv(np.diag(count.sum(0)) - share.T @ count, rcond=1e-10, hermitian=True) @ by_lap
    left = by_car - without_cars(effects[lap])
    yr, Zr = left[:, 0], left[:, 1:]
    told = (Zr**2).sum(0) > 1e-4 * (Z**2).sum(0)
    beta = np.linalg.pinv(Zr.T @ Zr, rcond=1e-8, hermitian=True) @ (Zr.T @ yr)
    return beta, yr - Zr @ beta, told


def _leave_one_out(laps: pd.DataFrame, Z: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Standard errors from refitting without each car in turn."""
    y, car = laps["t"].to_numpy(float), _codes(laps["driver_id"])
    cars = car.max() + 1
    refits = []
    for c in range(cars):
        m = car != c
        refits.append(_solve(y[m], Z[m], _codes(laps["driver_id"][m]), _codes(laps["lap"][m]))[0])
    return np.sqrt((cars - 1) / cars * ((np.array(refits) - beta) ** 2).sum(0))


def _in_traffic(laps: pd.DataFrame) -> np.ndarray:
    return ((laps["ahead"] < CLOSE_S) & (laps["pos"] > 1)).to_numpy(float)[:, None]


def _design(laps: pd.DataFrame, kinds: list[str]) -> np.ndarray:
    on = np.stack([(laps["compound"] == k).to_numpy(float) for k in kinds], 1)
    return np.hstack([on[:, 1:], on * (laps["tyre_age"].to_numpy(float) - 1)[:, None], _in_traffic(laps)])


def _curve(laps: pd.DataFrame, kinds: list[str]) -> pd.DataFrame:
    """The same comparison without assuming tyres fade in a straight line:
    a free value for every five laps of age. Zero is the reference compound's
    first five laps."""
    bins = ((laps["tyre_age"] - 1) // BIN).astype(int)
    cells = laps.groupby([laps["compound"], bins.rename("bin")]).agg(cars=("driver_id", "nunique"), laps=("t", "size"))
    cells = cells[(cells["cars"] >= 2) & (cells["laps"] >= 5)]
    use = pd.MultiIndex.from_arrays([laps["compound"], bins]).isin(cells.index)
    laps, bins = laps[use], bins[use]
    keys = sorted(cells.index, key=lambda k: (kinds.index(k[0]), k[1]))
    if len(keys) < 2 or laps["driver_id"].nunique() < MIN_CARS:
        return pd.DataFrame(columns=["compound", "age_from", "age_to", "pace", "se", "laps"])
    Z = np.hstack([np.stack([((laps["compound"] == k) & (bins == b)).to_numpy(float) for k, b in keys[1:]], 1), _in_traffic(laps)])
    beta, _, told = _solve(laps["t"].to_numpy(float), Z, _codes(laps["driver_id"]), _codes(laps["lap"]))
    se = _leave_one_out(laps, Z, beta)
    rows = [(k, b * BIN + 1, (b + 1) * BIN, 0.0 if i == 0 else beta[i - 1], 0.0 if i == 0 else se[i - 1], int(cells.at[(k, b), "laps"]))
            for i, (k, b) in enumerate(keys) if i == 0 or told[i - 1]]
    return pd.DataFrame(rows, columns=["compound", "age_from", "age_to", "pace", "se", "laps"])


def _care(laps: pd.DataFrame, left: np.ndarray) -> pd.DataFrame:
    """Whether a car's laps faded faster or slower than its tyres should have
    made them, inside each stint. Positive: harder on its tyres than the field."""
    laps = laps.assign(left=left)
    by_stint = laps.groupby(["driver_id", "stint"])
    age = laps["tyre_age"] - by_stint["tyre_age"].transform("mean")
    top, bottom = (age * laps["left"]).groupby(laps["driver_id"]).sum(), (age**2).groupby(laps["driver_id"]).sum()
    top, bottom = top[bottom > 150], bottom[bottom > 150]  # about one 13-lap stint
    slope = top / bottom
    miss = laps["left"] - by_stint["left"].transform("mean") - age * laps["driver_id"].map(slope)
    before = miss.groupby([laps["driver_id"], laps["stint"]]).shift(1)
    rho = float(np.clip(miss.corr(before), 0.0, 0.9)) if before.notna().sum() > 20 else 0.0
    var = (miss**2).groupby(laps["driver_id"]).mean()
    return pd.DataFrame({"care": slope, "care_se": np.sqrt(var.reindex(slope.index) / bottom * (1 + rho) / (1 - rho))})


def fit_tyres(race: Race, wet: bool = False, curve: bool = True) -> TyreFit | None:
    """None when the race has too little clean running on that kind of tyre."""
    laps = clean_laps(race)
    if laps.empty:
        return None
    laps = laps[(laps["wet_tyre"] == wet) & laps["stint"].notna()]
    size = laps.groupby("compound").agg(cars=("driver_id", "nunique"), laps=("t", "size"))
    size = size[(size["cars"] >= MIN_COMPOUND_CARS) & (size["laps"] >= MIN_COMPOUND_LAPS)].sort_values("laps", ascending=False)
    kinds = list(size.index)
    laps = laps[laps["compound"].isin(kinds)]
    if not kinds or laps["driver_id"].nunique() < MIN_CARS:
        return None
    for attempt in range(2):
        Z = _design(laps, kinds)
        beta, left, told = _solve(laps["t"].to_numpy(float), Z, _codes(laps["driver_id"]), _codes(laps["lap"]))
        if attempt == 0:  # once more without mistakes and lift-and-coast laps
            laps = laps[np.abs(left) <= 4 * 1.4826 * np.median(np.abs(left))]
            if laps["driver_id"].nunique() < MIN_CARS or set(laps["compound"]) != set(kinds):
                return None
    se = _leave_one_out(laps, Z, beta)
    n = len(kinds)
    table = pd.DataFrame({
        "level": [0.0, *np.where(told[: n - 1], beta[: n - 1], np.nan)], "level_se": [0.0, *se[: n - 1]],
        "wear": np.where(told[n - 1 : 2 * n - 1], beta[n - 1 : 2 * n - 1], np.nan), "wear_se": se[n - 1 : 2 * n - 1],
        "laps": laps["compound"].value_counts().reindex(kinds).to_numpy(),
    }, index=pd.Index(kinds, name="compound"))
    return TyreFit(kinds[0], table, _curve(laps, kinds) if curve else pd.DataFrame(), _care(laps, left))


def race_wear(fit: TyreFit | None) -> tuple[float, float]:
    """One figure for how hard the race was on its tyres, and its error: the
    compounds' wear rates, weighted by the laps run on each."""
    t = None if fit is None else fit.table.dropna(subset=["wear"])
    if t is None or t.empty:
        return float("nan"), float("nan")
    share = t["laps"] / t["laps"].sum()
    return float((share * t["wear"]).sum()), float(np.sqrt((share**2 * t["wear_se"] ** 2).sum()))


def stop_cost(race: Race) -> float:
    """What a green-flag stop cost here against staying out: the lap in and
    the lap out, minus two of the car's normal laps around them."""
    laps = race.laps
    if laps.empty:
        return float("nan")
    car = laps.groupby("driver_id")
    normal = laps["t"].where(~laps["pit"] & laps["green"])
    around = pd.concat([normal.groupby(laps["driver_id"]).shift(s) for k in _REFERENCE_LAPS for s in (k, -(k + 1))], axis=1)
    cost = laps["t"] + car["t"].shift(-1) - 2 * around.median(axis=1)
    stopped = (car["stint"].shift(-1) > laps["stint"]) & laps["green"] & car["green"].shift(-1).eq(True)
    cost = cost[stopped & (around.notna().sum(axis=1) >= 4) & cost.between(5, 60)]
    return float(cost.median()) if len(cost) >= 3 else float("nan")


def stops_by_wear(wear: float, cost: float, laps: int) -> list[float] | None:
    """Seconds lost over the race with one, two and three evenly spaced stops:
    what the stops cost plus what the tyres' ageing costs. Traffic, safety
    cars and the compounds' own pace aren't in it. The quickest of the three
    was the field's usual number in 74% of the dry races without a red flag,
    where always saying one would have been right in 55%."""
    if not (wear > 0 and cost > 0 and laps > 0):
        return None
    return [n * cost + wear * laps**2 / (2 * (n + 1)) for n in (1, 2, 3)]


def usage(race: Race, runs: dict[str, list[dict]]) -> pd.DataFrame:
    """How the field used each compound, softest first. A typical stint is
    one the team chose to end: not the last, which ends because the race
    does, nor one cut short by a red flag."""
    rows = []
    for d, stints in runs.items():
        for i, s in enumerate(stints):
            if s["compound"]:
                rows.append((s["compound"], d, s["to"] - s["from"] + 1, i < len(stints) - 1 and not stints[i + 1]["free"], i == 0))
    r = pd.DataFrame(rows, columns=["compound", "driver_id", "laps", "changed", "start"])
    out = []
    for kind in SOFTEST_FIRST:
        g = r[r["compound"] == kind]
        if g.empty:
            continue
        ended = g.loc[g["changed"], "laps"]
        longest = g.loc[g["laps"].idxmax()]
        out.append({"compound": kind, "wet": kind in WET_TYRES, "cars": g["driver_id"].nunique(), "started": int(g["start"].sum()), "stints": len(g), "laps": int(g["laps"].sum()),
                    "share": float(g["laps"].sum() / r["laps"].sum()), "typical": float(ended.median()) if len(ended) >= 3 else None, "longest": int(longest["laps"]), "longest_by": longest["driver_id"]})
    return pd.DataFrame(out)
