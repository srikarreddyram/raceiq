"""How quick each car really was in a race, with the circumstances taken out.

Average lap time mixes pace with fuel, tyres and when the laps were driven.
This compares like with like: every green racing lap is explained by the lap
it was set on (fuel load, track grip and weather are the same for everyone on
a given lap), the tyre and its age, and what's left over is the car and
driver. The result is seconds a lap against the quickest car, on equal tyres
at the same moment of the race.

Left out: lap 1, laps in or out of the pits, anything under a flag, laps more
than 7% off the car's own median, and laps on slicks while most of the field
was on wet-weather tyres or the other way round.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race

SLOW_LAP = 1.07
MIN_LAPS = 8  # fewer clean laps and there's no pace to speak of
MIN_CARS = 4


def clean_laps(race: Race) -> pd.DataFrame:
    laps = race.laps
    ok = laps["green"] & ~laps["pit"] & (laps["lap"] > 1) & laps["t"].notna() & laps["compound"].notna() & laps["tyre_age"].notna()
    laps = laps[ok].copy()
    if laps.empty:
        return laps
    laps["wet_tyre"] = laps["compound"].isin(WET_TYRES)
    usual = laps.groupby("lap")["wet_tyre"].transform("mean") > 0.5
    laps = laps[laps["wet_tyre"] == usual]
    laps = laps[laps["t"] <= SLOW_LAP * laps.groupby("driver_id")["t"].transform("median")]
    # A lap only one or two cars set says nothing about how they compare.
    laps = laps[laps.groupby("lap")["driver_id"].transform("size") >= MIN_CARS]
    return laps[laps.groupby("driver_id")["lap"].transform("size") >= MIN_LAPS]


def race_pace(race: Race, tyres: bool = True) -> pd.DataFrame:
    """Per car: `pace` (s/lap behind the quickest, 0 for the quickest),
    `pace_se`, and `pace_laps`, the laps it rests on."""
    return fit_pace(race, tyres)[0]


def fit_pace(race: Race, tyres: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """race_pace, and the laps behind it with `rel`: each lap on the same
    scale, seconds behind the quickest car's average, so any run of laps can
    be averaged and compared."""
    empty = pd.DataFrame(columns=["pace", "pace_se", "pace_laps"], dtype=float)
    laps = clean_laps(race)
    none = laps.iloc[:0].assign(rel=np.nan)
    if laps.empty or laps["driver_id"].nunique() < MIN_CARS:
        return empty, none
    for attempt in range(2):
        cars = sorted(laps["driver_id"].unique())
        blocks = [pd.get_dummies(laps["driver_id"])[cars].to_numpy(float), pd.get_dummies(laps["lap"]).to_numpy(float)[:, 1:]]
        if tyres:
            # Each compound's own level and wear, both measured from the race itself.
            kinds = pd.get_dummies(laps["compound"]).to_numpy(float)
            blocks += [kinds[:, 1:], kinds * laps["tyre_age"].to_numpy(float)[:, None]]
        X, y = np.hstack(blocks), laps["t"].to_numpy(float)
        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        left = y - X @ beta
        spread = 1.4826 * np.median(np.abs(left - np.median(left))) or 1e-9
        if attempt == 0:  # once more without mistakes, traffic jams and lift-and-coast laps
            keep = np.abs(left) <= 4 * spread
            laps = laps[keep]
            laps = laps[laps.groupby("driver_id")["lap"].transform("size") >= MIN_LAPS]
            if laps["driver_id"].nunique() < MIN_CARS:
                return empty, none
    k = len(cars)
    sigma2 = float(left @ left) / max(len(y) - rank, 1)
    cov = np.linalg.pinv(X.T @ X)[:k, :k] * sigma2
    # Neighbouring laps repeat each other's errors, so they count for less than their number.
    res = pd.Series(left, index=laps.index)
    prev = res.groupby(laps["driver_id"]).shift(1)
    rho = float(np.clip(res.corr(prev), 0.0, 0.95)) if prev.notna().sum() > 20 else 0.0
    centre = np.eye(k) - 1.0 / k
    se = np.sqrt(np.diag(centre @ cov @ centre) * (1 + rho) / (1 - rho))
    level = beta[:k] - beta[:k].min()
    n = laps.groupby("driver_id").size().reindex(cars)
    table = pd.DataFrame({"pace": level, "pace_se": se, "pace_laps": n.to_numpy()}, index=pd.Index(cars, name="driver_id"))
    return table, laps.assign(rel=left + laps["driver_id"].map(table["pace"]))
