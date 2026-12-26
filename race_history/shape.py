"""The shape of a race: its phases, the plans teams ran, and, when it rained,
when each kind of tyre was the one to be on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race
from race_history.summary import leaders

LONG_PHASE = 24  # a green run longer than this is split, into parts of about PART laps
PART = 16
MIN_PHASE_LAPS = 5  # clean laps a car needs in a phase, or a stint, for its pace there to count
EVEN_S = 0.5  # slicks and wet-weather tyres closer than this are even
MIN_EACH = 2  # cars on slicks and on wet-weather tyres, for a lap to compare them


def stints(laps: pd.DataFrame, free_from: set[int], paced: pd.DataFrame | None = None) -> list[dict]:
    """One car's unbroken runs on a set of tyres. `pace` is the run's average
    against the average car on the same laps, tyres and fuel taken out."""
    out = []
    for _, g in laps.groupby((laps["stint"] != laps["stint"].shift()).cumsum()):
        known = g["compound"].dropna()
        age = g["tyre_age"].iloc[0]
        first, last = int(g["lap"].iloc[0]), int(g["lap"].iloc[-1])
        rel = paced.loc[paced["lap"].between(first, last), "rel"] if paced is not None else pd.Series(dtype=float)
        times = g.loc[g["green"] & ~g["pit"] & (g["lap"] > 1), "t"].dropna()
        out.append({
            "compound": known.mode().iloc[0] if len(known) else None, "from": first, "to": last,
            "used": None if pd.isna(age) else bool(age > 1), "free": first in free_from,
            "lap_s": float(times.median()) if len(times) >= 3 else None, "pace": float(rel.mean()) if len(rel) >= MIN_PHASE_LAPS else None,
        })
    return out


def strategies(cars: pd.DataFrame, runs: dict[str, list[dict]]) -> list[dict]:
    """The plans the finishers ran, most used first: the compounds in order,
    who ran them, and how they came out against where they started."""
    c = cars[cars["classified"]]
    plans: dict[tuple, list[str]] = {}
    for d in c.index:
        order = tuple(s["compound"] for s in runs.get(d, []))
        if order and all(order):
            plans.setdefault(order, []).append(d)
    out = []
    for order, who in plans.items():
        g = c.loc[who]
        changes = [[runs[d][i]["from"] - 1 for d in who] for i in range(1, len(order))]
        out.append({
            "compounds": list(order), "drivers": who, "best": int(g["position"].min()), "finish": float(g["position"].mean()),
            "gained": float((g["grid_rank"] - g["position"]).mean()), "changes": [{"first": min(x), "usual": float(np.median(x)), "last": max(x)} for x in changes],
        })
    return sorted(out, key=lambda p: (-len(p["drivers"]), p["best"]))


def _spans(total: int, neutral: list[dict]) -> list[tuple[str, int, int]]:
    out, lap = [], 1
    for s in [*neutral, {"kind": "end", "from": total + 1, "to": total + 1}]:
        size = s["from"] - lap
        if size > 0:
            parts = max(1, round(size / PART)) if size > LONG_PHASE else 1
            edges = np.linspace(lap, s["from"], parts + 1).round().astype(int)
            out += [("green", int(a), int(b) - 1) for a, b in zip(edges, edges[1:])]
        if s["kind"] != "end":
            out.append((s["kind"], s["from"], s["to"]))
            lap = s["to"] + 1
    return out


def phases(race: Race, neutral: list[dict], stops: pd.DataFrame, swaps: pd.DataFrame, paced: pd.DataFrame) -> list[dict]:
    """The race in order: green runs, split when they're long, and each
    interruption. `quickest` is every car whose pace in the phase can't be
    told from the quickest one's, at most three; more than that is nobody."""
    led = leaders(race)
    gone = race.results[race.results["started"] & ~race.results["classified"] & (race.results["status"] != "Disqualified")]
    out = []
    for kind, a, b in _spans(race.total, neutral):
        inside = lambda s: s.between(a, b)  # noqa: E731
        quickest: list[str] = []
        lead = None
        laps = paced[inside(paced["lap"])]
        if kind == "green" and len(laps):
            running = race.laps.loc[inside(race.laps["lap"]), "driver_id"].nunique()
            size = laps.groupby("driver_id")["rel"].agg(["mean", "std", "size"])
            size = size[size["size"] >= MIN_PHASE_LAPS].sort_values("mean")
            # In changing weather only the cars on the usual tyres have laps to compare; a few of them aren't the field.
            if len(size) >= max(4, 0.6 * running):
                # Neighbouring laps repeat each other, so they're worth about half their number.
                se = size["std"] / np.sqrt(size["size"] / 2)
                near = size["mean"] - size["mean"].iloc[0] <= 1.96 * np.hypot(se, se.iloc[0])
                close = list(size.index[near])
                quickest = close if len(close) <= 3 else []
                if len(close) == 1:
                    lead = float(size["mean"].iloc[1] - size["mean"].iloc[0])
        at_end = led[led.index <= b]
        out.append({
            "kind": kind, "from": a, "to": b, "leader": at_end.iloc[-1] if len(at_end) else None,
            "passes": int((inside(swaps["lap"]) & swaps["pass"].astype(bool)).sum()),
            "stops": int((inside(stops["lap"]) & (stops["kind"] == "tyres")).sum()),
            "out": [d for d, n in gone["laps"].items() if a <= n + 1 <= b], "quickest": quickest, "quickest_by": lead,
        })
    return out


def crossover(race: Race, pace: pd.Series) -> list[dict]:
    """Slicks against wet-weather tyres, on the laps that had cars on both,
    with each car's own race pace taken out. Laps in a row with the same
    answer are one entry: which was quicker, and by how much at most."""
    laps = race.laps[race.laps["green"] & ~race.laps["pit"] & race.laps["t"].notna() & race.laps["compound"].notna() & (race.laps["lap"] > 1)].copy()
    if laps.empty:
        return []
    laps["wet"] = laps["compound"].isin(WET_TYRES)
    laps["own"] = laps["t"] - laps["driver_id"].map(pace).fillna(pace.median() if len(pace) else 0.0)
    both = laps.groupby(["lap", "wet"])["own"].agg(["median", "size"]).unstack()
    if laps["wet"].nunique() < 2:
        return []
    both = both[(both["size"] >= MIN_EACH).all(axis=1)]
    out: list[dict] = []
    for lap, gap in (both["median"][False] - both["median"][True]).items():
        quicker = "slicks" if gap < 0 else "wet-weather tyres"
        if abs(gap) < EVEN_S:
            continue
        if out and out[-1]["quicker"] == quicker and lap - out[-1]["to"] <= 2:
            out[-1].update(to=int(lap), by=max(out[-1]["by"], abs(float(gap))))
        else:
            out.append({"from": int(lap), "to": int(lap), "quicker": quicker, "by": abs(float(gap))})
    return out
