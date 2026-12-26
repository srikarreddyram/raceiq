"""One finished race, taken apart: the result, every car's race lap by lap,
and a short account of what decided it.

The account is written from the same figures the page shows. Each line is a
rule that only speaks when its fact is there and is big enough to matter, so
a quiet race gets a short account.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from race_history.load import WET_TYRES, Race, load
from race_history.pace import fit_pace
from race_history.places import CAUSES, account, timing_faults
from race_history.shape import crossover, phases, stints, strategies
from race_history.stops import neutralised, pit_stops, undercuts
from race_history.summary import CLEAR_WEAR_SE, dry_tyres, leaders, summarise
from race_history.tyres import TyreFit, stops_by_wear, usage

COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
CAUSE_WORDS = {"start": "on lap 1", "on_track": "on track", "stops": "at the stops", "red_flag": "under the red flag", "retired": "from retirements", "penalties": "from penalties after the flag"}
SPAN_WORDS = {"sc": "Safety car", "vsc": "Virtual safety car", "red": "Red flag"}
MOVED = 5  # places, before a climb or a fall is worth a line
_PENALTY = re.compile(r"(?:(\d+) SECOND )?(TIME|STOP/GO|DRIVE THROUGH) PENALTY FOR CAR \d+ \((\w+)\)(?:\s*[-–]\s*(.*?))?\s*(?:\(\d\d:\d\d:\d\d\))?\s*$")


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def number(n: int) -> str:
    return COUNT[n] if 0 <= n < len(COUNT) else str(n)


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}" if items else ""


def laps_text(a: int, b: int) -> str:
    return f"lap {a}" if a == b else f"laps {a} to {b}"


@dataclass
class Told:
    """What the writer needs to hand, worked out once."""

    race: Race
    cars: pd.DataFrame  # race_history.summary's row per car, by driver_id
    summary: dict
    swaps: pd.DataFrame
    stops: pd.DataFrame
    fights: pd.DataFrame
    spans: list[dict]
    names: dict[str, str]
    faults: list[str]
    tyres: TyreFit | None
    used: pd.DataFrame  # tyres.usage
    usual_wear: float  # the season's average, for comparison
    switch: list[dict]  # shape.crossover
    lines: list[dict] = field(default_factory=list)

    def say(self, title: str, text: str) -> None:
        self.lines.append({"title": title, "text": text})

    def name(self, driver_id: str) -> str:
        return self.names.get(driver_id, driver_id.split("_")[-1].title())


def _moves(gains: pd.Series, sign: int) -> str:
    """"four on track, two at the stops": the causes that pushed the same way
    as the total, and what was given back, so the numbers add up."""
    parts = sorted(((c, int(gains[f"gain_{c}"]) * sign) for c in CAUSES), key=lambda x: -x[1])
    text = ", ".join(f"{number(v)} {CAUSE_WORDS[c]}" for c, v in parts if v > 0)
    back = -sum(v for _, v in parts if v < 0)
    return text + (f", with {number(back)} {'lost' if sign > 0 else 'won back'} elsewhere" if back else "")


def _win(t: Told) -> None:
    r, s = t.race.results, t.summary
    who = r.index[0]
    order = leaders(t.race)
    led = int((order == who).sum())
    grid = int(r["grid"].iloc[0])
    came = "from the pit lane" if grid == 0 else "from the front of the grid" if grid == 1 else f"from {ordinal(grid)} on the grid"
    margin = f", {s['margin_s']:.1f} s ahead of {t.name(r.index[1])}" if pd.notna(s["margin_s"]) else ""
    text = f"{t.name(who)} won {came}{margin}"
    if t.race.total:
        text += f", leading {'every lap' if led == t.race.total else f'{led} of {t.race.total} laps'}"
    if t.spans and t.spans[-1]["to"] == t.race.total and t.race.total > 5:
        text += {"sc": ". It finished behind the safety car", "vsc": ". It finished under the virtual safety car", "red": ". The race was stopped early"}[t.spans[-1]["kind"]]
    t.say("The win", text + ".")

    if not t.race.total or order.empty or led == t.race.total:
        return
    if order.iloc[-1] != who:
        t.say("The lead", f"{t.name(order.iloc[-1])} crossed the line first and lost the win afterwards.")
        return
    behind = order.index[order != who]
    lap = int(behind.max()) + 1
    before = order.loc[lap - 1]
    swap = t.swaps[(t.swaps["lap"] == lap) & (t.swaps["gained"] == who) & (t.swaps["lost"] == before)]
    how = {
        "stops": f"when {t.name(before)} stopped", "on_track": f"by passing {t.name(before)}", "retired": f"when {t.name(before)} dropped out",
        "red_flag": "under the red flag", "start": "at the start",
    }.get(swap["cause"].iloc[0] if len(swap) else "", f"from {t.name(before)}")
    if led < lap and lap > 2:
        t.say("The lead", f"{t.name(who)} took it for good on lap {lap}, {how}.")


def _pace(t: Told) -> None:
    p = t.cars.dropna(subset=["pace"]).sort_values("pace")
    who = t.race.results.index[0]
    if len(p) < 2 or who not in p.index:
        return
    first, second = p.index[0], p.index[1]
    gap = lambda a, b: (p.at[b, "pace"] - p.at[a, "pace"], 1.96 * float(np.hypot(p.at[a, "pace_se"], p.at[b, "pace_se"])))  # noqa: E731
    if first == who:
        d, noise = gap(first, second)
        if d > noise:
            t.say("Pace", f"{t.name(who)} was the quickest car too, by {d:.2f} s a lap over {t.name(second)} on equal tyres.")
        else:
            t.say("Pace", f"{t.name(who)} and {t.name(second)} were too close on race pace to separate.")
        return
    d, noise = gap(first, who)
    if d > noise:
        place = int(t.cars.at[first, "position"]) if t.cars.at[first, "classified"] else None
        t.say("Pace", f"{t.name(first)} was quicker than the winner, by {d:.2f} s a lap on equal tyres, and {f'finished {ordinal(place)}' if place else 'did not finish'}.")
    else:
        t.say("Pace", f"No clear quickest car. {t.name(first)} and {t.name(who)} were within {max(d, 0.01):.2f} s a lap on equal tyres, which is too close to separate.")


def _interruptions(t: Told) -> None:
    order = t.race.results.index
    for s in t.spans:
        inside = t.stops[t.stops["lap"].between(s["from"], s["to"])]
        if s["kind"] == "red":
            t.say("Red flag", f"The race was stopped on lap {s['from']}, and everyone could change tyres for free.")
            continue
        who = [d for d in order if d in set(inside[inside["kind"] == "tyres"]["driver_id"])]
        front = [t.name(d) for d in who if t.cars.at[d, "classified"] and t.cars.at[d, "position"] <= 10]
        text = laps_text(s["from"], s["to"]).capitalize() + ". "
        if not who:
            text += "Nobody changed tyres under it."
        elif len(front) and len(front) <= 5:
            others = len(who) - len(front)
            text += f"{listed(front)} stopped under it" + (f", and {number(others)} further back." if others else ".")
        else:
            text += f"{number(len(who)).capitalize()} car{'s' if len(who) > 1 else ''} stopped under it."
        t.say(SPAN_WORDS[s["kind"]], text)


def _weather(t: Told) -> None:
    if not t.summary["wet"]:
        return
    known = t.race.laps[t.race.laps["compound"].notna()]
    wet = known["compound"].isin(WET_TYRES).groupby(known["lap"]).mean() >= 0.5
    laps = int(wet.sum())
    if wet.all():
        t.say("Rain", "Most of the field was on wet-weather tyres from start to finish.")
    elif wet.iloc[0]:
        t.say("Rain", f"A wet start. Most of the field was on wet-weather tyres for {number(laps)} of the {t.race.total} laps, and on slicks by lap {int(wet[~wet].index.min())}.")
    else:
        t.say("Rain", f"Most of the field was on wet-weather tyres by lap {int(wet[wet].index.min())}, for {number(laps)} laps in all.")


def _movers(t: Told) -> None:
    c = t.cars[t.cars["classified"] & t.cars["gain_start"].notna() & ~t.cars.index.isin(t.faults)].copy()
    if c.empty:
        return
    c["net"] = c["grid_rank"] - c["position"]
    c = c.sort_values(["net", "position"], ascending=[False, True])
    up, down = c.iloc[0], c.sort_values(["net", "position"], ascending=[True, True]).iloc[0]
    start = lambda x: "the pit lane" if x["grid"] == 0 else ordinal(int(x["grid"]))  # noqa: E731
    if up["net"] >= MOVED and up["position"] > 1:
        t.say("Biggest climb", f"{t.name(up.name)}, {start(up)} to {ordinal(int(up['position']))}: {_moves(up, 1)}.")
    if down["net"] <= -MOVED:
        t.say("Biggest fall", f"{t.name(down.name)}, {start(down)} to {ordinal(int(down['position']))}: {_moves(down, -1)}.")


def _strategy(t: Told) -> None:
    c = t.cars[t.cars["classified"]]
    if c.empty or c["stops"].isna().all() or t.race.total < 20:
        return
    counts = c["stops"].astype(int).value_counts()
    usual, n = int(counts.index[0]), int(counts.iloc[0])
    winner = int(c.iloc[0]["stops"])
    times = lambda k: {0: "didn't stop", 1: "stopped once", 2: "stopped twice"}.get(k, f"stopped {number(k)} times")  # noqa: E731
    text = f"{number(n).capitalize() if n < 10 else n} of the {len(c)} finishers {times(usual)}"
    text += ", the winner included." if winner == usual else f". The winner {times(winner)}."
    good = t.fights[(t.fights["kind"] == "undercut") & t.fights["worked"].eq(True)]
    good = good[good["chaser"].map(t.cars["position"]) <= 10]
    if len(good):
        best = good.assign(p=good["chaser"].map(t.cars["position"])).sort_values("p").iloc[0]
        text += f" {t.name(best['chaser'])} undercut {t.name(best['target'])} on lap {int(best['lap'])}."
    t.say("Stops", text)


def tyre(kind: str, many: bool = True) -> str:
    return ("full wet" if kind == "WET" else kind.lower()) + ("s" if many else "")


def _tyres(t: Told) -> None:
    if t.switch:
        text = ", then ".join(f"{x['quicker']} were quicker on {laps_text(x['from'], x['to'])}, by {'up to ' if x['to'] > x['from'] else ''}{x['by']:.1f} s" for x in t.switch)
        t.say("Slicks or wets", f"With cars on both, {text}.")
    if t.tyres is None:
        return
    f = t.tyres.table
    order = [k for k in t.used["compound"] if k in f.index]
    clear = [k for k in order if f.at[k, "wear"] > 1.96 * f.at[k, "wear_se"]]
    said = []
    if clear:
        first, *rest = sorted(clear, key=lambda k: -f.at[k, "wear"])
        text = f"{tyre(first).capitalize()} lost {f.at[first, 'wear']:.2f} s a lap with every lap they aged"
        if rest:
            text += ", " + listed([f"{tyre(k)} {f.at[k, 'wear']:.2f}" for k in rest])
        wear, se = t.summary["tyre_wear"], CLEAR_WEAR_SE / 2
        if pd.notna(wear) and t.usual_wear > 0:
            if wear > 1.4 * t.usual_wear and wear - se > t.usual_wear:
                text += f". That's hard on tyres: the {t.summary['season']} average is {t.usual_wear:.2f}"
            elif wear < 0.6 * t.usual_wear:
                text += f". That's gentle: the {t.summary['season']} average is {t.usual_wear:.2f}"
        said.append(text + ".")
    else:
        said.append("No compound lost a measurable amount of time as it aged.")
    pairs = [(a, b) for n, a in enumerate(order) for b in order[n + 1 :]]
    gaps = []
    for a, b in pairs:
        # Only comparisons with the reference carry their own error.
        if t.tyres.reference not in (a, b):
            continue
        d, se = f.at[b, "level"] - f.at[a, "level"], max(f.at[a, "level_se"], f.at[b, "level_se"])
        if abs(d) > 1.96 * se:
            quick, slow = (a, b) if d > 0 else (b, a)
            gaps.append(f"a new {tyre(quick, False)} was {abs(d):.1f} s a lap quicker than a new {tyre(slow, False)}")
    if gaps:
        text = ", and ".join(gaps)
        said.append(text[0].upper() + text[1:] + ".")
    elif len(order) > 1:
        said.append("New, the compounds were too close to separate.")
    t.say("Tyres", " ".join(said))
    long = t.used.loc[t.used["longest"].idxmax()]
    t.say("Longest stint", f"{t.name(long['longest_by'])}, {long['longest']} laps on {tyre(long['compound'])}.")


def _out(t: Told) -> None:
    r = t.race.results
    gone = r[r["started"] & ~r["classified"] & (r["status"] != "Disqualified")].sort_values("laps")
    absent = [t.name(d) for d in r.index[~r["started"]]]
    out = []
    if len(gone):
        reason = lambda s: "" if s in ("Retired", "Did not start") else f", {s.lower()}"  # noqa: E731
        out.append(listed([f"{t.name(d)} (lap {int(x['laps']) + 1}{reason(x['status'])})" for d, x in gone.iterrows()]) + ".")
    if absent:
        out.append(f"{listed(absent)} didn't start.")
    if out:
        t.say("Out", " ".join(out))
    dsq = [t.name(d) for d in r.index[r["status"] == "Disqualified"]]
    late = t.cars[t.cars["gain_penalties"].lt(0) & t.cars["classified"] & ~t.cars.index.isin(t.faults)]
    lost = [(t.name(d), int(-x["gain_penalties"])) for d, x in late.sort_values("gain_penalties").iterrows()][:4] if not t.faults else []
    if dsq or lost:
        text = f"{listed(dsq)} {'was' if len(dsq) == 1 else 'were'} disqualified. " if dsq else ""
        if lost:
            text += f"The official result has {listed([f'{who} {number(n)}' for who, n in lost])} place{'s' if lost[-1][1] > 1 else ''} lower than at the line."
        t.say("After the flag", text.strip())


def _penalties(con: duckdb.DuckDBPyConnection, date: str, codes: dict[str, str]) -> list[dict] | None:
    """The stewards' penalties during the race, from race control's messages.
    None when those messages weren't collected, which is every race before
    2023 and most of 2024."""
    rows = con.execute("SELECT message, lap_number FROM bronze.openf1_race_control WHERE substr(date, 1, 10) = ? ORDER BY date", [date]).fetchall()
    if not rows:
        return None
    out = []
    for message, lap in rows:
        m = None if "SERVED" in message else _PENALTY.search(message)
        if m and m[3] in codes:
            kind = {"TIME": f"{m[1]} seconds", "STOP/GO": f"{m[1]}-second stop-go", "DRIVE THROUGH": "Drive-through"}[m[2]]
            out.append({"driver_id": codes[m[3]], "lap": None if lap is None else int(lap), "penalty": kind, "reason": (m[4] or "").strip().capitalize() or None})
    return out


def _num(v, digits: int | None = None):
    if v is None or pd.isna(v):
        return None
    return float(v) if digits is None else round(float(v), digits)


def _tyre_report(t: Told) -> dict | None:
    if not t.race.total:
        return None
    fit, wear, cost = t.tyres, t.summary["tyre_wear"], t.summary["stop_cost_s"]
    table = fit.table if fit else pd.DataFrame()
    compounds = []
    for u in t.used.itertuples():
        m = table.loc[u.compound] if u.compound in table.index else {}
        compounds.append({"compound": u.compound, "wet": bool(u.wet), "cars": int(u.cars), "started": int(u.started), "stints": int(u.stints), "laps": int(u.laps), "share": round(float(u.share), 3),
                          "typical": _num(u.typical), "longest": int(u.longest), "longest_by": u.longest_by, "measured_laps": int(m.get("laps", 0)),
                          **{k: _num(m.get(k), 4) for k in ("level", "level_se", "wear", "wear_se")}})
    return {
        "compounds": compounds, "reference": fit.reference if fit else None,
        "curve": [{"compound": c.compound, "age_from": int(c.age_from), "age_to": int(c.age_to), "pace": round(c.pace, 3), "se": round(c.se, 3), "laps": int(c.laps)} for c in fit.curve.itertuples()] if fit else [],
        "wear": _num(wear, 4), "usual_wear": _num(t.usual_wear, 4), "stop_cost_s": _num(cost, 1),
        "by_stops": [round(x, 1) for x in best] if (best := stops_by_wear(wear, cost, t.race.total)) else None, "crossover": t.switch,
    }


def report(con: duckdb.DuckDBPyConnection, race_id: str) -> dict:
    race = load(con, race_id)
    tyres = dry_tyres(race)
    cars, summary = summarise(race, tyres)
    cars = cars.set_index("driver_id")
    where = con.execute(
        "SELECT s.name, s.date, s.circuit_id, c.name FROM gold.race_summary s LEFT JOIN silver.circuits c USING (circuit_id) WHERE s.race_id = ?", [race_id]
    ).fetchone()
    if where is None:
        raise LookupError(f"Race {race_id!r} isn't in gold.race_summary; rebuild it with: uv run python -m pipelines.gold.run")
    people = {d: (g, f) for d, g, f in con.execute("SELECT DISTINCT driver_id, given_name, family_name FROM silver.drivers WHERE season = ?", [summary["season"]]).fetchall()}
    _, swaps = account(race)
    stops, spans, faults = pit_stops(race), neutralised(race), timing_faults(race)
    fights = undercuts(race, stops)
    pace, paced = fit_pace(race)
    by_car = dict(tuple(race.laps.groupby("driver_id")))
    laps_of = dict(tuple(paced.assign(rel=paced["rel"] - pace["pace"].mean()).groupby("driver_id")))
    free = stops[stops["kind"] == "red_flag"]
    runs = {d: stints(laps, set(free.loc[free["driver_id"] == d, "lap"] + 1), laps_of.get(d)) for d, laps in by_car.items()}
    used = usage(race, runs)
    usual_wear = con.execute("SELECT avg(tyre_wear) FROM gold.race_summary WHERE season = ?", [summary["season"]]).fetchone()[0]
    switch = crossover(race, pace["pace"]) if summary["wet"] else []
    told = Told(race, cars, summary, swaps, stops, fights, spans, {d: f for d, (_, f) in people.items()}, faults, tyres, used, usual_wear or float("nan"), switch)
    for write in (_win, _pace, _interruptions, _weather, _strategy, _tyres, _movers, _out):
        write(told)

    # The season around it, so a figure can be read as a lot or a little.
    usual = con.execute(
        "SELECT median(margin_s), avg(lead_changes), avg(passes), avg(not_classified), avg(stops_per_car) FROM gold.race_summary WHERE season = ?", [summary["season"]]
    ).fetchone()
    most_laps = int(race.results["laps"].max())
    out_cars = []
    for d, r in race.results.iterrows():
        c, laps = cars.loc[d], by_car.get(d)
        mine = stops[stops["driver_id"] == d]
        out_cars.append({
            "driver_id": d, "code": r["code"], "name": " ".join(people.get(d, ("", told.name(d)))).strip(), "surname": told.name(d), "team_id": r["team_id"],
            "grid": int(r["grid"]), "position": int(r["position"]), "status": r["status"], "classified": bool(r["classified"]), "started": bool(r["started"]),
            "laps": int(r["laps"]), "laps_down": most_laps - int(r["laps"]), "points": float(r["points"]),
            "gap_s": _num(r["time_s"] - race.results["time_s"].iloc[0], 3) if r["classified"] and r["laps"] == most_laps else None,
            "best_lap": _num(c["best_lap"], 3), "pace": _num(c["pace"], 3), "pace_se": _num(c["pace_se"], 3), "pace_laps": int(c["pace_laps"]) if pd.notna(c["pace_laps"]) else 0,
            "gains": {k: int(c[f"gain_{k}"]) for k in CAUSES} if race.total else None,
            "passes": int(c["passes"]) if race.total else None, "passed": int(c["passed"]) if race.total else None,
            "stops": int(c["stops"]) if race.total else None, "laps_led": int(c["laps_led"]) if race.total else None,
            "tyre_care": _num(c["tyre_care"], 4), "tyre_care_se": _num(tyres.care["care_se"].get(d), 4) if tyres else None,
            "stints": [{**s, "lap_s": _num(s["lap_s"], 3), "pace": _num(s["pace"], 3)} for s in runs.get(d, [])],
            "visits": [{"lap": int(v.lap), "kind": v.kind, "under": v.under, "tyre_on": v.tyre_on if isinstance(v.tyre_on, str) else None, "pit_s": _num(v.pit_s, 1)} for v in mine.itertuples()],
            "places": [] if laps is None else [None if pd.isna(p) else int(p) for p in laps["pos"]],
            "gaps": [] if laps is None else [_num(g, 2) for g in laps["gap"]],
        })
    return {
        "race_id": race_id, "season": summary["season"], "round": summary["round"], "name": where[0], "date": str(where[1])[:10], "circuit_id": where[2], "circuit_name": where[3],
        "laps": summary["laps"], "has_laps": race.total > 0, "wet": bool(summary["wet"]), "track_temp": _num(summary["track_temp"], 0),
        "margin_s": _num(summary["margin_s"], 3), "lead_changes": _num(summary["lead_changes"]), "passes": _num(summary["passes"]),
        "not_classified": summary["not_classified"], "stops_per_car": _num(summary["stops_per_car"], 2), "pit_lane_s": _num(summary["pit_lane_s"], 1),
        "season_usual": dict(zip(("margin_s", "lead_changes", "passes", "not_classified", "stops_per_car"), (_num(u, 2) for u in usual))),
        "story": told.lines, "spans": spans, "cars": out_cars,
        "tyres": _tyre_report(told), "strategies": strategies(cars, runs), "phases": phases(race, spans, stops, swaps, paced) if race.total else [],
        "undercuts": [{"lap": int(f.lap), "chaser": f.chaser, "target": f.target, "kind": f.kind, "worked": bool(f.worked), "answer_lap": int(f.answer_lap)} for f in fights.itertuples()],
        "penalties": _penalties(con, str(where[1])[:10], {r["code"]: d for d, r in race.results.iterrows()}),
        "timing_faults": faults,
    }
