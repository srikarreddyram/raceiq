# RaceIQ

**Formula 1 race strategy, planned and tested against real races.**

RaceIQ plans a driver's race weekend: which tyre sets to use in practice
and which to save, which compound to start on, when to pit, and how long
to hold out for a safety car before pitting anyway. It does this by
simulating the race lap by lap, thousands of times, with the whole field
on track, and it is checked against how real races actually finished.

It covers every race on the current calendar, including ones that haven't
happened yet (from the circuit's history, the weather forecast and the
expected grid), and updates through the weekend as practice and
qualifying come in.

---

## What's in it

The front page tells one race, Singapore 2026: the forecast RaceIQ saved the
night before, the race drawn lap by lap as you scroll, and what the forecast
got wrong. Behind it, the pit wall has eight pages:

| Page | What it answers |
|---|---|
| **Race plan** | The plan for one driver at one race, drawn as a tyre strategy: which compound to start on, the pit windows, whether to wait for a safety car at each stop, which tyre sets to save, and the expected finish. You can change the grid slot, track temperature or weather and see the plan change. When rain is likely it leads with a wet-race plan, built from what teams did in every wet race since 2018. The weekend's practice long runs are here too. Opens on the next race. |
| **During the race** | Pick a lap of a race already run: should this driver stop now or stay out, why, and what happens if you try something else. |
| **Past races** | A full report on any race since 2018: what decided it, how it unfolded, and every car's tyres. How each compound worked that day: how quick it was new, how fast it wore, how long it lasted, which plans were run and who looked after their set. Then the race lap by lap, where each driver won and lost places, race pace on equal tyres, every stint, any two drivers head to head, pit stops, undercuts and penalties. |
| **Stats** | Rank drivers, teams, circuits, seasons or single races on one of 31 stats, from win rate and passes made to pace against a teammate and undercuts that worked. Filter by season, circuit and weather. Averages and rates show how far they can be trusted, and anything resting on too few races is listed but not ranked. |
| **Circuits** | Track map, corners, and what each circuit means for strategy: pit-lane cost, safety-car odds, tyre wear. |
| **Cars** | Where each car makes its lap time (straight-line speed against race pace), what sets it apart, and how it treats its tyres. |
| **Drivers** | A driver's season: grid against finish race by race, and pace against their teammate in the dry and the wet. |
| **Track record** | The forecasts saved before a race, scored against the result, and how each model is doing on the 2026 season (races it never trained on). |

## How it works

```mermaid
flowchart LR
    A[FastF1, Jolpica/Ergast,<br/>OpenF1, Open-Meteo] --> B[Raw files]
    B --> C[Bronze → Silver → Gold<br/>DuckDB warehouse]
    C --> D[7 models<br/>MLflow registry]
    C --> E[Lap-by-lap<br/>Monte Carlo race]
    C --> I[Race history<br/>reports and stats] --> G
    D --> E
    E --> F[Race weekend planner<br/>in-race strategy engine]
    F --> G[FastAPI] --> H[React Pit Wall]
```

- **Data.** Every race since 2018: lap times, tyres, pit stops, weather,
  race control, results and qualifying, plus practice sessions for recent
  seasons. It lands as raw files, then gets cleaned and joined in three
  DuckDB layers (bronze, silver, gold). One cleaning example: the timing
  data starts a new "stint" whenever a car goes through the pit lane, even
  without a tyre change, so the silver layer counts a stop only when the
  tyres actually change.
- **Models** (LightGBM and a PyTorch LSTM, tracked in MLflow): lap time,
  tyre degradation, pit stop, safety car, win probability, final position,
  and a lap-time sequence model.
- **The race simulation.** Every car advances one lap at a time. A car
  close behind another loses time in its dirty air and only gets past if
  it's quick enough, by a margin that depends on how hard the circuit is
  to pass at. Pit stops, safety cars (which make a stop cheaper) and
  retirements happen during the race. Each car's pace comes from its
  season form and its qualifying gap, and mid-race from what it has shown
  so far. Rivals pit the way real cars have at that circuit. Tyre wear is
  measured per season and scaled to how hard each circuit is on tyres.
- **Race history.** Every place a car won or lost gets one cause: lap 1, a
  pass, a pit stop, a red flag, a retirement, or a decision after the flag.
  The causes add up to the real result for every car in every race with lap
  data. Race pace compares cars on the same lap of the same race and allows
  for tyre compound and age. Tyre wear comes from the same comparison, one
  race at a time, with a range on every figure.
- **Regulation eras matter.** 2018–21, 2022–25 and 2026 onwards are
  different sports for tyres, reliability and overtaking. Stop patterns,
  form and car profiles are taken from the right era, and concepts that
  don't exist in an era (DRS in 2026) are left out rather than set to zero.

## How accurate is it?

Everything is checked against real finishing positions, on races the
models were not trained on.

**Before the race**: every car simulated from its real grid slot,
compared with where it really finished.

| Season | Simulation | "Everyone finishes where they start" |
|---|---|---|
| 2025 (10 races) | 2.15 places out | 2.75 |
| 2026 (22 races, new regulations) | 2.16 places out | 2.90 |

**During the race**: every car from 40% distance, on the strategy it
really used, in races without rain or a red flag.

| Season | Simulation | "Everyone finishes where they are now" |
|---|---|---|
| 2025 (8 races) | 1.70 places out | 2.27 |
| 2026 (17 races) | 1.64 places out | 2.00 |

Counting the wet and red-flagged races as well, 2026 is 1.80 against 2.07.
In 7 of those 22 races the running order was the better guess, by the most
at Monza, Monaco and Las Vegas.

**Saved before the race.** One forecast so far was written down before the
start and scored afterwards: Singapore 2026. It had the first three in the
right order and was 1.4 places out on average, against 1.9 for the grid. It
also gave rain a 65% chance on a day that stayed dry, and had the right
starting tyre for 2 of 18 finishers. One race proves very little.

**Race pace on equal tyres**, the figure behind Past races and the pace
stats, can be checked against qualifying, which it never sees. Its order of
the cars agrees better than plain lap times do (rank correlation 0.79
against 0.74), in every season since 2018. It also says a little more about
the next race (0.67 against 0.63).

**How the tyres worked in a past race** is checked by splitting the field in
two and measuring each half without the other. The two answers agree within
their 95% ranges 95% of the time. Weighing a race's tyre wear against the
cost of a stop gives the field's usual number of stops in 74% of dry races;
always saying one would be right in 55%.

**What it doesn't do well, measured the same way:**

- The planner's pit laps are about as close to the laps real cars stop on
  as "pit when cars usually pit here" is (about 7 laps off either way).
- It picks the stop count a driver really ran 50–60% of the time, and it
  leans towards one-stops (about 1.2 a car against 1.6). Real results side
  with it more than with the teams: in races with both, one-stoppers
  finished 2.0 places better than expected relative to two-stoppers
  (some two-stops are forced by damage, so that overstates it).
- It's poor at naming the starting tyre: right for 14% of cars over the last
  six races of 2026. It can't price an undercut, so it leans towards
  starting on hards and stopping late. The Race plan page shows what teams
  usually start on there, and says when the simulation disagrees.
- It doesn't know race-specific tyre rules, like Qatar 2025's 25-lap
  limit, so it can plan a one-stop the rules didn't allow.
- Rain: wet-weather tyres were only ever used in races forecast at 90%
  or more around the start (8 of the 9 such races since 2024, and none of
  the other 57), so the wet plan leads only from 90%.
- The simulation credits its recommended plan with about 1.6 places over a
  typical strategy, but drivers who really ran that plan's stop count
  finished no better (0.03 ± 0.33 places). So the Race plan page leads
  with the finish on a typical strategy and says so.
- A red flag hands everyone a free tyre change no forecast can see. In
  2026's four red-flagged races the in-race forecast was 2.7 places out on
  average, against 2.5 for the running order.
- For about 1 lap in 130 the timing feed never recorded the tyres (Miami
  2025's opening stint is the longest gap). There's no in-race call there,
  and the page says why.
- In a past race, the pace gap between two new compounds is hard to see:
  four in five can't be told from zero, and the report says so. Tyre wear
  isn't measured in wet races, where the track changes from lap to lap.
- Past races are only as detailed as the data. Italy 2018 has a result but
  no lap times. Penalties during the race are on file for 2025, 2026, 19
  of 2023's 22 races and 5 of 2024's 24, and none before. The reason for a
  retirement is only given up to 2022.
  Passes are counted once a lap at the line, so a place won and lost again
  within a lap doesn't show, and race pace can't tell a slow car from one
  stuck in traffic. Leclerc's laps at Sepang 2026 contradict the official
  result, and that report says so.
- Wet races aren't simulated. Only about twenty since 2018 ran mostly on
  wet-weather tyres, too few to fit a wet race the way the dry one is
  fitted, and an hourly forecast can't say which laps will be wet. The
  wet plan is a set of measured calls instead, with the number of races
  behind each.

Each of these checks is a script you can run (see [Checking it](#checking-it)).
The reasoning, and the things tried and switched off, are written up next
to the code they apply to.

---

## Running it

### You need

- [uv](https://docs.astral.sh/uv/) and Python 3.11 (3.10 or newer)
- Node.js 20+ and npm
- About 10 GB of disk, mostly FastF1's response cache

### 1. Install

```bash
git clone https://github.com/srikarreddyram/raceiq.git
cd raceiq
uv sync
(cd frontend && npm install)
```

Every setting has a working default. To change one, copy `.env.example`
to `.env` and edit it.

### 2. Get the data

```bash
# Every race. Resumable; just run it again. See the note below on which
# seasons can still be fetched.
uv run python -m ingestion.backfill --start-season 2018

# Add practice and qualifying for recent seasons (used for tyre-set advice):
uv run python -m ingestion.backfill --start-season 2025 --sessions FP1,FP2,FP3,Q,R

# The current calendar, including races not yet run, then build the warehouse:
uv run python -m ingestion.ergast.ingest --season 2026
uv run python -m ingestion.refresh_weekend --rebuild-only
```

**Which seasons you can fetch.** Since October 2026, Formula 1's timing
archive, which FastF1 reads, needs an F1TV login. RaceIQ doesn't use one.
From 2023 on it falls back to [OpenF1](https://openf1.org), which has the
same timing for free, and rebuilds the same tables from it
([how, and how closely they match](ingestion/openf1/session_tables.py)).
For 2018–22 only FastF1's public mirror is left, and it has gaps, so a new
install will be missing some of those races. If you already have the data,
keep `data/raw/` and `.fastf1_cache/`: they can't all be downloaded again.

Optional, for the Circuit page's track maps (these need telemetry from
FastF1, so the same limits apply):

```bash
uv run python -c "from track_maps.reconstruction.fetch import fetch_all; fetch_all()"
uv run python -m track_maps.run
```

### 3. Train the models

```bash
uv run python -m retraining.run
```

This rebuilds the gold layer, trains all seven models, runs the test
suite against them, and promotes them only if every test passes.

### 4. Start the app

```bash
scripts/dev.sh
```

This starts the API and the frontend together and prints the address to
open (normally http://localhost:5173/pitwall). If port 8000 or 5173 is
taken it uses the next free one, and points the frontend at the right API
so the two always find each other. Ctrl-C stops both.

### During a race weekend

```bash
scripts/refresh_weekend.sh
```

This fetches whatever the current weekend has produced so far (practice,
qualifying, the race), catches up any earlier round that was missed, and
rebuilds the warehouse. Run it after qualifying and the planner switches
from the expected grid to the real one, and the planner's predictions for
the race are recorded so they can be scored afterwards. Restart `scripts/dev.sh`
afterwards; the API keeps plans in memory.

A plan from the command line:

```bash
uv run python -m race_plan.plan --race-id 2026_16 --driver norris
```

---

## Checking it

```bash
uv run pytest                                          # the test suite

uv run python -m race_plan.grid_sensitivity            # pre-race accuracy
uv run python -m race_plan.grid_sensitivity --pit-windows    # pit laps against real stops
uv run python -m race_plan.grid_sensitivity --strategy-edge  # is the plan's credit real? (slow)
uv run python -m strategy_engine.validate_in_race      # in-race accuracy
uv run python -m strategy_engine.validate_in_race --season 2026 --rounds 1-15
uv run python -m strategy_engine.validate_in_race --oracle-rivals  # ceiling: rivals' real stops known
uv run python -m monitoring.run                        # input drift and live model accuracy
uv run python -m ingestion.openf1.session_tables compare 2026  # OpenF1's races against FastF1's, lap by lap

# The live test: write the planner's predictions down before a race, score them after.
uv run python -m race_plan.prediction_log record 2026_17    # done automatically by refresh_weekend once qualifying is in
uv run python -m race_plan.prediction_log score 2026_17
uv run python -m race_plan.prediction_log season 2026
```

## Project layout

```
ingestion/         fetch from FastF1, Jolpica/Ergast, OpenF1, Open-Meteo; backfill; weekend refresh
pipelines/         bronze → silver → gold, in DuckDB
models/            the seven models, trained and registered in MLflow
strategy_engine/   the lap-by-lap race simulation, strategy search, scoring, in-race engine
race_plan/         the race weekend planner: pace, field, unrun races, tyre sets, safety-car windows
race_history/      past races: place-by-place accounting, race pace, stops, reports, the stats
car_profiles/      per-team speed and tyre characteristics
driver_profiles/   per-driver profiles
track_maps/        circuit maps and geometry
monitoring/        drift and live accuracy
retraining/        retrain → test → promote
serving/api/       FastAPI
frontend/          React + TypeScript (Vite)
scripts/           dev.sh, refresh_weekend.sh
tests/             pytest
docs/              product requirements and UI design notes
```

## Data sources

- [FastF1](https://github.com/theOehrly/Fast-F1): lap timing, tyres, telemetry, race control (through Singapore 2026)
- [Jolpica-F1](https://github.com/jolpica/jolpica-f1), the community successor to the Ergast API: results, qualifying, calendar
- [OpenF1](https://openf1.org): speed traps, and lap timing and tyres for sessions FastF1 can't reach
- [Open-Meteo](https://open-meteo.com): historical weather and race-day forecasts

RaceIQ is an independent project. It isn't affiliated with or endorsed by
Formula 1, the FIA or any team.

## License

[MIT](LICENSE). The data sources above have their own terms; this license
covers RaceIQ's code, not their data.
