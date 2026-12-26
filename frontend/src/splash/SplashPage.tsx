/**
 * The front page. It explains RaceIQ with one real race instead of claims:
 * the forecast saved the night before the 2026 Singapore Grand Prix, then the
 * race itself drawn lap by lap as you scroll, then what the forecast missed.
 *
 * Singapore is a finished race, so its data is a file rather than an API
 * call: the forecast comes from data/predictions/2026_17 (the last one saved
 * before the start) and the laps from the warehouse. That also means this
 * page works with no API running.
 */

import { Link } from "react-router-dom";
import { Logo } from "../design/Logo";
import { Outline } from "../pitwall/components/TrackOutline";
import { LapChart, type StoryCar } from "./LapChart";
import singapore from "./singapore.json";
import { useStoryScroll } from "./useStoryScroll";

const CARS = singapore.cars as StoryCar[];
const TOP_THREE = ["max_verstappen", "leclerc", "antonelli"];

/** Each step, how far the race has run by the time it's being read, and whose lines it's about. */
const STEPS: { title: string; body: string; lap: number; follow: string[] }[] = [
  {
    title: "Saturday night",
    body:
      "Qualifying in Singapore is over. RaceIQ runs Sunday's race 1,000 times for each car and saves the result: Verstappen first with a 38% chance of winning, then Leclerc on 27% and Antonelli on 22%. Each car is worked out on its own, so the chances add up to more than 100%. It was saved at 20:28 UTC and hasn't been changed.",
    lap: -1,
    follow: TOP_THREE,
  },
  {
    title: "Lap 24",
    body:
      "The first four hold their grid places for 17 laps. Hamilton is the first of them to stop, on lap 18. Antonelli follows on lap 23 and Leclerc on lap 24. Verstappen stays out.",
    lap: 25.5,
    follow: [...TOP_THREE, "hamilton"],
  },
  {
    title: "Lap 39",
    body:
      "A virtual safety car slows everyone down, so a pit stop costs less time than usual. Leclerc, Antonelli and Russell come in for softs. Verstappen changed tyres on lap 32 and still leads.",
    lap: 41.5,
    follow: [...TOP_THREE, "russell"],
  },
  {
    title: "The flag",
    body:
      "Verstappen, Leclerc, Antonelli: the three it named, in the order it named them. Across the 18 finishers the forecast was out by 1.4 places on average. Copying Saturday's grid would have been out by 1.9.",
    lap: singapore.totalLaps,
    follow: TOP_THREE,
  },
  {
    title: "What it got wrong",
    body:
      "It gave rain a 65% chance and put a wet-weather plan first. The race stayed dry, and it now takes 90% to do that. It had 17 of the 22 cars starting on hards, and none did. It had Russell fifth from sixth on the grid. Russell started 19th and finished ninth.",
    lap: singapore.totalLaps,
    follow: ["russell"],
  },
];

/** Holds the figure still while a step is being read and moves it in between. */
const eased = (t: number) => t * t * (3 - 2 * t);

/** Average places out over 2026 rounds 2 to 23, from strategy_engine/validate_in_race.py. */
const SEASON = [
  { when: "Before the start", ours: 2.16, other: 2.9, against: "Copying the grid" },
  { when: "During the race", ours: 1.8, other: 2.07, against: "Holding the running order" },
];

const PAGES = [
  { to: "/pitwall/weekend", name: "Race plan", what: "Tyres, pit windows and the odds for any driver at any race." },
  { to: "/pitwall/strategy", name: "During the race", what: "Pick a lap and see whether to stop now or stay out." },
  { to: "/pitwall/races", name: "Past races", what: "What decided any Grand Prix since 2018, lap by lap." },
  { to: "/pitwall/stats", name: "Stats", what: "Rank drivers, teams and circuits across all of them." },
  { to: "/pitwall/circuit", name: "Circuits", what: "Pit-lane cost, safety-car odds, tyre wear and the corners." },
  { to: "/pitwall/car", name: "Cars", what: "Where each car gains and loses time, and how it treats its tyres." },
  { to: "/pitwall/driver", name: "Drivers", what: "Pace against team-mates, starts, and form in the wet." },
  { to: "/pitwall/models", name: "Track record", what: "What the forecasts got right and wrong." },
];

export function SplashPage() {
  const { figure, items, at } = useStoryScroll(STEPS.length);
  const i = Math.min(Math.floor(at), STEPS.length - 2);
  const lap = STEPS[i].lap + (STEPS[i + 1].lap - STEPS[i].lap) * eased(at - i);
  const reading = Math.round(at);

  return (
    <>
      <header className="topbar">
        <div className="topbar-in" style={{ justifyContent: "space-between" }}>
          <Link to="/" className="home">
            <Logo height={22} onDark />
          </Link>
          <nav>
            <Link to="/pitwall">Open the race planner</Link>
          </nav>
        </div>
      </header>

      <main className="page">
        <div className="hero">
          <div>
            <h1>When to pit, and on which tyres</h1>
            <p>
              RaceIQ runs a Grand Prix a couple of thousand times from practice pace, the grid and the weather forecast, then gives
              each car a plan. This is how one of its forecasts went.
            </p>
            <Link to="/pitwall" className="btn">
              Open the race planner
            </Link>
          </div>
          <figure>
            <Outline data={singapore.track} width={460} height={290} />
            <figcaption>Marina Bay, Singapore</figcaption>
          </figure>
        </div>

        <section className="sec" aria-label="Singapore Grand Prix 2026">
          <div className="story">
            <div className="story-fig" ref={figure}>
              <LapChart cars={CARS} totalLaps={singapore.totalLaps} vsc={singapore.vsc} lap={lap} follow={STEPS[reading].follow} />
            </div>
            <div className="story-steps">
              {STEPS.map((s, n) => (
                <article key={s.title} ref={(el) => void (items.current[n] = el)} data-reading={n === reading}>
                  {n === 0 && <p className="sub">Singapore Grand Prix, 11 October 2026</p>}
                  <h2>{s.title}</h2>
                  <p>{s.body}</p>
                </article>
              ))}
            </div>
          </div>
          <details className="how">
            <summary>All 22 cars as a table</summary>
            <div className="t-wrap" style={{ maxWidth: 640, padding: "8px 0 0" }}>
              <table className="t">
                <thead>
                  <tr>
                    <th>Driver</th>
                    <th>Forecast</th>
                    <th>Started</th>
                    <th>Finished</th>
                    <th>Stopped on lap</th>
                  </tr>
                </thead>
                <tbody>
                  {CARS.map((c) => (
                    <tr key={c.id}>
                      <td>{c.name}</td>
                      <td>{c.forecast}</td>
                      <td>{c.grid}</td>
                      <td>{c.finish ?? "Retired"}</td>
                      <td>{c.stops.join(", ") || "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>

        <div className="split">
          <section className="sec">
            <div className="sec-h">
              <h2>The rest of 2026</h2>
            </div>
            <p className="lede">
              Singapore is the only race with a forecast saved beforehand. The others are replays, using models that were never
              trained on a 2026 race. Over rounds 2 to 23 this is how many places out they were, on average.
            </p>
            <div className="sec-b">
              {SEASON.map((s) => (
                <div key={s.when} className="versus">
                  <h3>{s.when}</h3>
                  {[
                    { label: "RaceIQ", v: s.ours, on: true },
                    { label: s.against, v: s.other, on: false },
                  ].map((b) => (
                    <div key={b.label} className="versus-row">
                      <span>{b.label}</span>
                      <div>
                        <i style={{ width: `${(b.v / 3.3) * 100}%`, background: b.on ? "var(--ink)" : "var(--edge)" }} />
                        <b>{b.v.toFixed(1)}</b>
                      </div>
                    </div>
                  ))}
                </div>
              ))}
              <p className="note">During the race it did worse than the running order in 7 of the 22, by the most at Monza, Monaco and Las Vegas.</p>
            </div>
          </section>

          <section className="sec">
            <div className="sec-h">
              <h2>What's inside</h2>
            </div>
            <ul className="pages">
              {PAGES.map((p) => (
                <li key={p.to}>
                  <Link to={p.to}>
                    <b>{p.name}</b>
                    <span>{p.what}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        </div>
      </main>
    </>
  );
}
