/**
 * The pit wall, organised around the race weekend: the plan first, then the
 * in-race call on the same race, then the races already run and the stats
 * across them, the circuit, cars, drivers and the models' own record.
 */

import { useEffect, useRef } from "react";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Logo } from "../design/Logo";
import { ErrorState } from "../design/primitives";
import { CarView } from "./views/CarView";
import { CircuitView } from "./views/CircuitView";
import { DriverView } from "./views/DriverView";
import { HistoryView } from "./views/HistoryView";
import { ModelPerformanceView } from "./views/ModelPerformanceView";
import { PlannerView } from "./views/PlannerView";
import { RaceView } from "./views/RaceView";
import { StatsView } from "./views/StatsView";
import { WeekendProvider, useWeekend } from "./WeekendContext";

const NAV = [
  { to: "/pitwall/weekend", label: "Race plan" },
  { to: "/pitwall/strategy", label: "During the race" },
  { to: "/pitwall/races", label: "Past races" },
  { to: "/pitwall/stats", label: "Stats" },
  { to: "/pitwall/circuit", label: "Circuits" },
  { to: "/pitwall/car", label: "Cars" },
  { to: "/pitwall/driver", label: "Drivers" },
  { to: "/pitwall/models", label: "Track record" },
];

export function PitWall() {
  // On a phone the nav scrolls sideways; keep the page you're on in view.
  const nav = useRef<HTMLElement>(null);
  const { pathname } = useLocation();
  useEffect(() => {
    const here = nav.current?.querySelector<HTMLElement>(".active");
    if (nav.current && here) nav.current.scrollLeft = here.offsetLeft - nav.current.offsetLeft - 40;
  }, [pathname]);

  return (
    <WeekendProvider>
      <header className="topbar">
        <div className="topbar-in">
          <NavLink to="/" className="home">
            <Logo height={22} onDark />
          </NavLink>
          <nav aria-label="Pit wall" ref={nav}>
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to}>
                {n.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="page">
        <Pages />
      </main>
    </WeekendProvider>
  );
}

function Pages() {
  // Every page needs the season's calendar, so if that didn't load there is one thing to say, once.
  const { standings, races, drivers } = useWeekend();
  const failed = [standings, races, drivers].find((s) => s.error);
  if (failed) {
    return (
      <div style={{ paddingTop: 36 }}>
        <ErrorState message={failed.error!} />
        <button type="button" className="btn" onClick={failed.reload}>
          Try again
        </button>
      </div>
    );
  }
  return (
    <Routes>
      <Route index element={<Navigate to="/pitwall/weekend" replace />} />
      <Route path="weekend" element={<PlannerView />} />
      <Route path="strategy" element={<RaceView />} />
      <Route path="races/:raceId?" element={<HistoryView />} />
      <Route path="stats" element={<StatsView />} />
      <Route path="circuit" element={<CircuitView />} />
      <Route path="car" element={<CarView />} />
      <Route path="driver" element={<DriverView />} />
      <Route path="models" element={<ModelPerformanceView />} />
      {/* Old addresses from before the merges. */}
      <Route path="race" element={<Navigate to="/pitwall/strategy" replace />} />
      <Route path="simulation" element={<Navigate to="/pitwall/strategy" replace />} />
      <Route path="car-profile" element={<Navigate to="/pitwall/car" replace />} />
      <Route path="tyre" element={<Navigate to="/pitwall/car#tyres" replace />} />
      <Route path="*" element={<Navigate to="/pitwall/weekend" replace />} />
    </Routes>
  );
}
