/**
 * The season's rounds in a row, and the way to change race. It replaces a
 * dropdown of 23 long names: the calendar is short enough to show whole.
 */

import { useEffect, useRef } from "react";
import type { CalendarRound } from "../../api/types";
import { roundCode, shortDate } from "../../lib/names";
import { useWeekend } from "../WeekendContext";

const NONE: CalendarRound[] = [];

/** A round that has been raced. Past seasons are complete, even where a race's lap data was never published. */
export const isRun = (r: CalendarRound, season: number | null) => r.has_results || (season != null && r.season < season);

/** One season's rounds in a row. */
export function Rounds({ races, value, onChange, completedOnly = false }: { races: CalendarRound[]; value: string; onChange: (raceId: string) => void; completedOnly?: boolean }) {
  const strip = useRef<HTMLDivElement>(null);
  const { season } = useWeekend();

  // On a phone the strip scrolls; bring the chosen round into view without moving the page.
  useEffect(() => {
    const el = strip.current?.querySelector<HTMLElement>('[aria-current="true"]');
    if (el && strip.current) strip.current.scrollLeft = el.offsetLeft - strip.current.offsetLeft - strip.current.clientWidth / 2 + el.clientWidth / 2;
  }, [value, races]);

  return (
    <div className="season" ref={strip} role="group" aria-label="Choose a race" style={{ minHeight: 60 }}>
      {[...races]
        .sort((a, b) => a.round - b.round)
        .map((r) => (
          <button
            key={r.race_id}
            type="button"
            title={`Round ${r.round}: ${r.name}`}
            aria-label={`Round ${r.round}, ${r.name}, ${shortDate(r.date)}`}
            aria-current={r.race_id === value}
            disabled={completedOnly && !isRun(r, season)}
            onClick={() => onChange(r.race_id)}
          >
            <b>{roundCode(r)}</b>
            <span>{shortDate(r.date)}</span>
          </button>
        ))}
    </div>
  );
}

/** The current season, tied to the weekend the pit wall is working on. */
export function SeasonStrip({ completedOnly = false }: { completedOnly?: boolean }) {
  const { races, raceId, setRaceId } = useWeekend();
  return <Rounds races={races.data ?? NONE} value={raceId} onChange={setRaceId} completedOnly={completedOnly} />;
}

export function DriverSelect() {
  const { drivers, driverId, setDriverId } = useWeekend();
  return (
    <select className="ctl" value={driverId} onChange={(e) => setDriverId(e.target.value)} disabled={drivers.loading}>
      {drivers.loading && <option value="">Loading</option>}
      {[...(drivers.data ?? [])]
        .sort((a, b) => (a.family_name ?? a.driver_id).localeCompare(b.family_name ?? b.driver_id))
        .map((d) => (
          <option key={d.driver_id} value={d.driver_id}>
            {d.given_name} {d.family_name}
          </option>
        ))}
    </select>
  );
}
