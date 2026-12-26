/**
 * A race already run, taken apart: what decided it, every car's tyres, the
 * race lap by lap, and where each place was won or lost. Any season since
 * 2018, from the address: /pitwall/races/2021_22.
 */

import { useState, type ReactNode } from "react";
import { Navigate, useNavigate, useParams } from "react-router-dom";
import { api } from "../../api/client";
import type { Cause, RaceReport, ReportCar } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, How, Masthead, Section, Skeleton, Tabs } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { teamAccent } from "../../design/theme";
import { compoundPlural, lapTime, longDate, ordinal, signed, teamName } from "../../lib/names";
import { FieldTyres, TyreKey } from "../components/FieldTyres";
import { HeadToHead } from "../components/HeadToHead";
import { RaceLines, type LineMode } from "../components/RaceLines";
import { RacePhases } from "../components/RacePhases";
import { Plans, StintTable, TyreCare, TyresWorked } from "../components/RaceTyres";
import { RangeDots } from "../components/RangeDots";
import { isRun, Rounds } from "../components/SeasonStrip";
import { TrackOutline } from "../components/TrackOutline";
import { useWeekend } from "../WeekendContext";

const FIRST_SEASON = 2018;
const MOST_PICKS = 4;

export function HistoryView() {
  const { raceId } = useParams();
  const { races } = useWeekend();
  if (!raceId) {
    const last = [...(races.data ?? [])].filter((r) => r.has_results).sort((a, b) => b.round - a.round)[0];
    if (!races.data) return <Skeleton heights={[60, 90, 320]} />;
    return <Navigate to={last ? `/pitwall/races/${last.race_id}` : "/pitwall/races/2025_24"} replace />;
  }
  return <Report raceId={raceId} />;
}

function Report({ raceId }: { raceId: string }) {
  const go = useNavigate();
  const { season: current } = useWeekend();
  const season = Number(raceId.split("_")[0]);
  const calendar = useAsync(() => api.calendar(season), [season]);
  const report = useAsync(() => api.raceReport(raceId), [raceId]);
  const open = (id: string) => go(`/pitwall/races/${id}`);

  const changeSeason = async (to: number) => {
    // Stay at the same circuit where the other season went there too, otherwise open its last race.
    const rounds = (await api.calendar(to)).filter((r) => isRun(r, current));
    const same = rounds.find((r) => r.circuit_id === report.data?.circuit_id);
    const next = same ?? rounds[rounds.length - 1];
    if (next) open(next.race_id);
  };
  const seasons = Array.from({ length: (current ?? season) - FIRST_SEASON + 1 }, (_, i) => (current ?? season) - i);
  const r = report.data;
  const stale = report.loading && r != null;

  return (
    <>
      <Rounds races={calendar.data ?? []} value={raceId} onChange={open} completedOnly />
      <Masthead
        title={
          r ? (
            <>
              {r.name} <span className="sub" style={{ fontWeight: "inherit" }}>{r.season}</span>
            </>
          ) : (
            " "
          )
        }
        aside={<TrackOutline circuitId={r?.circuit_id} />}
      >
        {r && (
          <>
            {r.circuit_name}, {longDate(r.date)}, {r.laps} laps{r.wet ? ", in the wet" : ""}.
          </>
        )}
      </Masthead>
      <div className="controls">
        <Field label="Season">
          <select className="ctl" value={season} onChange={(e) => void changeSeason(Number(e.target.value))}>
            {seasons.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </Field>
      </div>
      {report.error && <ErrorState message={report.error} />}
      {!r && report.loading && <Skeleton heights={[220, 480, 420]} />}
      {r && !report.error && (
        <div className={stale ? "busy" : undefined} aria-busy={stale}>
          <Body key={r.race_id} r={r} />
        </div>
      )}
    </>
  );
}

const JUMPS = [
  ["phases", "How it unfolded"],
  ["tyres", "Tyres"],
  ["laps", "Lap by lap"],
  ["result", "Result"],
  ["places", "Places"],
  ["pace", "Pace"],
  ["stints", "Stints"],
  ["pits", "Pit stops"],
] as const;

function Body({ r }: { r: RaceReport }) {
  const [picks, setPicks] = useState(() => r.cars.filter((c) => c.places.length > 0).slice(0, 3).map((c) => c.driver_id));
  const [mode, setMode] = useState<LineMode>("places");
  const toggle = (id: string) => setPicks((now) => (now.includes(id) ? now.filter((p) => p !== id) : [...now, id].slice(-MOST_PICKS)));
  const faulty = r.cars.filter((c) => r.timing_faults.includes(c.driver_id));

  return (
    <>
      {r.has_laps && (
        <nav className="jump" aria-label="On this page">
          {JUMPS.map(([id, label]) => (
            <a key={id} href={`#${id}`}>
              {label}
            </a>
          ))}
        </nav>
      )}
      <Decided r={r} />

      {r.has_laps ? (
        <>
          <div className="strip" style={{ marginTop: 52 }}>
            <p className="who">Every car's tyres, in finishing order</p>
            <h2>{winningTyres(r)}</h2>
            <div style={{ marginTop: 20 }}>
              <Sized>{(w) => <FieldTyres W={w} cars={r.cars.filter((c) => c.started)} spans={r.spans} laps={r.laps} />}</Sized>
            </div>
            <TyreKey cars={r.cars} />
          </div>

          <RacePhases r={r} />
          <TyresWorked r={r} />
          <Plans r={r} />

          <Section
            id="laps"
            title="Lap by lap"
            aside={
              <Tabs
                label="What to plot"
                value={mode}
                onChange={setMode}
                options={[
                  { value: "places", label: "Places" },
                  { value: "gap", label: "Gap to the leader" },
                ]}
              />
            }
          >
            <Picks cars={r.cars.filter((c) => c.places.length > 0)} picks={picks} onPick={toggle} />
            <Sized>{(w) => <RaceLines W={w} cars={r.cars.filter((c) => c.started)} laps={r.laps} spans={r.spans} mode={mode} picks={picks} onPick={toggle} />}</Sized>
            <LinesKey r={r} />
            {faulty.length > 0 && (
              <p className="note" style={{ marginTop: 10 }}>
                {faulty.map((c) => c.surname).join(" and ")}: the lap data has a different finishing place from the official result, by more than a
                penalty could explain. The result is right and the line isn't, somewhere before the end.
              </p>
            )}
          </Section>
        </>
      ) : (
        <Empty>There is no lap data for this race, only the result.</Empty>
      )}

      <Result r={r} />
      {r.has_laps && (
        <>
          <Places r={r} />
          <div className="split" style={{ alignItems: "start" }}>
            <Pace r={r} picks={picks} />
            <TyreCare r={r} picks={picks} />
          </div>
          <StintTable r={r} />
          <HeadToHead report={r} />
          <div className="split" style={{ alignItems: "start" }}>
            <Stops r={r} />
            <div style={{ minWidth: 0 }}>
              <Fights r={r} />
              <Stewards r={r} />
            </div>
          </div>
        </>
      )}
    </>
  );
}

/** "Verstappen won on softs, then mediums from lap 33", or "then another set" when the compound didn't change. */
function winningTyres(r: RaceReport): string {
  const c = r.cars[0];
  if (c.stints.length > 4) return `${c.surname} won on ${c.stints.length} sets of tyres.`;
  const known = c.stints.filter((s) => s.compound);
  if (!known.length) return `${c.surname} won.`;
  const told = known.map((s, i) => {
    if (!i) return compoundPlural(s.compound!);
    return `${s.compound === known[i - 1].compound ? "another set" : compoundPlural(s.compound!)} from ${i === 1 ? "lap " : ""}${s.from}`;
  });
  return `${c.surname} won on ${told.join(", then ")}.`;
}

function Decided({ r }: { r: RaceReport }) {
  const u = r.season_usual;
  const rows: [string, number | null, number | null, (v: number) => string][] = [
    ["Winning margin", r.margin_s, u.margin_s, (v) => `${v.toFixed(1)} s`],
    ["Lead changes", r.lead_changes, u.lead_changes, (v) => String(Math.round(v))],
    ["Passes on track", r.passes, u.passes, (v) => String(Math.round(v))],
    ["Stops per finisher", r.stops_per_car, u.stops_per_car, (v) => v.toFixed(1)],
    ["Didn't finish", r.not_classified, u.not_classified, (v) => String(Math.round(v))],
  ];
  return (
    <div className="split wide-left" style={{ alignItems: "start" }}>
      <Section title="What decided it">
        <dl className="told">
          {r.story.map((s, i) => (
            <div key={i}>
              <dt>{s.title}</dt>
              <dd>{s.text}</dd>
            </div>
          ))}
        </dl>
      </Section>
      <Section title="The race in numbers">
        <table className="t">
          <thead>
            <tr>
              <th />
              <th>This race</th>
              <th>Usual in {r.season}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, v, usual, show]) => (
              <tr key={label}>
                <td>{label}</td>
                <td style={{ fontWeight: 700 }}>{v == null ? "–" : show(v)}</td>
                <td className="sub">{usual == null ? "–" : show(usual)}</td>
              </tr>
            ))}
            {r.track_temp != null && (
              <tr>
                <td>Track temperature</td>
                <td style={{ fontWeight: 700 }}>{r.track_temp.toFixed(0)} °C</td>
                <td />
              </tr>
            )}
          </tbody>
        </table>
        <How title="How these are counted">
          <p>
            A lead change is a different leader at the line, pit stops included. A pass is one car taking another's place at racing speed under green
            flags, after lap 1. Both are counted once a lap at the line, so a place won and lost again within a lap doesn't show.
          </p>
        </How>
      </Section>
    </div>
  );
}

function Picks({ cars, picks, onPick }: { cars: ReportCar[]; picks: string[]; onPick: (id: string) => void }) {
  return (
    <div className="picks" role="group" aria-label={`Drivers to highlight, up to ${MOST_PICKS}`}>
      {cars.map((c) => {
        const on = picks.includes(c.driver_id);
        return (
          <button key={c.driver_id} type="button" aria-pressed={on} title={c.name} onClick={() => onPick(c.driver_id)} style={on ? { borderBottomColor: teamAccent(c.team_id) } : undefined}>
            {c.code}
          </button>
        );
      })}
    </div>
  );
}

function LinesKey({ r }: { r: RaceReport }) {
  const kinds = new Set(r.spans.map((s) => s.kind));
  return (
    <div className="key" style={{ marginTop: 8 }}>
      <span>
        <i style={{ background: "#fff", border: "2.5px solid #15151e" }} />
        Pit stop
      </span>
      {(kinds.has("sc") || kinds.has("vsc")) && (
        <span>
          <i style={{ background: "#FFF1C2", borderRadius: 0, width: 16, height: 14 }} />
          {kinds.has("sc") ? (kinds.has("vsc") ? "Safety car or virtual safety car" : "Safety car") : "Virtual safety car"}
        </span>
      )}
      {kinds.has("red") && (
        <span>
          <i style={{ background: "#F9CFCD", borderRadius: 0, width: 16, height: 14 }} />
          Red flag
        </span>
      )}
      <span className="sub">Along the bottom: lap</span>
    </div>
  );
}

const placeOf = (c: ReportCar) => (c.classified ? String(c.position) : "–");
function gapOf(c: ReportCar, i: number): ReactNode {
  if (!c.classified) return <span className="sub">{c.status === "Retired" ? `Out, lap ${c.laps + 1}` : c.status}</span>;
  if (i === 0) return "Winner";
  if (c.laps_down > 0) return `${c.laps_down} lap${c.laps_down > 1 ? "s" : ""} down`;
  return c.gap_s == null ? "–" : `+${c.gap_s.toFixed(3)}`;
}

function Result({ r }: { r: RaceReport }) {
  const best = Math.min(...r.cars.map((c) => c.best_lap ?? Infinity));
  return (
    <Section id="result" title="Result">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th style={{ width: 34 }} />
              <th className="l">Driver</th>
              <th>Grid</th>
              <th>Gap</th>
              {r.has_laps && (
                <>
                  <th>Stops</th>
                  <th>Laps led</th>
                  <th>Best lap</th>
                </>
              )}
              <th>Points</th>
            </tr>
          </thead>
          <tbody>
            {r.cars.map((c, i) => (
              <tr key={c.driver_id}>
                <td style={{ fontWeight: 700 }}>{placeOf(c)}</td>
                <td className="l">
                  {c.name} <span className="sub not-phone-inline">{teamName(c.team_id)}</span>
                </td>
                <td>{c.grid === 0 ? "Pit lane" : c.grid}</td>
                <td>{gapOf(c, i)}</td>
                {r.has_laps && (
                  <>
                    <td>{c.started ? c.stops : "–"}</td>
                    <td className={c.laps_led ? undefined : "sub"}>{c.laps_led || "–"}</td>
                    <td style={c.best_lap === best ? { fontWeight: 700 } : undefined}>{lapTime(c.best_lap)}</td>
                  </>
                )}
                <td className={c.points ? undefined : "sub"}>{c.points || "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {r.has_laps && (
        <p className="note" style={{ marginTop: 12 }}>
          The quickest lap of the race is in bold. Tyre changes under a red flag aren't counted as stops.
        </p>
      )}
    </Section>
  );
}

const CAUSES: { key: Cause; label: string }[] = [
  { key: "start", label: "Lap 1" },
  { key: "on_track", label: "On track" },
  { key: "stops", label: "At the stops" },
  { key: "red_flag", label: "Red flag" },
  { key: "retired", label: "Retirements" },
  { key: "penalties", label: "After the flag" },
];

function Places({ r }: { r: RaceReport }) {
  const cars = r.cars.filter((c) => c.classified && c.gains);
  // A column nobody has a number in is noise.
  const shown = CAUSES.filter(({ key }) => cars.some((c) => c.gains![key] !== 0));
  const cell = (v: number) => <span style={v === 0 ? undefined : { fontWeight: v > 0 ? 700 : 400 }} className={v === 0 ? "sub" : undefined}>{v === 0 ? "0" : signed(v, 0)}</span>;
  return (
    <Section id="places" title="Where the places came from" lede="Every place won or lost between the grid and the result has one cause, so each row adds up.">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Driver</th>
              <th>Grid to finish</th>
              <th>Net</th>
              {shown.map((c) => (
                <th key={c.key}>{c.label}</th>
              ))}
              <th>Passes made</th>
              <th>Passed by</th>
            </tr>
          </thead>
          <tbody>
            {cars.map((c) => {
              const net = Object.values(c.gains!).reduce((a, b) => a + b, 0);
              return (
                <tr key={c.driver_id}>
                  <td>{c.name}</td>
                  <td className="sub">
                    {c.grid === 0 ? "Pit lane" : ordinal(c.grid)} to {ordinal(c.position)}
                  </td>
                  <td>{cell(net)}</td>
                  {shown.map(({ key }) => (
                    <td key={key}>{cell(c.gains![key])}</td>
                  ))}
                  <td>{c.passes}</td>
                  <td>{c.passed}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <How>
        <p>
          The order is compared at the end of each lap, one pair of cars at a time. If either car was dropping out, the swap goes to retirements; if
          either was on its way in or out of the pits, to the stops; and otherwise to the track. After the flag means the official result differs
          from the order at the line, nearly always through time penalties and disqualifications.
        </p>
        <p>
          On track is places won minus places lost, and includes picking up a place when someone spins. Passes made leaves those out, so the two
          don't have to match.
        </p>
      </How>
    </Section>
  );
}

function Pace({ r, picks }: { r: RaceReport; picks: string[] }) {
  const rows = r.cars
    .filter((c) => c.pace != null && c.pace_se != null)
    .sort((a, b) => a.pace! - b.pace!)
    .map((car, i) => {
      const reach = 1.96 * car.pace_se!;
      return { car, value: car.pace!, reach, text: i === 0 ? "Quickest" : `+${car.pace!.toFixed(2)}`, title: `${car.name}: ${car.pace!.toFixed(2)} s a lap behind the quickest, give or take ${reach.toFixed(2)}, from ${car.pace_laps} laps` };
    });
  return (
    <Section id="pace" title="Race pace on equal tyres" lede="How much slower each car was than the quickest, once tyres, fuel and timing are taken out.">
      {rows.length ? <Sized>{(w) => <RangeDots W={w} rows={rows} picks={picks} unit="s a lap" label="Race pace on equal tyres for each car, quickest first" />}</Sized> : <Empty>Too few green laps to measure anyone's pace.</Empty>}
      <How>
        <p>
          Each green-flag racing lap is compared with the laps others set on the same lap of the race, allowing for the compound and how old it was.
          Laps in and out of the pits, lap 1 and laps more than 7% off a car's own pace are left out. The line is the 95% range: where two overlap,
          don't read much into the order.
        </p>
        <p>
          Checked against qualifying, which it never sees, it puts the cars in a closer order than plain lap times do in every season since 2018
          (rank correlation 0.79 against 0.74). It can't tell a slow car from one stuck in traffic all race.
        </p>
      </How>
    </Section>
  );
}

const UNDER = { green: "", sc: "Safety car", vsc: "VSC", red: "Red flag" } as const;

function Stops({ r }: { r: RaceReport }) {
  const [all, setAll] = useState(false);
  const stops = r.cars
    .flatMap((c) => c.visits.filter((v) => v.kind === "tyres" && v.pit_s != null).map((v) => ({ c, v })))
    .sort((a, b) => a.v.pit_s! - b.v.pit_s!);
  const shown = all ? stops : stops.slice(0, 10);
  return (
    <Section
      id="pits"
      title="Quickest through the pits"
      aside={
        stops.length > 10 && (
          <button type="button" className="link" onClick={() => setAll(!all)}>
            {all ? "Show ten" : `Show all ${stops.length}`}
          </button>
        )
      }
    >
      {stops.length === 0 ? (
        <Empty>Nobody changed tyres while the race was running.</Empty>
      ) : (
        <div className="t-wrap">
          <table className="t">
            <thead>
              <tr>
                <th>Driver</th>
                <th>Lap</th>
                <th className="l">Onto</th>
                <th>Pit lane</th>
                <th className="l">Under</th>
              </tr>
            </thead>
            <tbody>
              {shown.map(({ c, v }) => (
                <tr key={`${c.driver_id}${v.lap}`}>
                  <td>{c.surname}</td>
                  <td>{v.lap}</td>
                  <td className="l">{v.tyre_on ? compoundPlural(v.tyre_on) : "–"}</td>
                  <td>{v.pit_s!.toFixed(1)} s</td>
                  <td className="l sub">{UNDER[v.under]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="note" style={{ marginTop: 12 }}>
        Time from the pit entry line to the exit line{r.pit_lane_s ? `. The usual stop here took ${r.pit_lane_s.toFixed(1)} s` : ""}. The time
        standing still isn't in the data, and a penalty served at a stop is included.
      </p>
    </Section>
  );
}

function Fights({ r }: { r: RaceReport }) {
  const name = (id: string) => r.cars.find((c) => c.driver_id === id)?.surname ?? id;
  // Overcuts are only worth a line when they came off: the car behind staying behind isn't news.
  const rows = r.undercuts.filter((f) => f.kind === "undercut" || f.worked);
  return (
    <Section title="Undercuts and overcuts">
      {rows.length === 0 ? (
        <Empty>No one tried to take a place by stopping first or last from within three seconds.</Empty>
      ) : (
        <div className="t-wrap">
          <table className="t">
            <thead>
              <tr>
                <th>Lap</th>
                <th className="l">Driver</th>
                <th className="l">Against</th>
                <th className="l">What happened</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((f, i) => (
                <tr key={i}>
                  <td>{f.lap}</td>
                  <td className="l" style={{ fontWeight: f.worked ? 700 : 400 }}>
                    {name(f.chaser)}
                  </td>
                  <td className="l">{name(f.target)}</td>
                  <td className="l wrap">{f.kind === "overcut" ? "Stayed out longer and came out ahead" : f.worked ? "Stopped first and came out ahead" : "Stopped first, stayed behind"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  );
}

function Stewards({ r }: { r: RaceReport }) {
  if (!r.penalties?.length) return null;
  const name = (id: string) => r.cars.find((c) => c.driver_id === id)?.surname ?? id;
  return (
    <Section title="Penalties during the race">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Lap</th>
              <th className="l">Driver</th>
              <th className="l">Penalty</th>
              <th className="l">For</th>
            </tr>
          </thead>
          <tbody>
            {r.penalties.map((p, i) => (
              <tr key={i}>
                <td>{p.lap ?? "–"}</td>
                <td className="l">{name(p.driver_id)}</td>
                <td className="l">{p.penalty}</td>
                <td className="l wrap">{p.reason ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
