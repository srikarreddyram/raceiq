/**
 * The race plan: the page the project exists for (race_plan/).
 *
 * One driver, one race. It reads top to bottom the way the question is asked:
 * what do we do (the strip), what does that get us, when exactly do we stop,
 * and then everything behind the answer. Any input can be changed to ask
 * "what if".
 *
 * Honest by construction: a starting tyre inside simulation noise is called a
 * tie, a venue with no history says so, and the expected finish is the
 * validated number, not the simulation's own credit for its plan.
 */

import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import type { PlannedStop, RacePlan } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { ErrorState, Field, Fig, Figures, How, Masthead, Section, Skeleton, Tyre } from "../../design/primitives";
import { accentVars, teamAccent } from "../../design/theme";
import { C } from "../../design/tokens";
import { capital, compoundPlural, count, fullName, longDate, pct, planWords } from "../../lib/names";
import { LongRunsSection } from "../components/LongRuns";
import { DriverSelect, SeasonStrip } from "../components/SeasonStrip";
import { StrategyBar } from "../components/StrategyBar";
import { TrackOutline } from "../components/TrackOutline";
import { WetPlanSection } from "../components/WetPlan";
import { useWeekend } from "../WeekendContext";

function when(date: string): string {
  const days = Math.round((new Date(date).setHours(0, 0, 0, 0) - new Date().setHours(0, 0, 0, 0)) / 86_400_000);
  return days === 0 ? "Race day." : days === 1 ? "Tomorrow." : `In ${days} days.`;
}

/** "One stop: mediums, then hards from lap 25." */
function headline(p: RacePlan): string {
  const [first, ...rest] = p.compound_sequence;
  if (!rest.length) return `No stop: ${compoundPlural(first)} to the flag.`;
  const steps = rest.map((c, i) => `${compoundPlural(c)} ${i === 0 ? "from lap" : "from"} ${p.stops[i].nominal_lap}`);
  return `${capital(count(rest.length))} stop${rest.length > 1 ? "s" : ""}: ${compoundPlural(first)}, then ${steps.join(", then ")}.`;
}

function Strip({ plan: p, who }: { plan: RacePlan; who: ReactNode }) {
  const stints = p.compound_sequence.map((compound, i) => ({
    compound,
    from: i === 0 ? 0 : p.stops[i - 1].nominal_lap,
    to: i < p.stops.length ? p.stops[i].nominal_lap : p.total_laps,
  }));
  const holds = p.stops.filter((s) => s.wait?.has_window).map((s) => ({ from: s.wait!.open_lap, to: s.wait!.pull_the_plug_lap }));
  return (
    <div className="strip on-dark">
      <p className="who">{who}</p>
      <h2>{headline(p)}</h2>
      <StrategyBar
        totalLaps={p.total_laps}
        stints={stints}
        holds={holds}
        windows={p.stops.map((s) => ({
          from: s.window_open,
          to: s.window_close,
          label: `Pit window, laps ${s.window_open} to ${s.window_close}`,
        }))}
      />
      {holds.length > 0 && (
        <p style={{ fontSize: 14, color: "#b9b9c4", marginTop: 12, display: "flex", alignItems: "center", gap: 9 }}>
          <span aria-hidden style={{ width: 22, height: 5, background: "#ffb800" }} />
          Laps where it's worth waiting for a safety car
        </p>
      )}
    </div>
  );
}

function StopCall({ stop, only }: { stop: PlannedStop; only: boolean }) {
  const w = stop.wait;
  return (
    <div style={{ display: "flex", gap: 14 }}>
      <Tyre compound={stop.compound} size={38} />
      <div>
        <h3>
          {only ? "The stop" : `Stop ${stop.stop_number}`}: {compoundPlural(stop.compound)} on lap {stop.nominal_lap}
        </h3>
        <p style={{ color: C.ink2, marginTop: 2, maxWidth: "58ch" }}>
          Any lap from {stop.window_open} to {stop.window_close} works.{" "}
          {w?.has_window ? (
            <>
              If you reach lap {w.open_lap} without a safety car, hold on for one until lap {w.pull_the_plug_lap}, then pit anyway. Stopping
              under one saves about {w.caution_saving_seconds.toFixed(0)} seconds; the chance on any given lap is{" "}
              {pct(w.per_lap_caution_probability)}.
            </>
          ) : (
            <>Don't wait for a safety car. {w?.reason ? `${capital(w.reason.replace(/\s*—\s*/g, ", "))}.`.replace(/\.\.$/, ".") : ""}</>
          )}
        </p>
      </div>
    </div>
  );
}

/** Why this tyre, and what teams do here. The simulation's own preference isn't evidence on its own. */
function startNote(p: RacePlan): string {
  const chosen = compoundPlural(p.starting_compound);
  const usual = p.usual_start_compound;
  const share = p.usual_start_share != null ? `${Math.round(p.usual_start_share * 100)}%` : "most";
  const agrees = usual === p.starting_compound;
  if (!p.compound_choice_is_decisive) {
    return p.start_tyre_basis !== "simulation"
      ? `Too close to call in the simulation, so the plan follows the usual start here: ${share} of cars go on ${chosen}.`
      : "Too close to call in the simulation. The pit window matters more than this choice.";
  }
  if (!usual) return `The simulation prefers ${chosen}. There's no race here to compare that with.`;
  if (agrees) return `The simulation prefers ${chosen}, and so do teams: ${share} of cars here start on them.`;
  return `The simulation prefers ${chosen}, but teams usually don't: ${share} of cars here start on ${compoundPlural(usual)}. It can't model an undercut, so it leans towards stopping late. Treat this as a prompt, not a call.`;
}

function StartingTyre({ plan: p }: { plan: RacePlan }) {
  return (
    <Section title="Which tyre to start on">
      <table className="t">
        <thead>
          <tr>
            <th>Start on</th>
            <th className="l">Then</th>
            <th>Finish</th>
            <th>Points</th>
          </tr>
        </thead>
        <tbody>
          {p.starting_options.map((o) => (
            <tr key={o.starting_compound} className={o.starting_compound === p.starting_compound ? "on" : undefined}>
              <td>
                <span className="named">
                  <Tyre compound={o.starting_compound} size={24} />
                  {capital(o.starting_compound.toLowerCase())}
                </span>
              </td>
              <td className="l wrap">{planWords(o.plan)}</td>
              <td>P{o.expected_finish.toFixed(1)}</td>
              <td>{o.expected_points.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note" style={{ marginTop: 12 }}>
        {startNote(p)}
      </p>
    </Section>
  );
}

function Conditions({ plan: p }: { plan: RacePlan }) {
  const c = p.conditions;
  const delta = c.circuit_baseline_track_temp != null ? Math.round(c.track_temp - c.circuit_baseline_track_temp) : null;
  const source = {
    measured: "Measured on race day",
    forecast: "Forecast from Open-Meteo",
    typical: "Typical for this circuit",
    override: "Set by you",
  }[c.source];
  const overtaking = c.historical_overtaking_rate;
  const rows: [string, ReactNode, ReactNode][] = [
    ["Track", `${c.track_temp.toFixed(0)} °C`, delta == null ? "" : delta === 0 ? "as usual here" : `${Math.abs(delta)} ${delta > 0 ? "above" : "below"} usual`],
    ["Air", `${c.air_temp.toFixed(0)} °C`, ""],
    ["Weather", c.rain_expected ? "Rain" : "Dry", c.rain_probability != null ? `${Math.round(c.rain_probability * 100)}% chance of rain` : ""],
    ["Safety car", c.historical_sc_rate == null ? "No history" : pct(c.historical_sc_rate), c.historical_sc_rate == null ? "" : "of past races here"],
    [
      "Overtaking",
      overtaking == null ? "No history" : overtaking < 0.12 ? "Hard" : overtaking > 0.25 ? "Easy" : "Average",
      "",
    ],
    ["A pit stop costs", `${c.pit_loss_seconds.toFixed(1)} s`, ""],
  ];
  return (
    <Section title="Conditions" aside={<span className="sub">{source}</span>}>
      <table className="t">
        <tbody>
          {rows.map(([k, v, note]) => (
            <tr key={k}>
              <td>{k}</td>
              <td className="l" style={{ fontWeight: 700 }}>
                {v}
              </td>
              <td className="l wrap sub">{note}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {c.cold_start_circuit && (
        <p className="note" style={{ marginTop: 12 }}>
          This is a new venue. With no race here to learn from, safety cars, overtaking and track temperature use averages from the rest of the
          calendar.{!p.laps_known && ` The ${p.total_laps} laps are the calendar's typical distance too.`}
        </p>
      )}
    </Section>
  );
}

function Sets({ counts }: { counts: Record<string, number> }) {
  const sets = Object.entries(counts).flatMap(([compound, n]) => Array.from({ length: n }, (_, i) => <Tyre key={compound + i} compound={compound} size={32} />));
  return sets.length ? <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 8 }}>{sets}</div> : <p className="sub">None left</p>;
}

const SESSION_NAMES: Record<string, string> = { Q: "Qualifying", SQ: "Sprint qualifying", S: "Sprint" };

function TyreSets({ plan: p }: { plan: RacePlan }) {
  const t = p.tyres;
  const total = Object.values(t.allocation).reduce((a, b) => a + b, 0);
  const sessions = [...new Set(t.used_in_practice.map((s) => s.first_session))];
  return (
    <Section title={`How to spend the ${total} dry sets`}>
      <div className="cols-3">
        <div>
          <h3>Practice</h3>
          <Sets counts={t.practice_budget} />
        </div>
        <div>
          <h3>Save for qualifying</h3>
          <Sets counts={t.quali_reserved} />
        </div>
        <div>
          <h3>Save for the race</h3>
          <Sets counts={t.race_reserved} />
        </div>
      </div>
      {t.warnings.map((w) => (
        <p key={w} style={{ color: C.amber, fontWeight: 600, marginTop: 14 }}>
          Watch out: {w}
        </p>
      ))}
      {sessions.length > 0 && (
        <div style={{ marginTop: 26 }}>
          <h3>What this driver actually used before the race</h3>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "10px 36px", marginTop: 8 }}>
            {sessions.map((name) => (
              <div key={name} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span className="sub">{SESSION_NAMES[name] ?? name}</span>
                {t.used_in_practice
                  .filter((s) => s.first_session === name)
                  .map((s, i) => (
                    <span key={i} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                      <Tyre compound={s.compound} size={22} /> {s.laps_run}
                    </span>
                  ))}
              </div>
            ))}
          </div>
          <p className="note" style={{ marginTop: 6 }}>
            Laps run on each set.
          </p>
        </div>
      )}
    </Section>
  );
}

export function PlannerView() {
  const { raceId, driverId, race, drivers } = useWeekend();
  const [grid, setGrid] = useState<number | null>(null);
  const [trackTemp, setTrackTemp] = useState<number | null>(null);
  const [rain, setRain] = useState<boolean | null>(null);
  const reset = () => {
    setGrid(null);
    setTrackTemp(null);
    setRain(null);
  };
  // What-ifs belong to one race and driver.
  useEffect(reset, [raceId, driverId]);

  const plan = useAsync(
    () => api.racePlan(raceId, driverId, { grid, trackTemp, rain }),
    [raceId, driverId, grid, trackTemp, rain],
    Boolean(raceId && driverId),
  );
  // Keep the last plan on screen, dimmed, while a what-if on the same race and driver is worked out.
  const p = plan.data?.race_id === raceId && plan.data.driver_id === driverId ? plan.data : null;
  const driver = drivers.data?.find((d) => d.driver_id === driverId);
  const whatIf = grid != null || trackTemp != null || rain != null;
  const finish = p ? (p.typical_expected_finish ?? p.expected_finish) : 0;

  return (
    <div style={accentVars(teamAccent(p?.team_id ?? driver?.constructor_id ?? null))}>
      <SeasonStrip />
      <Masthead title={race?.name ?? " "} aside={<TrackOutline circuitId={race?.circuit_id} />}>
        {race && (
          <>
            {race.circuit_name}, {longDate(race.date)}
            {p ? `, ${p.total_laps} laps${p.laps_known ? "" : " (assumed)"}` : ""}.{race.has_results ? <> <Link to={`/pitwall/races/${race.race_id}`}>See how it went</Link>.</> : ` ${when(race.date)}`}
          </>
        )}
      </Masthead>

      <div className="controls">
        <Field label="Driver">
          <DriverSelect />
        </Field>
        <Field label="Starts from">
          <select className="ctl" value={grid ?? ""} onChange={(e) => setGrid(e.target.value ? Number(e.target.value) : null)}>
            <option value="">
              {race?.has_results ? (p?.actual_grid_position ? `P${p.actual_grid_position}, the real grid` : "The real grid") : p && grid == null ? `P${p.grid_position}, expected` : "Expected grid"}
            </option>
            {Array.from({ length: 22 }, (_, i) => i + 1).map((g) => (
              <option key={g} value={g}>
                What if P{g}?
              </option>
            ))}
          </select>
        </Field>
        <Field label="Track temperature, °C">
          <input
            className="ctl"
            type="number"
            min={10}
            max={70}
            style={{ width: 150 }}
            placeholder={p ? p.conditions.track_temp.toFixed(0) : ""}
            value={trackTemp ?? ""}
            onChange={(e) => setTrackTemp(e.target.value === "" ? null : Number(e.target.value))}
          />
        </Field>
        <Field label="Weather">
          <select className="ctl" value={rain == null ? "" : rain ? "rain" : "dry"} onChange={(e) => setRain(e.target.value === "" ? null : e.target.value === "rain")}>
            <option value="">{p && rain == null ? `${p.conditions.rain_expected ? "Rain" : "Dry"}, ${race?.has_results ? "as it was" : "as forecast"}` : race?.has_results ? "As it was" : "As forecast"}</option>
            <option value="dry">What if it's dry?</option>
            <option value="rain">What if it rains?</option>
          </select>
        </Field>
        {whatIf && (
          <button type="button" className="btn plain" onClick={reset}>
            Back to the real conditions
          </button>
        )}
      </div>

      {plan.error && <ErrorState message={plan.error} />}
      {!p && plan.loading && (
        <>
          <Skeleton heights={[290, 60]} />
          <p className="note" style={{ marginTop: 14 }}>
            Simulating every legal strategy from each starting tyre. This takes a few seconds.
          </p>
        </>
      )}

      {p && !plan.error && (
        <div className={plan.loading ? "busy" : undefined} style={{ marginTop: 22 }} aria-busy={plan.loading}>
          {p.wet_plan?.leads && <WetPlanSection plan={p.wet_plan} />}
          <Strip
            plan={p}
            who={
              plan.loading ? (
                "Simulating the change"
              ) : (
                <>
                  {p.wet_plan?.leads ? "If the track stays dry: " : ""}
                  {fullName(driver)} from P{p.grid_position}
                  {grid != null ? ", what if" : p.grid_is_expected ? ", expected before qualifying" : ""}
                </>
              )
            }
          />

          <div style={{ display: "flex", flexWrap: "wrap", gap: "20px 64px", alignItems: "flex-start", marginTop: 24 }}>
            <Figures>
              <Fig value={`P${finish.toFixed(1)}`} label="Expected finish" />
              <Fig value={pct(p.typical_win_probability ?? p.win_probability)} label="Win" />
              <Fig value={pct(p.typical_points_probability ?? p.points_probability)} label="Points finish" />
              <Fig value={(p.typical_expected_points ?? p.expected_points).toFixed(1)} label="Expected points" />
            </Figures>
            {p.typical_expected_finish != null && (
              <p className="note" style={{ flex: "1 1 360px", maxWidth: "62ch" }}>
                The simulation scores this exact plan at P{p.expected_finish.toFixed(1)}. Don't bank on the difference: in 2025, drivers who
                ran the recommended number of stops finished no better than those who didn't.
              </p>
            )}
          </div>

          <div className="cols-3" style={{ marginTop: 30, gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 420px), 1fr))" }}>
            {p.stops.map((s) => (
              <StopCall key={s.stop_number} stop={s} only={p.stops.length === 1} />
            ))}
          </div>

          {p.wet_plan && !p.wet_plan.leads && <WetPlanSection plan={p.wet_plan} />}

          <div className="split">
            <StartingTyre plan={p} />
            <Conditions plan={p} />
          </div>
        </div>
      )}
      {/* What-ifs don't change these, so they stay put while one is worked out. */}
      {p && !plan.error && (
        <div>
          <TyreSets plan={p} />
          <LongRunsSection raceId={raceId} driverId={driverId} />

          <How title="How the plan is made">
            <p>
              Each finalist strategy is run through {p.n_simulations.toLocaleString("en-GB")} simulated races, lap by lap, with traffic and track
              position. Every car's pace is its season form
              {p.qualifying_in_pace ? ", sharpened by this weekend's qualifying" : "; qualifying hasn't run yet"}. Differences between
              strategies come from tyre wear measured this season.
            </p>
            <p>
              Rivals pit the way real cars do here
              {p.rival_stops_source === "rule" ? ". With no race history at this circuit, they stop when their tyres run out." : `: ${p.rival_stops_source.replace(/\s*—\s*/g, ", ")}.`}
            </p>
            <p>{p.strategy_edge_note.replace(/\s*—\s*/g, ", ")}</p>
            <p>
              Track temperature moves the odds of a safety car but not the tyre plan. Across every season in the data, hotter races show no
              measurable change in tyre wear once Pirelli has chosen the compounds.
            </p>
            {p.is_future && <p>This race hasn't been run: the entry list, form and car profiles are as they stood after the latest round.</p>}
          </How>
        </div>
      )}
    </div>
  );
}
