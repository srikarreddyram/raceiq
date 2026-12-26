/**
 * During the race: from any lap of a race that's been run, when should this
 * car stop next?
 *
 * There's no live timing feed, so "the race" is a real lap that happened, and
 * the lap slider moves through it. The page gives the engine's call on the
 * race strip, then why, then a place to try a different call through the
 * same simulation.
 */

import { useEffect, useMemo, useState } from "react";
import { NavLink } from "react-router-dom";
import { api } from "../../api/client";
import type { PitPlan, SimulationOutcome, StrategyRecommendation } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, Fig, Figures, How, Masthead, Section, Skeleton } from "../../design/primitives";
import { accentVars, teamAccent } from "../../design/theme";
import { C } from "../../design/tokens";
import { capital, compoundPlural, fullName, pct, planWords, signed, surname } from "../../lib/names";
import { FinishDistribution } from "../components/FinishDistribution";
import { DriverSelect, SeasonStrip } from "../components/SeasonStrip";
import { StrategyBar, type Stint } from "../components/StrategyBar";
import { useWeekend } from "../WeekendContext";

const COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"];
const SIMULATIONS = 2000;

/** "Stay out, then hards on lap 39." */
function call(rec: StrategyRecommendation): string {
  const plan = rec.recommended_strategy.pit_plan;
  if (!plan.length) return "Stay out to the flag.";
  const [[lap, compound], ...later] = plan;
  const then = later.length ? `, then ${later.map(([l, c]) => `${compoundPlural(c)} on ${l}`).join(", ")}` : "";
  return lap <= rec.current_lap + 1 ? `Pit now for ${compoundPlural(compound)}${then}.` : `Stay out, then ${compoundPlural(compound)} on lap ${lap}${then}.`;
}

function stintsFrom(rec: StrategyRecommendation, plan: PitPlan): Stint[] {
  const total = rec.current_lap + rec.laps_remaining;
  const start = Math.max(0, rec.current_lap - rec.now.tyre_age);
  const stints: Stint[] = start > 0 ? [{ compound: null, from: 0, to: start }] : [];
  let from = start;
  let compound = rec.now.compound;
  for (const [lap, next] of plan) {
    stints.push({ compound, from, to: lap });
    from = lap;
    compound = next;
  }
  stints.push({ compound, from, to: total });
  return stints;
}

/** Build any plan and run it through the simulation the engine used, from the same lap. */
function YourCall({ rec, raceId }: { rec: StrategyRecommendation; raceId: string }) {
  const last = rec.current_lap + rec.laps_remaining;
  const [plan, setPlan] = useState<PitPlan>([[Math.min(rec.current_lap + 10, last - 1), "HARD"]]);
  const [result, setResult] = useState<SimulationOutcome | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const change = (next: PitPlan) => {
    setPlan(next);
    setResult(null);
  };

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(await api.simulate({ race_id: raceId, lap_number: rec.current_lap, driver_id: rec.driver_id, pit_plan: plan, n_simulations: SIMULATIONS }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setResult(null);
    } finally {
      setRunning(false);
    }
  };

  const pick = rec.recommended_strategy;
  const diff = result ? result.expected_points - pick.expected_points : 0;
  return (
    <Section title="Try your own call">
      {plan.map(([lap, compound], i) => (
        <div key={i} className="controls" style={{ marginBottom: 12 }}>
          <Field label={plan.length > 1 ? `Stop ${i + 1}, lap` : "Stop on lap"}>
            <input
              className="ctl"
              type="number"
              min={rec.current_lap + 1}
              max={last - 1}
              value={lap}
              style={{ width: 96 }}
              onChange={(e) => change(plan.map((s, j) => (j === i ? [Number(e.target.value), compound] : s)))}
            />
          </Field>
          <Field label="For">
            <select className="ctl" value={compound} onChange={(e) => change(plan.map((s, j) => (j === i ? [lap, e.target.value] : s)))}>
              {COMPOUNDS.map((c) => (
                <option key={c} value={c}>
                  {capital(compoundPlural(c))}
                </option>
              ))}
            </select>
          </Field>
          <button type="button" className="link" style={{ height: 38 }} onClick={() => change(plan.filter((_, j) => j !== i))}>
            Remove
          </button>
        </div>
      ))}
      {plan.length === 0 && <p style={{ marginBottom: 12 }}>No stops: run to the flag on the tyres it's on.</p>}
      <div style={{ display: "flex", gap: 18, alignItems: "center", flexWrap: "wrap" }}>
        <button type="button" className="btn" onClick={run} disabled={running}>
          {running ? "Simulating" : "Simulate it"}
        </button>
        <button
          type="button"
          className="link"
          onClick={() => change([...plan, [Math.min((plan[plan.length - 1]?.[0] ?? rec.current_lap) + 12, last - 1), "HARD"]])}
        >
          Add a stop
        </button>
      </div>
      {error && <ErrorState message={error} />}
      {result && (
        <div style={{ marginTop: 22 }}>
          <p style={{ fontSize: 18, fontWeight: 700, marginBottom: 12 }}>
            {Math.abs(diff) < 0.15
              ? "Level with the engine's pick."
              : diff > 0
                ? `${diff.toFixed(1)} points better than the engine's pick.`
                : `${Math.abs(diff).toFixed(1)} points worse than the engine's pick.`}
          </p>
          <table className="t">
            <thead>
              <tr>
                <th />
                <th>Finish</th>
                <th>Win</th>
                <th>Podium</th>
                <th>Points</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["Yours", result],
                ["Engine's pick", pick],
              ].map(([name, o]) => {
                const r = o as SimulationOutcome;
                return (
                  <tr key={name as string}>
                    <td>{name as string}</td>
                    <td>P{r.expected_finish.toFixed(1)}</td>
                    <td>{pct(r.win_probability)}</td>
                    <td>{pct(r.podium_probability)}</td>
                    <td>{r.expected_points.toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  );
}

function Alternatives({ rec }: { rec: StrategyRecommendation }) {
  const top = rec.recommended_strategy;
  const rows = [top, ...rec.alternatives];
  return (
    <Section title="The next best options">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Call</th>
              <th>Finish</th>
              <th>Spread</th>
              <th>Win</th>
              <th>Podium</th>
              <th>Points</th>
              <th>Against the pick</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s, i) => (
              <tr key={s.action} className={i === 0 ? "on" : undefined}>
                <td>{capital(planWords(s.action))}</td>
                <td>P{s.expected_finish.toFixed(1)}</td>
                <td>±{Math.sqrt(s.risk_score).toFixed(1)}</td>
                <td>{pct(s.win_probability)}</td>
                <td>{pct(s.podium_probability)}</td>
                <td>{s.expected_points.toFixed(1)}</td>
                <td className={i === 0 ? undefined : "sub"}>{i === 0 ? "The pick" : signed(s.expected_points - top.expected_points, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 12 }}>
        Best of {rec.n_candidates_evaluated} strategies tried. Spread is how far the finishing place moves between simulated races. The
        points move by about 0.1 when the same race is simulated again, so a gap smaller than that means nothing.
      </p>
    </Section>
  );
}

/** The API's two "can't call this lap" answers, said the way a person would. */
function explain(error: string, name: string, lap: number): string {
  if (error.startsWith("No data for")) return `${name} wasn't running on lap ${lap}. Try an earlier lap.`;
  if (error.startsWith("No tyre data for")) return `The timing feed didn't record ${name}'s tyres on lap ${lap}, so there's no call to make. Try another lap or driver.`;
  return error;
}

export function RaceView() {
  const { raceId, driverId, lap, setLap, race, drivers } = useWeekend();
  const upcoming = race != null && !race.has_results;
  // The slider moves freely; the engine is asked once it settles.
  const [draft, setDraft] = useState(lap);
  useEffect(() => {
    const t = setTimeout(() => setLap(draft), 350);
    return () => clearTimeout(t);
  }, [draft, setLap]);

  const recommendation = useAsync(
    () => api.optimalStrategy({ race_id: raceId, lap_number: lap, driver_id: driverId, n_simulations: SIMULATIONS }),
    [raceId, lap, driverId],
    Boolean(raceId && driverId && race && !upcoming),
  );
  // Which race a recommendation belongs to isn't in the payload, so remember what was asked.
  const [answered, setAnswered] = useState("");
  useEffect(() => {
    if (recommendation.data) setAnswered(`${raceId}|${recommendation.data.driver_id}`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recommendation.data]);
  const rec = recommendation.data && answered === `${raceId}|${driverId}` ? recommendation.data : null;

  const top = rec?.recommended_strategy;
  const total = rec ? rec.current_lap + rec.laps_remaining : null;
  const [distance, setDistance] = useState(60);
  useEffect(() => {
    if (total) setDistance(total);
  }, [total]);
  const driver = drivers.data?.find((d) => d.driver_id === driverId);
  const stints = useMemo(() => (rec ? stintsFrom(rec, rec.recommended_strategy.pit_plan) : []), [rec]);

  return (
    <div style={accentVars(teamAccent(rec?.team_id ?? driver?.constructor_id ?? null))}>
      <SeasonStrip completedOnly />
      <Masthead title={race?.name ?? " "}>
        {upcoming ? "This race hasn't been run yet." : "Pick a lap of the race as it was run, and the engine says when to stop next."}
      </Masthead>

      {upcoming ? (
        <>
          <Empty>In-race calls replay a real lap, so there's nothing to call until the race has happened. Until then, plan it.</Empty>
          <NavLink to="/pitwall/weekend" className="btn">
            Go to the race plan
          </NavLink>
        </>
      ) : (
        <>
          <div className="controls">
            <Field label="Driver">
              <DriverSelect />
            </Field>
            <div style={{ flex: "1 1 340px" }}>
              <label className="field" htmlFor="lap">
                <span>
                  After lap <b style={{ fontSize: 17, color: C.ink }}>{draft}</b> of {distance}
                </span>
              </label>
              <input id="lap" className="lap" type="range" min={2} max={distance - 1} value={Math.min(draft, distance - 1)} onChange={(e) => setDraft(Number(e.target.value))} />
            </div>
          </div>

          {recommendation.error && <ErrorState message={explain(recommendation.error, surname(driverId, drivers.data), lap)} />}
          {!rec && recommendation.loading && <Skeleton heights={[250, 60, 260]} />}

          {rec && top && !recommendation.error && (
            <div className={recommendation.loading ? "busy" : undefined} style={{ marginTop: 22 }} aria-busy={recommendation.loading}>
              <div className="strip on-dark">
                <p className="who">
                  {recommendation.loading ? (
                    `Simulating from lap ${lap}`
                  ) : (
                    <>
                      {fullName(driver)}, P{rec.now.position} on {rec.now.tyre_age}-lap-old {compoundPlural(rec.now.compound)}
                      {rec.now.gap_ahead != null && rec.now.driver_ahead ? `, ${rec.now.gap_ahead.toFixed(1)} s behind ${surname(rec.now.driver_ahead, drivers.data)}` : ""}
                    </>
                  )}
                </p>
                <h2>{call(rec)}</h2>
                <StrategyBar totalLaps={rec.current_lap + rec.laps_remaining} stints={stints} now={rec.current_lap} />
              </div>

              <div style={{ marginTop: 24 }}>
                <Figures>
                  <Fig value={`P${top.expected_finish.toFixed(1)}`} label="Expected finish" />
                  <Fig value={pct(top.win_probability)} label="Win" />
                  <Fig value={pct(top.podium_probability)} label="Podium" />
                  <Fig value={pct(top.points_probability)} label="Points finish" />
                  <Fig value={top.expected_points.toFixed(1)} label="Expected points" />
                </Figures>
              </div>

              <div className="split">
                <Section title="Why">
                  <ul style={{ display: "grid", gap: 10, maxWidth: "62ch" }}>
                    {rec.reasoning.map((line) => (
                      <li key={line} style={line.includes("disagrees") ? { fontWeight: 600, color: C.red } : undefined}>
                        {line}
                      </li>
                    ))}
                  </ul>
                  <How title="What the disagreements mean">
                    <p>
                      Two models trained separately from the simulation also judge this lap: one gives a win chance (here{" "}
                      {pct(rec.win_probability_model_estimate)}), the other a finishing place (P{rec.expected_finish_model_estimate.toFixed(1)}).
                      When they're far from the simulation, one of them is wrong, and it's worth knowing that before acting.
                    </p>
                  </How>
                </Section>
                <Section title="Where it finishes">
                  <FinishDistribution distribution={top.finish_distribution} />
                </Section>
              </div>
              <Alternatives rec={rec} />
              <div className="split">
                <YourCall key={`${raceId}${driverId}${rec.current_lap}`} rec={rec} raceId={raceId} />
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
