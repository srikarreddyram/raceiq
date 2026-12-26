/**
 * Drivers: a season, measured against the one fair yardstick there is, the
 * teammate in the same car.
 *
 * The pace number is the gap to the teammate on laps both ran clean. It's the
 * only comparison that holds the car constant, and so the only one that
 * carries across three sets of regulations.
 *
 * Average finish counts classified finishes only. The results feed gives a
 * lap-3 retirement P22, which would turn a broken car into a slow driver.
 */

import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import type { DriverProfile, DriverRaceResult } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, Fig, Figures, How, KeyItem, Masthead, Section, Skeleton } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { accentVars, teamAccent } from "../../design/theme";
import { C, svgText } from "../../design/tokens";
import { raceShort, roundOf, signed, surname, teamName } from "../../lib/names";
import { AXIS_LINE, AXIS_TICK, GRID_STROKE, TOOLTIP_STYLE, everyNth, niceAxis } from "../components/chartStyle";
import { SeasonSelect } from "../components/TeamPicker";

const gap = (v: number | null | undefined) => (v == null ? "–" : `${signed(v, 3)} s`);
const place = (v: number | null | undefined) => (v == null ? "–" : `P${v}`);
/** "2022-25" and "2026+" as the API writes eras, for people. */
const eraWords = (era: string) => (era.endsWith("+") ? `${era.slice(0, -1)} rules` : `${era.replace("-", "–")} rules`);

/** Grid to finish, every race: an open dot where they started, a solid one where they ended up. */
function RaceStrip({ W, races, driverNames }: { W: number; races: DriverRaceResult[]; driverNames: (id: string | null) => string }) {
  const [hover, setHover] = useState<number | null>(null);
  const small = W < 640;
  const H = small ? 270 : 330;
  const pad = { l: small ? 34 : 40, r: small ? 2 : 8, t: 14, b: 46 };
  const step = (W - pad.l - pad.r) / races.length;
  const dot = Math.min(6, step * 0.38);
  const maxPos = Math.max(20, ...races.map((r) => Math.max(r.grid ?? 0, r.classified ? (r.position ?? 0) : 0)));
  const x = (i: number) => pad.l + (i + 0.5) * step;
  const y = (p: number) => pad.t + ((p - 1) / (maxPos - 1)) * (H - pad.t - pad.b);
  const h = hover != null ? races[hover] : null;

  return (
    <div style={{ position: "relative" }}>
      <div>
        <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label="Grid and finishing position in every race">
          {[1, 5, 10, 15, 20]
            .filter((p) => p <= maxPos)
            .map((p) => (
              <g key={p}>
                <line x1={pad.l} x2={W - pad.r} y1={y(p)} y2={y(p)} stroke={GRID_STROKE} />
                <text x={0} y={y(p) + 5} fill={C.ink3} style={svgText(14)}>
                  P{p}
                </text>
              </g>
            ))}
          {races.map((r, i) => {
            const cx = x(i);
            const out = !r.classified || r.position == null;
            const gained = !out && r.grid != null && r.position! < r.grid;
            return (
              <g key={r.race_id} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                <rect x={cx - step / 2} y={0} width={step} height={H} fill={hover === i ? C.wash : "transparent"} />
                {!out && r.grid != null && <line x1={cx} x2={cx} y1={y(r.grid)} y2={y(r.position!)} stroke={gained ? "var(--rq-accent)" : C.mark} strokeWidth={small ? 3 : 4} />}
                {r.grid != null && <circle cx={cx} cy={y(r.grid)} r={dot} fill={C.paper} stroke={C.ink3} strokeWidth={2} />}
                {!out && <circle cx={cx} cy={y(r.position!)} r={dot + (small ? 1 : 2)} fill={C.ink} stroke={C.paper} strokeWidth={2} />}
                {out && (
                  <text x={cx} y={H - pad.b + 14} textAnchor="middle" fill={C.red} style={svgText(14, 700)}>
                    {small ? "×" : "Out"}
                  </text>
                )}
                {(step > 24 || i % 3 === 0) && (
                  <text x={cx} y={H - 8} textAnchor="middle" fill={C.ink3} style={svgText(small ? 13 : 14)}>
                    {r.race_id.split("_")[1]}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      {h && hover != null && (
        <div className="tip" style={{ position: "absolute", top: 0, pointerEvents: "none", ...(hover > races.length / 2 ? { left: 48 } : { right: 8 }) }}>
          <b>{h.race_name}</b>
          {place(h.grid)} to {h.classified ? place(h.position) : `out (${(h.status ?? "retired").toLowerCase()})`}
          <br />
          {driverNames(h.teammate_id)}: {place(h.teammate_position)}
          {h.teammate_gap_s != null && `, pace gap ${gap(h.teammate_gap_s)}`}
        </div>
      )}
      <div className="key" style={{ marginTop: 10 }}>
        <span>
          <i style={{ border: `2px solid ${C.ink3}`, width: 12, height: 12 }} /> Grid
        </span>
        <KeyItem colour={C.ink}>Finish</KeyItem>
        <KeyItem colour="var(--rq-accent)" shape="line">
          Places gained
        </KeyItem>
        <KeyItem colour={C.mark} shape="line">
          Places lost
        </KeyItem>
        {small && races.some((r) => !r.classified) && (
          <span>
            <b style={{ color: C.red }}>×</b> Not classified
          </span>
        )}
        <span className="sub">Along the bottom: round</span>
      </div>
    </div>
  );
}

function TeammateGaps({ races, driverNames }: { races: DriverRaceResult[]; driverNames: (id: string | null) => string }) {
  const data = races
    .filter((r) => r.teammate_gap_s != null)
    .map((r) => ({ race: roundOf(r.race_id), gap: r.teammate_gap_s!, laps: r.teammate_gap_laps, teammate: r.teammate_id, name: r.race_name }));
  if (!data.length) return <Empty>No laps this season that both drivers ran clean.</Empty>;
  const axis = niceAxis(Math.min(0, ...data.map((d) => d.gap)), Math.max(0, ...data.map((d) => d.gap)), 5);
  return (
    <ResponsiveContainer width="100%" height={270}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={GRID_STROKE} vertical={false} />
        <XAxis dataKey="race" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} interval={everyNth(data.length, 9)} />
        <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={46} domain={axis.domain} ticks={axis.ticks} tickFormatter={(v: number) => signed(v, axis.digits)} />
        <ReferenceLine y={0} stroke={C.ink} />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          cursor={{ fill: C.wash }}
          labelFormatter={(_, payload) => payload?.[0]?.payload?.name ?? ""}
          formatter={(v, _n, item) => [`${gap(Number(v))} over ${item?.payload?.laps} laps`, `Against ${driverNames(item?.payload?.teammate)}`]}
        />
        <Bar dataKey="gap" isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.race} fill={d.gap < 0 ? "var(--rq-accent)" : C.mark} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function Wet({ profile }: { profile: DriverProfile }) {
  return (
    <>
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Gap to teammate</th>
              <th>In the dry</th>
              <th>In the wet</th>
              <th className="l">So</th>
            </tr>
          </thead>
          <tbody>
            {profile.wet_dry.map((s) => {
              const d = s.wet_teammate_gap_s != null && s.dry_teammate_gap_s != null ? s.wet_teammate_gap_s - s.dry_teammate_gap_s : null;
              return (
                <tr key={s.era}>
                  <td>{eraWords(s.era)}</td>
                  <td>{gap(s.dry_teammate_gap_s)}</td>
                  <td>{gap(s.wet_teammate_gap_s)}</td>
                  <td className="l wrap">
                    {d == null ? (
                      <span className="sub">{s.wet_laps === 0 ? "No wet laps yet" : `Only ${s.wet_laps} wet ${s.wet_laps === 1 ? "lap" : "laps"}`}</span>
                    ) : (
                      <>
                        {Math.abs(d).toFixed(1)} s {d < 0 ? "better" : "worse"} in the wet{" "}
                        <span className="sub">
                          ({s.wet_laps} laps, {s.wet_races} race{s.wet_races === 1 ? "" : "s"})
                        </span>
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 12 }}>
        Wet means laps on intermediates or full wets. It's a handful of races each time, so read it as a hint.
      </p>
    </>
  );
}

export function DriverView() {
  const [season, setSeason] = useState(2026);
  const [driverId, setDriverId] = useState("");
  const drivers = useAsync(() => api.drivers(season), [season]);
  const standings = useAsync(() => api.standings(season), [season]);
  const settled = !drivers.loading && !standings.loading;
  const ready = settled && Boolean(drivers.data?.some((d) => d.driver_id === driverId));

  // Default to the championship leader once both lists are in, not to
  // whoever comes first in the alphabet while the standings are still loading.
  useEffect(() => {
    if (!settled || !drivers.data?.length || drivers.data.some((d) => d.driver_id === driverId)) return;
    const leader = standings.data?.drivers.find((s) => drivers.data!.some((d) => d.driver_id === s.id));
    setDriverId(leader?.id ?? drivers.data[0].driver_id);
  }, [settled, drivers.data, standings.data, driverId]);

  const profile = useAsync(() => api.driverProfile(driverId, season), [driverId, season], ready);
  const data = profile.data?.driver_id === driverId && profile.data.season === season ? profile.data : null;
  const [allCircuits, setAllCircuits] = useState(false);
  const circuits = useMemo(() => (allCircuits ? data?.circuits : data?.circuits.slice(0, 8)) ?? [], [data, allCircuits]);
  const names = (id: string | null) => surname(id, drivers.data);

  const team = data?.races[data.races.length - 1]?.team_id ?? null;
  const s = data?.summary;
  const teammates = data ? [...new Set(data.races.map((r) => r.teammate_id).filter(Boolean))].map(names) : [];
  const rank = standings.data?.drivers.findIndex((d) => d.id === driverId) ?? -1;

  return (
    <div style={accentVars(teamAccent(team))}>
      <Masthead
        title={
          <>
            <span className="flash" aria-hidden />
            {data ? `${data.given_name} ${data.family_name}` : " "}
          </>
        }
      >
        {data && (
          <>
            {[...new Set(data.races.map((r) => teamName(r.team_id)))].join(", then ")}, {season}
            {rank >= 0 && `. ${rank === 0 ? "Led the championship" : `P${rank + 1} in the championship`} after ${s!.races} races`}.
          </>
        )}
      </Masthead>
      <div className="controls">
        <Field label="Driver">
          <select className="ctl" value={driverId} onChange={(e) => setDriverId(e.target.value)}>
            {[...(drivers.data ?? [])]
              .sort((a, b) => (a.family_name ?? "").localeCompare(b.family_name ?? ""))
              .map((d) => (
                <option key={d.driver_id} value={d.driver_id}>
                  {d.given_name} {d.family_name}
                </option>
              ))}
          </select>
        </Field>
        <SeasonSelect value={season} onChange={setSeason} />
      </div>

      {(drivers.error || profile.error) && <ErrorState message={(drivers.error || profile.error)!} />}
      {!data && !drivers.error && !profile.error && <Skeleton heights={[70, 320, 260]} />}

      {data && s && (
        <>
          <div style={{ marginTop: 28 }}>
            <Figures>
              <Fig value={s.points ?? "–"} label="Race points" />
              <Fig value={s.wins} label={s.wins === 1 ? "Win" : "Wins"} />
              <Fig value={s.podiums} label="Podiums" />
              <Fig value={s.avg_grid ?? "–"} label="Average grid" />
              <Fig value={s.avg_finish?.toFixed(1) ?? "–"} label="Average finish" />
              <Fig value={s.not_classified} label="Not classified" />
            </Figures>
          </div>

          <Section title="Where they started and finished">
            <Sized>{(w) => <RaceStrip W={w} races={data.races} driverNames={names} />}</Sized>
          </Section>

          <div className="split">
            <Section
              title={teammates.length === 1 ? `Against ${teammates[0]}` : "Against the teammate"}
              lede={
                s.median_teammate_gap_s == null
                  ? undefined
                  : `${Math.abs(s.median_teammate_gap_s).toFixed(3)} s a lap ${s.median_teammate_gap_s < 0 ? "quicker" : "slower"} in the same car, and ahead at the flag in ${s.ahead_of_teammate} of ${s.head_to_head_races} races.`
              }
            >
              <TeammateGaps races={data.races} driverNames={names} />
              <p className="note" style={{ marginTop: 6 }}>
                Below zero is quicker than the teammate. Each bar is the median gap on laps both ran clean.
              </p>
            </Section>
            <Section title="In the wet">
              <Wet profile={data} />
            </Section>
          </div>

          <Section title="Career">
            <div className="t-wrap">
              <table className="t">
                <thead>
                  <tr>
                    <th>Season</th>
                    <th className="l">Team</th>
                    <th>Races</th>
                    <th>Points</th>
                    <th>Wins</th>
                    <th>Podiums</th>
                    <th>Average finish</th>
                    <th>Not classified</th>
                    <th>Gap to teammate</th>
                  </tr>
                </thead>
                <tbody>
                  {[...data.career].reverse().map((c) => (
                    <tr key={c.season} className={c.season === season ? "on" : undefined}>
                      <td>{c.season}</td>
                      <td className="l">{c.teams.map(teamName).join(", ")}</td>
                      <td>{c.races}</td>
                      <td>{c.points ?? "–"}</td>
                      <td>{c.wins}</td>
                      <td>{c.podiums}</td>
                      <td>{c.avg_finish?.toFixed(1) ?? "–"}</td>
                      <td>{c.not_classified}</td>
                      <td>{gap(c.median_teammate_gap_s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>

          <Section
            title="At each circuit"
            aside={
              data.circuits.length > 8 && (
                <button type="button" className="link" onClick={() => setAllCircuits(!allCircuits)}>
                  {allCircuits ? "Show the most raced" : `Show all ${data.circuits.length}`}
                </button>
              )
            }
          >
            <div className="t-wrap">
              <table className="t">
                <thead>
                  <tr>
                    <th>Circuit</th>
                    <th>Races</th>
                    <th>Wins</th>
                    <th>Best</th>
                    <th>Average finish</th>
                    <th>Last time</th>
                    <th>Gap to teammate</th>
                  </tr>
                </thead>
                <tbody>
                  {circuits.map((c) => (
                    <tr key={c.circuit_id}>
                      <td>{c.circuit_name ?? c.circuit_id}</td>
                      <td>{c.races}</td>
                      <td>{c.wins}</td>
                      <td>{place(c.best_finish)}</td>
                      <td>{c.avg_finish?.toFixed(1) ?? "–"}</td>
                      <td>{c.last_position != null ? place(c.last_position) : (c.last_status ?? "–")}</td>
                      <td>{gap(c.median_teammate_gap_s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>

          <How title="How these are counted">
            <p>
              Points are from races, without sprints. Average finish leaves out races they weren't classified in, so a broken car doesn't count as
              slow driving. Career and circuit records start in 2018, or when the driver did.
            </p>
            <p>
              Every pace gap is against the teammate, because it's the only comparison that takes the car out of it. {raceShort(data.races[0]?.race_name)} to{" "}
              {raceShort(data.races[data.races.length - 1]?.race_name)} make up this season's figure.
            </p>
          </How>
        </>
      )}
    </div>
  );
}
