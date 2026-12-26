/**
 * How the car treats its tyres: wear per compound against the field, how lap
 * time falls away with tyre age, and how well the tyre-life model reads it.
 *
 * Everything is fuel-corrected (car_profiles/degradation_curves.py). Raw lap
 * times drop through a stint as fuel burns off, so uncorrected tyres would
 * look as if they got faster with age.
 */

import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import type { CompoundReport, TyreReport } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, How, KeyItem, Section, Skeleton, Tabs, Tyre } from "../../design/primitives";
import { C, compoundColor } from "../../design/tokens";
import { capital, compoundPlural, roundOf, signed, surname } from "../../lib/names";
import { AXIS_LINE, AXIS_TICK, GRID_STROKE, TOOLTIP_STYLE, niceAxis } from "../components/chartStyle";
import type { TeamSelection } from "../components/TeamPicker";

const word = (c: string) => capital(c.toLowerCase());

function against(c: CompoundReport): { text: string; clear: boolean } {
  if (c.wear_s_per_lap == null || c.field_wear_s_per_lap == null || c.wear_ci95 == null) return { text: "Too few laps to say", clear: false };
  if (c.wear_ci95[1] < c.field_wear_s_per_lap) return { text: "Kinder than the field", clear: true };
  if (c.wear_ci95[0] > c.field_wear_s_per_lap) return { text: "Harder than the field", clear: true };
  return { text: "Same as the field", clear: false };
}

function WearTable({ report }: { report: TyreReport }) {
  return (
    <div className="t-wrap">
      <table className="t">
        <thead>
          <tr>
            <th>Wear, s per lap</th>
            <th>This car</th>
            <th className="not-phone">95% range</th>
            <th>Field</th>
            <th className="not-phone">Stints</th>
            <th className="l">So</th>
          </tr>
        </thead>
        <tbody>
          {report.compounds.map((c) => {
            const v = against(c);
            return (
              <tr key={c.compound}>
                <td>
                  <span className="named">
                    <Tyre compound={c.compound} size={24} /> {word(c.compound)}
                  </span>
                </td>
                <td style={{ fontWeight: 700 }}>{signed(c.wear_s_per_lap, 3)}</td>
                <td className="sub not-phone">{c.wear_ci95 ? `${signed(c.wear_ci95[0], 3)} to ${signed(c.wear_ci95[1], 3)}` : "–"}</td>
                <td>{signed(c.field_wear_s_per_lap, 3)}</td>
                <td className="sub not-phone">{c.stints}</td>
                <td className={v.clear ? "l wrap" : "l wrap sub"} style={{ fontWeight: v.clear ? 700 : 400 }}>
                  {v.text}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** One small chart per compound, on a shared scale: three curves and their fields in one frame was a tangle. */
function WearCurves({ report }: { report: TyreReport }) {
  const present = report.compounds.filter((c) => c.curve.length > 1);
  const axis = useMemo(() => {
    const all = present.flatMap((c) => [...c.curve, ...c.field_curve].map((p) => p.median_delta_s));
    return all.length ? niceAxis(Math.min(0, ...all), Math.max(...all), 5) : niceAxis(0, 1);
  }, [present]);
  const maxAge = Math.max(...present.flatMap((c) => [...c.curve, ...c.field_curve].map((p) => p.tyre_age)), 10);
  if (!present.length) return <Empty>Not enough dry green-flag stints this season to draw a curve.</Empty>;

  return (
    <div style={{ display: "grid", gridTemplateColumns: `repeat(auto-fit, minmax(min(100%, 300px), 1fr))`, gap: "24px 32px" }}>
      {present.map((c) => {
        const rows = new Map<number, { age: number; team?: number; field?: number; laps?: number }>();
        for (const p of c.field_curve) rows.set(p.tyre_age, { age: p.tyre_age, field: p.median_delta_s });
        for (const p of c.curve) rows.set(p.tyre_age, { ...(rows.get(p.tyre_age) ?? { age: p.tyre_age }), team: p.median_delta_s, laps: p.laps });
        const data = [...rows.values()].sort((a, b) => a.age - b.age);
        return (
          <div key={c.compound}>
            <h3>{capital(compoundPlural(c.compound))}</h3>
            <ResponsiveContainer width="100%" height={230}>
              <LineChart data={data} margin={{ top: 10, right: 6, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID_STROKE} vertical={false} />
                <XAxis dataKey="age" type="number" domain={[0, maxAge]} ticks={niceAxis(0, maxAge, 4).ticks.filter((t) => t <= maxAge)} tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} />
                <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={42} domain={axis.domain} ticks={axis.ticks} tickFormatter={(v: number) => signed(v, axis.digits)} />
                <ReferenceLine y={0} stroke={C.edge} />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  labelFormatter={(age) => `${age} laps old`}
                  formatter={(v, name) => [`${signed(Number(v), 2)} s`, name === "team" ? "This car" : "Field"]}
                />
                <Line dataKey="field" stroke={C.mark} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
                <Line dataKey="team" stroke={compoundColor(c.compound)} strokeWidth={2.5} dot={false} connectNulls isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        );
      })}
    </div>
  );
}

function WearByHeat({ report }: { report: TyreReport }) {
  const points = report.compounds.flatMap((c) => c.by_race.map((r) => ({ ...r, compound: c.compound })));
  if (!points.length) return <Empty>No per-race wear readings this season.</Empty>;
  const x = niceAxis(Math.min(...points.map((p) => p.track_temp)), Math.max(...points.map((p) => p.track_temp)), 5);
  const y = niceAxis(Math.min(0, ...points.map((p) => p.wear_s_per_lap)), Math.max(...points.map((p) => p.wear_s_per_lap)), 5);
  return (
    <>
      <div className="key">
        {report.compounds
          .filter((c) => c.by_race.length)
          .map((c) => (
            <KeyItem key={c.compound} colour={compoundColor(c.compound)}>
              {word(c.compound)}
            </KeyItem>
          ))}
      </div>
      <ResponsiveContainer width="100%" height={270}>
        <ScatterChart margin={{ top: 12, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} />
          <XAxis type="number" dataKey="track_temp" domain={x.domain} ticks={x.ticks} tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} tickFormatter={(v: number) => `${v} °C`} />
          <YAxis type="number" dataKey="wear_s_per_lap" domain={y.domain} ticks={y.ticks} tick={AXIS_TICK} axisLine={false} tickLine={false} width={46} tickFormatter={(v: number) => signed(v, y.digits)} />
          <ReferenceLine y={0} stroke={C.ink} />
          <Tooltip
            cursor={false}
            content={({ payload }) => {
              const p = payload?.[0]?.payload;
              return p ? (
                <div className="tip">
                  <b>
                    {roundOf(p.race_id)}, {compoundPlural(p.compound)}
                  </b>
                  {signed(p.wear_s_per_lap, 3)} s per lap on a {p.track_temp.toFixed(0)} °C track, from {p.laps} laps
                </div>
              ) : null;
            }}
          />
          {report.compounds.map((c) => (
            <Scatter key={c.compound} data={points.filter((p) => p.compound === c.compound)} fill={compoundColor(c.compound)} stroke={C.paper} strokeWidth={1.5} isAnimationActive={false} />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </>
  );
}

function LifeModel({ report }: { report: TyreReport }) {
  const trace = report.remaining_life;
  // Most laps first, so the default isn't a driver who retired on lap 6.
  const drivers = useMemo(() => {
    const n = new Map<string, number>();
    for (const l of trace?.laps ?? []) n.set(l.driver_id, (n.get(l.driver_id) ?? 0) + 1);
    return [...n.entries()].sort((a, b) => b[1] - a[1]).map(([d]) => d);
  }, [trace]);
  const [driver, setDriver] = useState<string | null>(null);
  const active = driver && drivers.includes(driver) ? driver : drivers[0];
  if (!trace) return <Empty>The tyre model has no laps for this team this season.</Empty>;

  const laps = trace.laps.filter((l) => l.driver_id === active);
  const mae = laps.length ? laps.reduce((s, l) => s + Math.abs(l.predicted_remaining - l.actual_remaining), 0) / laps.length : null;
  const y = niceAxis(0, Math.max(...laps.map((l) => Math.max(l.predicted_remaining, l.actual_remaining)), 1), 5);
  const last = laps[laps.length - 1]?.lap_number ?? 1;
  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "6px 20px" }}>
        <div className="key">
          <KeyItem colour="var(--rq-accent)" shape="line">
            Predicted
          </KeyItem>
          <KeyItem colour={C.mark} shape="line">
            How long the set really ran
          </KeyItem>
        </div>
        {drivers.length > 1 && <Tabs label="Driver" value={active} onChange={setDriver} options={drivers.map((d) => ({ value: d, label: surname(d) }))} />}
      </div>
      <ResponsiveContainer width="100%" height={270}>
        <LineChart data={laps} margin={{ top: 12, right: 6, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="lap_number" type="number" domain={["dataMin", "dataMax"]} ticks={niceAxis(0, last, 6).ticks.filter((t) => t > 0 && t <= last)} tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={32} domain={y.domain} ticks={y.ticks} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(lap, payload) => {
              const p = payload?.[0]?.payload;
              return p ? `Lap ${lap}, ${p.tyre_age}-lap-old ${compoundPlural(p.compound)}` : `Lap ${lap}`;
            }}
            formatter={(v, name) => [`${Number(v).toFixed(0)} laps left`, String(name)]}
          />
          <Line dataKey="actual_remaining" name="Really ran" stroke={C.mark} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="predicted_remaining" name="Predicted" stroke="var(--rq-accent)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      {mae != null && (
        <p className="note" style={{ marginTop: 6 }}>
          Out by {mae.toFixed(1)} laps on average in {roundOf(trace.race_id)}. The last set runs to the flag or the retirement, so its real life could
          have been longer.
        </p>
      )}
    </>
  );
}

export function TyreSection({ team }: { team: TeamSelection }) {
  const report = useAsync(() => api.tyres(team.teamId, team.season), [team.teamId, team.season], team.ready);
  const data = report.data;
  if (report.error) return <ErrorState message={report.error} />;
  if (!data || report.loading) return <Skeleton heights={[200, 260]} />;

  return (
    <>
      <Section title="How it treats its tyres" id="tyres">
        <WearTable report={data} />
        <h3 style={{ margin: "34px 0 6px" }}>Seconds lost as the tyres age</h3>
        <div className="key" style={{ marginBottom: 14 }}>
          <span>In colour: this car</span>
          <KeyItem colour={C.mark} shape="line">
            The whole field on the same tyre
          </KeyItem>
          <span className="sub">Along the bottom: laps on the set</span>
        </div>
        <WearCurves report={data} />
        <How>
          <p>
            Lap time against tyre age, measured from laps 2 to 4 of each stint, taking the median across stints. Every point has at least fifteen
            laps behind it, but only unusually long stints reach high ages, so the far end of a curve describes a few odd ones.
          </p>
          <p>
            Cars get lighter and tracks get faster through a race. That's worth {Math.abs(data.fuel_track_seconds_per_lap).toFixed(3)} s per lap
            this season, and it has been taken out.
          </p>
        </How>
      </Section>
      <div className="split">
        <Section title="Wear against track temperature">
          <WearByHeat report={data} />
        </Section>
        <Section title="How well tyre life is predicted">
          <LifeModel report={data} />
        </Section>
      </div>
    </>
  );
}
