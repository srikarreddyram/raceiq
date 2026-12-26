/** The time between two cars, lap by lap, and what each did to change it. */

import { useState } from "react";
import type { LapSpan, RaceReport, ReportCar } from "../../api/types";
import { Empty, Field, Section } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { teamAccent } from "../../design/theme";
import { C, svgText } from "../../design/tokens";
import { count } from "../../lib/names";
import { lapTicks, niceAxis } from "./chartStyle";
import { Bands } from "./RaceLines";

/** Seconds b is behind a at the end of each lap both finished. */
function between(a: ReportCar, b: ReportCar): { lap: number; gap: number }[] {
  return a.gaps.flatMap((ga, i) => {
    const gb = b.gaps[i];
    return ga == null || gb == null ? [] : [{ lap: i + 1, gap: gb - ga }];
  });
}

function GapChart({ W, a, b, laps, spans }: { W: number; a: ReportCar; b: ReportCar; laps: number; spans: LapSpan[] }) {
  const H = 300;
  const pad = { l: 48, r: 12, t: 10, b: 28 };
  const gaps = between(a, b);
  const axis = niceAxis(Math.min(0, ...gaps.map((g) => g.gap)), Math.max(0, ...gaps.map((g) => g.gap)), 5);
  const x = (lap: number) => pad.l + (lap / laps) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + ((axis.domain[1] - v) / (axis.domain[1] - axis.domain[0])) * (H - pad.t - pad.b);
  const at = new Map(gaps.map((g) => [g.lap, g.gap]));
  const ticks = lapTicks(laps, W - pad.l - pad.r);
  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label={`Seconds between ${a.surname} and ${b.surname} at the end of each lap`}>
      <Bands spans={spans} x={x} top={pad.t} height={H - pad.t - pad.b} />
      {axis.ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? C.ink : C.rule} />
          <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" fill={C.ink3} style={svgText(13)}>
            {`${Math.abs(t).toFixed(axis.digits)} s`}
          </text>
        </g>
      ))}
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 8} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
          {t}
        </text>
      ))}
      <text x={x(laps)} y={H - 8} textAnchor="end" fill={C.ink3} style={svgText(13)}>
        {`Lap ${laps}`}
      </text>
      <path d={gaps.map((g, i) => `${i ? "L" : "M"}${x(g.lap).toFixed(1)} ${y(g.gap).toFixed(1)}`).join("")} fill="none" stroke={C.ink} strokeWidth={2.5} strokeLinejoin="round" />
      {[a, b].map((car) =>
        car.visits
          .filter((v) => v.kind === "tyres" && at.has(v.lap))
          .map((v) => (
            <circle key={`${car.driver_id}${v.lap}`} cx={x(v.lap)} cy={y(at.get(v.lap)!)} r={5.5} fill={car === a ? teamAccent(a.team_id) : C.paper} stroke={car === a ? C.paper : teamAccent(b.team_id)} strokeWidth={car === a ? 1.5 : 3}>
              <title>{`${car.surname} stopped on lap ${v.lap}`}</title>
            </circle>
          )),
      )}
      {axis.domain[1] > 0 && (
        <text x={pad.l + 8} y={pad.t + 14} fill={C.ink} style={svgText(14, 700)}>
          {a.surname} ahead
        </text>
      )}
      {axis.domain[0] < 0 && (
        <text x={pad.l + 8} y={H - pad.b - 8} fill={C.ink} style={svgText(14, 700)}>
          {b.surname} ahead
        </text>
      )}
    </svg>
  );
}

function verdict(a: ReportCar, b: ReportCar): string {
  const gaps = between(a, b);
  const later = gaps.filter((g) => g.lap > 1);
  if (!later.length) return "They didn't race each other for long enough to compare.";
  const closest = later.reduce((m, g) => (Math.abs(g.gap) < Math.abs(m.gap) ? g : m));
  const swaps = gaps.filter((g, i) => i > 0 && Math.sign(g.gap) !== Math.sign(gaps[i - 1].gap)).length;
  let text = swaps
    ? `They swapped places ${swaps === 1 ? "once" : swaps === 2 ? "twice" : `${count(swaps)} times`}. `
    : `${gaps[0].gap > 0 ? a.surname : b.surname} was ahead throughout, by ${Math.abs(closest.gap).toFixed(1)} s at the closest, on lap ${closest.lap}. `;
  if (a.pace != null && b.pace != null && a.pace_se != null && b.pace_se != null) {
    const d = b.pace - a.pace;
    const quicker = d > 0 ? a : b;
    text +=
      Math.abs(d) > 1.96 * Math.hypot(a.pace_se, b.pace_se)
        ? `On equal tyres ${quicker.surname} was ${Math.abs(d).toFixed(2)} s a lap quicker.`
        : `On equal tyres they were too close to separate: ${Math.abs(d).toFixed(2)} s a lap in ${quicker.surname}'s favour.`;
  }
  return text;
}

export function HeadToHead({ report }: { report: RaceReport }) {
  const cars = report.cars.filter((c) => c.gaps.length > 1);
  const [ids, setIds] = useState<[string, string] | null>(null);
  if (cars.length < 2) return null;
  const find = (id: string | undefined, or: ReportCar) => cars.find((c) => c.driver_id === id) ?? or;
  const a = find(ids?.[0], cars[0]);
  const b = find(ids?.[1], cars[1]);
  const choose = (which: 0 | 1, id: string) => {
    const next: [string, string] = [a.driver_id, b.driver_id];
    // Choosing the other one swaps them round instead of comparing a car with itself.
    if (next[1 - which] === id) next[1 - which] = next[which];
    next[which] = id;
    setIds(next);
  };
  const select = (which: 0 | 1, car: ReportCar, label: string) => (
    <Field label={label}>
      <select className="ctl" value={car.driver_id} onChange={(e) => choose(which, e.target.value)}>
        {cars.map((c) => (
          <option key={c.driver_id} value={c.driver_id}>
            {c.name}
          </option>
        ))}
      </select>
    </Field>
  );
  return (
    <Section title="Head to head">
      <div className="controls" style={{ marginBottom: 14 }}>
        {select(0, a, "Driver")}
        {select(1, b, "Against")}
      </div>
      {between(a, b).length > 1 ? <Sized>{(w) => <GapChart W={w} a={a} b={b} laps={report.laps} spans={report.spans} />}</Sized> : <Empty>They had no laps in common.</Empty>}
      <div className="key" style={{ marginTop: 8 }}>
        <span>
          <i style={{ background: teamAccent(a.team_id) }} />
          {a.surname} stops
        </span>
        <span>
          <i style={{ background: C.paper, border: `3px solid ${teamAccent(b.team_id)}` }} />
          {b.surname} stops
        </span>
      </div>
      <p style={{ marginTop: 10, maxWidth: "62ch" }}>{verdict(a, b)}</p>
    </Section>
  );
}
