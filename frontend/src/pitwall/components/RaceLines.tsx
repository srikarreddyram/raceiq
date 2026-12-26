/**
 * The race lap by lap: every car's place, or its gap to the leader. The field
 * is drawn in grey and the picked cars in their team's colour; a second car
 * from the same team is dashed, since the colour alone can't tell them apart.
 */

import { useState } from "react";
import type { LapSpan, ReportCar } from "../../api/types";
import { teamAccent } from "../../design/theme";
import { C, svgText } from "../../design/tokens";
import { ordinal } from "../../lib/names";
import { lapTicks, niceAxis } from "./chartStyle";

export type LineMode = "places" | "gap";

/** Labels at the end of a line, nudged apart so none overlap. */
function spread(ys: number[], least: number, top: number, bottom: number): number[] {
  const order = ys.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y);
  for (let k = 0; k < order.length; k++) order[k].y = Math.max(order[k].y, k ? order[k - 1].y + least : top);
  for (let k = order.length - 1; k >= 0; k--) order[k].y = Math.min(order[k].y, k < order.length - 1 ? order[k + 1].y - least : bottom);
  const out: number[] = [];
  for (const o of order) out[o.i] = o.y;
  return out;
}

export function Bands({ spans, x, top, height }: { spans: LapSpan[]; x: (lap: number) => number; top: number; height: number }) {
  return (
    <>
      {spans.map((s) => (
        <rect key={`${s.kind}${s.from}`} x={x(s.from - 1)} y={top} width={Math.max(2, x(s.to) - x(s.from - 1))} height={height} fill={s.kind === "red" ? "#F9CFCD" : "#FFF1C2"}>
          <title>{{ sc: "Safety car", vsc: "Virtual safety car", red: "Red flag" }[s.kind]}</title>
        </rect>
      ))}
    </>
  );
}

export function RaceLines({ W, cars, laps, spans, mode, picks, onPick }: { W: number; cars: ReportCar[]; laps: number; spans: LapSpan[]; mode: LineMode; picks: string[]; onPick: (id: string) => void }) {
  const [at, setAt] = useState<number | null>(null);
  const small = W < 560;
  const runners = cars.filter((c) => c.places.length > 0);
  const rowH = small ? 18 : 21;
  const pad = { l: small ? 44 : 52, r: small ? 44 : 118, t: 8, b: 28 };
  // Grid place, counting a pit-lane start as last: the causes add up to it minus the finish.
  const gridPlace = (c: ReportCar) => c.position + Object.values(c.gains ?? {}).reduce((a, b) => a + b, 0);
  // Cars that never started leave their grid places empty, so the grid can be longer than the field.
  const H = pad.t + pad.b + (mode === "places" ? rowH * Math.max(cars.length, ...runners.map(gridPlace)) : small ? 340 : 440);
  const x = (lap: number) => pad.l + (lap / laps) * (W - pad.l - pad.r);

  const picked = runners.filter((c) => picks.includes(c.driver_id));
  // The gap view is scaled to the picked cars, so a fight at the front isn't flattened by whoever is last.
  const widest = Math.max(10, ...picked.flatMap((c) => c.gaps.filter((g): g is number => g != null)));
  const axis = niceAxis(0, Math.min(widest, 120), 6);
  const y = mode === "places" ? (v: number) => pad.t + (v - 0.5) * rowH : (v: number) => pad.t + 6 + (v / axis.domain[1]) * (H - pad.t - pad.b - 6);
  const points = (c: ReportCar): [number, number][] => {
    const values = mode === "places" ? [gridPlace(c), ...c.places] : [null, ...c.gaps];
    return values.flatMap((v, lap): [number, number][] => (v == null ? [] : [[x(lap), y(v)]]));
  };
  const firstOfTeam = new Set(picked.filter((c, i) => picked.findIndex((o) => o.team_id === c.team_id) === i).map((c) => c.driver_id));
  const drawn = [...runners].sort((a, b) => Number(picks.includes(a.driver_id)) - Number(picks.includes(b.driver_id)));
  const ends = (mode === "places" ? runners : picked).map((c) => ({ c, p: points(c)[points(c).length - 1] })).filter((e) => e.p);
  const endY = spread(ends.map((e) => Math.min(e.p[1], H - pad.b)), mode === "places" ? 0 : 16, pad.t + 6, H - pad.b);
  const ticks = lapTicks(laps, W - pad.l - pad.r);

  const reading = at == null ? null : picked.map((c) => ({ c, place: c.places[at - 1], gap: c.gaps[at - 1] })).filter((r) => r.place != null).sort((a, b) => a.place! - b.place!);
  return (
    <>
      <p aria-live="off" style={{ minHeight: 24, marginBottom: 6 }}>
        {reading ? (
          <>
            <b>Lap {at}</b>{" "}
            {reading.map((r) => `${r.c.surname} ${ordinal(r.place!)}${r.place === 1 || r.gap == null ? "" : ` (+${r.gap.toFixed(1)} s)`}`).join(", ") || "None of the picked cars was still running."}
          </>
        ) : (
          <span className="sub">Point at the chart, or touch it, to read a lap.</span>
        )}
      </p>
      <svg
        width={W}
        height={H}
        style={{ display: "block", touchAction: "pan-y" }}
        role="img"
        aria-label={mode === "places" ? "Every car's place at the end of each lap" : "Gap to the leader at the end of each lap"}
        onPointerMove={(e) => {
          const lap = Math.round(((e.clientX - e.currentTarget.getBoundingClientRect().left - pad.l) / (W - pad.l - pad.r)) * laps);
          setAt(lap >= 1 && lap <= laps ? lap : null);
        }}
        onPointerLeave={() => setAt(null)}
      >
        <defs>
          <clipPath id="race-lines">
            <rect x={pad.l - 6} y={0} width={W - pad.l - pad.r + 12} height={H - pad.b + 2} />
          </clipPath>
        </defs>
        <Bands spans={spans} x={x} top={pad.t} height={H - pad.t - pad.b} />
        {mode === "gap" &&
          axis.ticks.map((t) => (
            <g key={t}>
              <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke={C.rule} />
              <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" fill={C.ink3} style={svgText(13)}>
                {t === 0 ? "Leader" : `${t} s`}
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
        {at != null && <line x1={x(at)} x2={x(at)} y1={pad.t} y2={H - pad.b} stroke={C.ink} strokeWidth={1} />}
        <g clipPath="url(#race-lines)">
          {drawn.map((c) => {
            const on = picks.includes(c.driver_id);
            const pts = points(c);
            const d = pts.map(([px, py], i) => `${i ? "L" : "M"}${px.toFixed(1)} ${py.toFixed(1)}`).join("");
            const colour = on ? teamAccent(c.team_id) : C.edge;
            return (
              <g key={c.driver_id} onClick={() => onPick(c.driver_id)} style={{ cursor: "pointer" }}>
                <title>{c.name}</title>
                <path d={d} fill="none" stroke="transparent" strokeWidth={12} />
                <path d={d} fill="none" stroke={colour} strokeWidth={on ? 3 : 1.25} strokeLinejoin="round" strokeDasharray={on && !firstOfTeam.has(c.driver_id) ? "7 4" : undefined} />
                {on &&
                  c.visits
                    .filter((v) => v.kind === "tyres")
                    .map((v) => {
                      const value = mode === "places" ? c.places[v.lap - 1] : c.gaps[v.lap - 1];
                      return value == null ? null : <circle key={v.lap} cx={x(v.lap)} cy={y(value)} r={4.5} fill={C.paper} stroke={colour} strokeWidth={2.5} />;
                    })}
                {!c.classified && pts.length > 0 && <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r={3} fill={on ? colour : C.mark} />}
              </g>
            );
          })}
        </g>
        {mode === "places" &&
          runners.map((c) => (
            <text key={c.driver_id} x={pad.l - 9} y={y(gridPlace(c)) + 5} textAnchor="end" fill={picks.includes(c.driver_id) ? C.ink : C.ink3} style={svgText(13, picks.includes(c.driver_id) ? 700 : 400)}>
              {c.code}
            </text>
          ))}
        {ends.map(({ c, p }, i) => {
          // A car that dropped out is named at the grid end only; its line stops where it did.
          if (mode === "places" && p[0] < x(laps * 0.9)) return null;
          const on = picks.includes(c.driver_id);
          return (
            <text key={c.driver_id} x={W - pad.r + 9} y={endY[i] + 5} fill={on ? C.ink : C.ink3} style={svgText(13, on ? 700 : 400)}>
              {small ? c.code : mode === "places" ? `${c.places[c.places.length - 1]} ${c.surname}` : c.surname}
            </text>
          );
        })}
      </svg>
    </>
  );
}
