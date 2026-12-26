/**
 * A race as a lap chart: one line per car, its place on every lap. The first
 * column is the order RaceIQ forecast; the lines leave it for the real grid
 * and then follow the race as far as `lap`.
 *
 * Drawn in real pixels from the box it's given, not a scaled viewBox, so the
 * names stay readable on a phone.
 */

import { useLayoutEffect, useRef, useState } from "react";
import { C, svgText } from "../design/tokens";
import { teamAccent } from "../design/theme";
import { pct } from "../lib/names";

export type StoryCar = {
  id: string;
  code: string;
  name: string;
  team: string;
  /** Where it started. */
  grid: number;
  /** Its place in the forecast. */
  forecast: number;
  win: number;
  /** Null for a car that retired. */
  finish: number | null;
  laps: number[];
  stops: number[];
};

/** A car's place at a point in the race. -1 is the forecast column and 0 the grid. A lapped car keeps its last place to the flag. */
const placeAt = (car: StoryCar, lap: number) => (lap < 0 ? car.forecast : lap < 1 ? car.grid : car.laps[Math.min(lap, car.laps.length) - 1]);

export function LapChart({
  cars,
  totalLaps,
  vsc,
  lap,
  follow,
}: {
  cars: StoryCar[];
  totalLaps: number;
  vsc: number[][];
  /** How far to draw, from -1 (the forecast alone) to totalLaps. */
  lap: number;
  /** The cars the text is about. */
  follow: string[];
}) {
  const box = useRef<HTMLDivElement>(null);
  const [{ w, h }, setSize] = useState({ w: 0, h: 0 });
  const [hover, setHover] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (!box.current) return;
    const watch = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    watch.observe(box.current);
    return () => watch.disconnect();
  }, []);

  const small = w < 560;
  const top = 24;
  const row = (h - top - 26) / cars.length;
  const size = Math.max(11, Math.min(15, row * 0.72));
  const left = small ? 56 : 148;
  const grid = left + (small ? 34 : 76);
  const right = w - (small ? 54 : 112);
  const x = (l: number) => (l < 0 ? left + (l + 1) * (grid - left) : grid + (l / totalLaps) * (right - grid));
  const y = (place: number) => top + (place - 0.5) * row;
  // Before the race moves off, the forecast column shows each car's chance of winning.
  const fade = Math.max(0, 1 - (lap + 1) * 1.5);
  const best = Math.max(...cars.map((c) => c.win));
  const picked = (id: string) => (hover ? hover === id : follow.includes(id));

  const lines = cars.map((car) => {
    const end = Math.min(lap, car.finish === null ? car.laps.length : totalLaps);
    const pts: [number, number][] = [];
    for (let l = -1; l <= Math.floor(end); l++) pts.push([x(l), y(placeAt(car, l))]);
    const part = end - Math.floor(end);
    if (part > 0) {
      const a = placeAt(car, Math.floor(end));
      pts.push([x(end), y(a + (placeAt(car, Math.floor(end) + 1) - a) * part)]);
    }
    return { car, pts, tip: pts[pts.length - 1], place: placeAt(car, Math.round(end)), out: lap > car.laps.length && car.finish === null };
  });
  // The cars being followed go on top.
  lines.sort((a, b) => Number(picked(a.car.id)) - Number(picked(b.car.id)));

  return (
    <div ref={box} style={{ width: "100%", height: "100%" }}>
      {w > 0 && h > 0 && (
        <svg width={w} height={h} role="img" aria-label="Lap chart of the 2026 Singapore Grand Prix: forecast order, starting grid and every car's place on each lap. The table below has the same result.">
          {vsc
            .filter(([from]) => lap >= from)
            .map(([from, to]) => (
              <rect key={from} x={x(from - 1)} y={top - 4} width={x(to) - x(from - 1)} height={h - top - 18} fill="#FFF1C2" />
            ))}
          <g style={svgText(13, 600)} fill={C.ink3}>
            <text x={small ? 0 : left - 10} y={12} textAnchor={small ? "start" : "end"}>
              Forecast
            </text>
            {fade > 0 && (
              <text x={left + 14} y={12} opacity={fade}>
                Chance of winning
              </text>
            )}
            {lap >= 0 && !small && (
              <text x={grid} y={12} textAnchor="middle">
                Grid
              </text>
            )}
            {lap >= vsc[1][0] && (
              <text x={x((vsc[1][0] + vsc[1][1]) / 2)} y={12} textAnchor="middle" fill={C.amber}>
                {small ? "VSC" : "Virtual safety car"}
              </text>
            )}
            {[...Array(Math.floor(totalLaps / 10)).keys()].map((i) => (
              <text key={i} x={x((i + 1) * 10)} y={h - 4} textAnchor="middle" style={svgText(13)}>
                {i === 0 && !small ? "Lap 10" : (i + 1) * 10}
              </text>
            ))}
          </g>

          {lines.map(({ car, pts, tip, place, out }) => {
            const on = picked(car.id);
            const colour = on ? teamAccent(car.team) : C.edge;
            const d = pts.map(([px, py], i) => `${i ? "L" : "M"}${px.toFixed(1)} ${py.toFixed(1)}`).join(" ");
            return (
              <g key={car.id} onPointerEnter={() => setHover(car.id)} onPointerLeave={() => setHover(null)}>
                <path d={d} fill="none" stroke={colour} strokeWidth={on ? 3 : 1.25} strokeLinejoin="round" />
                <path d={d} fill="none" stroke="transparent" strokeWidth={Math.max(8, row * 0.8)} />
                <circle cx={left} cy={y(car.forecast)} r={on ? 4.5 : 2.5} fill={on ? colour : C.mark} />
                {on &&
                  car.stops
                    .filter((s) => s <= lap)
                    .map((s) => <circle key={s} cx={x(s)} cy={y(placeAt(car, s))} r={4.5} fill={C.paper} stroke={colour} strokeWidth={2.5} />)}
                {out && <circle cx={tip[0]} cy={tip[1]} r={2.5} fill={C.mark} />}
                <text x={left - 10} y={y(car.forecast)} dy="0.34em" textAnchor="end" style={svgText(size, on ? 700 : 400)} fill={on ? C.ink : C.ink3}>
                  {car.forecast} {small ? car.code : car.name}
                </text>
                {lap > 0 && !out && (
                  <text x={tip[0] + 8} y={tip[1]} dy="0.34em" style={svgText(size, on ? 700 : 400)} fill={on ? C.ink : C.ink3} stroke={C.paper} strokeWidth={3} paintOrder="stroke">
                    {place} {small ? car.code : car.name}
                  </text>
                )}
                {fade > 0 && car.win >= 0.005 && (
                  <g opacity={fade}>
                    <rect x={left + 14} y={y(car.forecast) - row * 0.27} width={(car.win / best) * (right - left) * 0.62} height={row * 0.54} fill={on ? colour : C.edge} />
                    <text x={left + 22 + (car.win / best) * (right - left) * 0.62} y={y(car.forecast)} dy="0.34em" style={svgText(size, on ? 700 : 400)} fill={on ? C.ink : C.ink3}>
                      {pct(car.win)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
