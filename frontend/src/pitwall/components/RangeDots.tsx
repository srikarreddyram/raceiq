/** One figure per car with the range it could really be in, best at the top. */

import type { ReportCar } from "../../api/types";
import { C, svgText } from "../../design/tokens";
import { niceAxis } from "./chartStyle";

export type RangeRow = { car: ReportCar; value: number; /** Half the 95% range. */ reach: number; text: string; title: string };

const tick = (t: number, digits: number) => (t > 0 ? `+${t.toFixed(digits)}` : t.toFixed(digits).replace("-", "−"));

export function RangeDots({ W, rows, picks, unit, label }: { W: number; rows: RangeRow[]; picks: string[]; unit: string; label: string }) {
  const small = W < 480;
  const rowH = 24;
  const pad = { l: small ? 46 : 104, r: small ? 92 : 128, t: 24, b: 26 };
  const H = pad.t + rowH * rows.length + pad.b;
  const axis = niceAxis(Math.min(...rows.map((r) => r.value - r.reach)), Math.max(...rows.map((r) => r.value + r.reach)), small ? 3 : 5);
  const x = (v: number) => pad.l + ((v - axis.domain[0]) / (axis.domain[1] - axis.domain[0])) * (W - pad.l - pad.r);
  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label={label}>
      {axis.ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={pad.t - 4} y2={H - pad.b} stroke={t === 0 ? C.edge : C.rule} />
          <text x={x(t)} y={H - 8} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
            {tick(t, axis.digits)}
          </text>
        </g>
      ))}
      <text x={W - (small ? 40 : 62)} y={13} textAnchor="end" fill={C.ink3} style={svgText(13, 600)}>
        {unit}
      </text>
      <text x={W - 2} y={13} textAnchor="end" fill={C.ink3} style={svgText(13, 600)}>
        {small ? "Result" : "Finished"}
      </text>
      {rows.map(({ car, value, reach, text, title }, i) => {
        const y = pad.t + i * rowH + rowH / 2;
        const on = picks.includes(car.driver_id);
        return (
          <g key={car.driver_id}>
            <text x={0} y={y + 5} fill={C.ink} style={svgText(14, on ? 700 : 400)}>
              {small ? car.code : car.surname}
            </text>
            <line x1={x(value - reach)} x2={x(value + reach)} y1={y} y2={y} stroke={on ? C.ink : C.mark} strokeWidth={2} />
            <circle cx={x(value)} cy={y} r={5} fill={C.ink}>
              <title>{title}</title>
            </circle>
            <text x={W - (small ? 40 : 62)} y={y + 5} textAnchor="end" fill={C.ink} style={svgText(14, on ? 700 : 400)}>
              {text}
            </text>
            <text x={W - 2} y={y + 5} textAnchor="end" fill={C.ink3} style={svgText(14)}>
              {car.classified ? car.position : "–"}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
