/** How each compound's pace changed as it aged, measured from this race alone. */

import type { TyreAge } from "../../api/types";
import { Sized } from "../../design/Sized";
import { C, compoundColor, svgText } from "../../design/tokens";
import { capital, compoundPlural } from "../../lib/names";
import { niceAxis } from "./chartStyle";

/** Points vaguer than this are noise with a dot on it. */
const CLEAR_SE = 0.45;

function lifeLines(curve: TyreAge[]): { compound: string; points: TyreAge[] }[] {
  const by = new Map<string, TyreAge[]>();
  for (const p of curve) if (p.se <= CLEAR_SE) by.set(p.compound, [...(by.get(p.compound) ?? []), p]);
  return [...by].map(([compound, points]) => ({ compound, points })).filter((l) => l.points.length > 1);
}

export function TyreLife({ curve, reference }: { curve: TyreAge[]; reference: string }) {
  const lines = lifeLines(curve);
  if (!lines.length) return null;
  return (
    <>
      <h3 style={{ marginTop: 28 }}>Pace as the tyres aged</h3>
      <p className="sub" style={{ marginBottom: 10 }}>
        Seconds a lap against a new {reference.toLowerCase()}. Higher is slower.
      </p>
      <Sized>{(w) => <Chart W={w} lines={lines} reference={reference} />}</Sized>
    </>
  );
}

function Chart({ W, lines, reference }: { W: number; lines: { compound: string; points: TyreAge[] }[]; reference: string }) {
  const H = 320;
  const pad = { l: 46, r: 98, t: 12, b: 44 };
  const all = lines.flatMap((l) => l.points);
  const mid = (p: TyreAge) => (p.age_from + p.age_to) / 2;
  const oldest = Math.max(...all.map((p) => p.age_to));
  const axis = niceAxis(Math.min(...all.map((p) => p.pace - 1.96 * p.se)), Math.max(...all.map((p) => p.pace + 1.96 * p.se)), 5);
  const ages = niceAxis(0, oldest, W < 480 ? 4 : 7).ticks.filter((t) => t <= oldest);
  const x = (age: number) => pad.l + (age / oldest) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + ((axis.domain[1] - v) / (axis.domain[1] - axis.domain[0])) * (H - pad.t - pad.b);
  // Names down the right-hand side in the order the lines end, a line of text apart: beside its own end, a name can sit on another line.
  const names = lines.map((l) => ({ compound: l.compound, y: y(l.points[l.points.length - 1].pace) })).sort((a, b) => a.y - b.y);
  names.forEach((n, i) => {
    if (i) n.y = Math.max(n.y, names[i - 1].y + 18);
  });
  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label={`Seconds a lap against a new ${reference.toLowerCase()}, by laps on the set`}>
      {axis.ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? C.ink3 : C.rule} />
          <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" fill={C.ink3} style={svgText(13)}>
            {t > 0 ? `+${t.toFixed(axis.digits)}` : t.toFixed(axis.digits).replace("-", "−")}
          </text>
        </g>
      ))}
      {ages.map((t) => (
        <text key={t} x={x(t)} y={H - 24} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
          {t}
        </text>
      ))}
      <text x={pad.l} y={H - 4} fill={C.ink3} style={svgText(13)}>
        Laps on the set
      </text>
      {lines.map((l, n) => {
        const colour = compoundColor(l.compound);
        // Compounds share the same ages, so their ranges sit side by side instead of on top of each other.
        const nudge = (n - (lines.length - 1) / 2) * 4;
        return (
          <g key={l.compound}>
            {l.points.map((p) => (
              <line key={p.age_from} x1={x(mid(p)) + nudge} x2={x(mid(p)) + nudge} y1={y(p.pace - 1.96 * p.se)} y2={y(p.pace + 1.96 * p.se)} stroke={colour} strokeWidth={2} opacity={0.35} />
            ))}
            <path d={l.points.map((p, i) => `${i ? "L" : "M"}${(x(mid(p)) + nudge).toFixed(1)} ${y(p.pace).toFixed(1)}`).join("")} fill="none" stroke={colour} strokeWidth={2.5} strokeLinejoin="round" />
            {l.points.map((p) => (
              <circle key={p.age_from} cx={x(mid(p)) + nudge} cy={y(p.pace)} r={4.5} fill={colour} stroke={C.paper} strokeWidth={1.5}>
                <title>{`${capital(compoundPlural(l.compound))}, laps ${p.age_from} to ${p.age_to}: ${p.pace >= 0 ? "+" : "−"}${Math.abs(p.pace).toFixed(2)} s a lap, give or take ${(1.96 * p.se).toFixed(2)}, from ${p.laps} laps`}</title>
              </circle>
            ))}
          </g>
        );
      })}
      {names.map((n) => (
        <g key={n.compound}>
          <circle cx={W - pad.r + 12} cy={n.y} r={4.5} fill={compoundColor(n.compound)} />
          <text x={W - pad.r + 21} y={n.y + 5} fill={C.ink} style={svgText(14, 700)}>
            {capital(compoundPlural(n.compound))}
          </text>
        </g>
      ))}
    </svg>
  );
}
