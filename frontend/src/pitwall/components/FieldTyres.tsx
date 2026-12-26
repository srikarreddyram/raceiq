/**
 * Every car's race as a strip of tyres, in finishing order. It's the planner's
 * strategy strip for the whole field, and the one loud thing on a race report.
 */

import type { LapSpan, ReportCar } from "../../api/types";
import { compoundOnDark, svgText } from "../../design/tokens";
import { capital } from "../../lib/names";
import { lapTicks } from "./chartStyle";

const SPAN = { sc: "Safety car", vsc: "VSC", red: "Red flag" } as const;
const QUIET = "#b9b9c4";

export function FieldTyres({ W, cars, spans, laps }: { W: number; cars: ReportCar[]; spans: LapSpan[]; laps: number }) {
  const small = W < 640;
  const rowH = 23;
  const pad = { l: small ? 66 : 132, r: 22, t: 24, b: 26 };
  const H = pad.t + rowH * cars.length + pad.b;
  const x = (lap: number) => pad.l + (lap / laps) * (W - pad.l - pad.r);
  const ticks = lapTicks(laps, W - pad.l - pad.r);

  // A safety car that turned into a red flag shares one label, or the two would print on top of each other.
  const labels: { at: number; text: string }[] = [];
  for (const s of spans) {
    const at = x((s.from - 1 + s.to) / 2);
    const last = labels[labels.length - 1];
    if (last && at - last.at < 84) last.text = last.text.includes(SPAN[s.kind]) ? last.text : `${last.text}, ${SPAN[s.kind].toLowerCase().replace("vsc", "VSC")}`;
    else labels.push({ at, text: SPAN[s.kind] });
  }

  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label="Tyres used by every car, in finishing order. The result table below lists the stops.">
      {spans.map((s) => (
        <rect key={`${s.kind}${s.from}`} x={x(s.from - 1)} y={pad.t - 4} width={Math.max(3, x(s.to) - x(s.from - 1))} height={rowH * cars.length + 6} fill={s.kind === "red" ? "#E10600" : "#fff"} opacity={s.kind === "red" ? 0.55 : 0.2} />
      ))}
      {labels.map((l, i) => (
        <text key={i} x={Math.min(Math.max(l.at, pad.l + 4), W - 60)} y={13} textAnchor="middle" fill={QUIET} style={svgText(13, 600)}>
          {l.text}
        </text>
      ))}
      {cars.map((c, i) => {
        const y = pad.t + i * rowH;
        const end = c.stints[c.stints.length - 1]?.to ?? 0;
        return (
          <g key={c.driver_id}>
            <text x={small ? 20 : 22} y={y + 15} textAnchor="end" fill={QUIET} style={svgText(13)}>
              {c.classified ? c.position : "–"}
            </text>
            <text x={small ? 28 : 32} y={y + 15} fill={c.classified ? "#fff" : QUIET} style={svgText(14, i === 0 ? 700 : 400)}>
              {small ? c.code : c.surname}
            </text>
            {c.stints.map((s) => {
              const w = x(s.to) - x(s.from - 1) - 2;
              return (
                <g key={s.from}>
                  <rect x={x(s.from - 1)} y={y + 2} width={Math.max(1, w)} height={rowH - 6} fill={compoundOnDark(s.compound)}>
                    <title>{`${c.surname}, laps ${s.from} to ${s.to}, ${s.compound ? s.compound.toLowerCase() : "tyre not recorded"}${s.used ? ", used set" : ""}${s.free ? ", fitted under the red flag" : ""}`}</title>
                  </rect>
                  {w > 30 && (
                    <text x={x(s.from - 1) + 6} y={y + 15} fill="#15151e" style={{ ...svgText(13, 600), pointerEvents: "none" }}>
                      {s.to - s.from + 1}
                    </text>
                  )}
                </g>
              );
            })}
            {!c.classified && c.started && (
              <text x={x(end) + 4} y={y + 15} fill={QUIET} style={svgText(13)}>
                {x(end) < W - 50 ? (c.status === "Disqualified" ? "disqualified" : "out") : "×"}
              </text>
            )}
          </g>
        );
      })}
      <line x1={pad.l} x2={W - pad.r} y1={H - pad.b + 2} y2={H - pad.b + 2} stroke="#4c4c59" />
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 6} textAnchor="middle" fill={QUIET} style={svgText(13)}>
          {t}
        </text>
      ))}
      <text x={W - pad.r} y={H - 6} textAnchor="end" fill={QUIET} style={svgText(13)}>
        {`Lap ${laps}`}
      </text>
    </svg>
  );
}

/** The tyres this race used, softest first. */
export function TyreKey({ cars }: { cars: ReportCar[] }) {
  const order = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"];
  const used = new Set(cars.flatMap((c) => c.stints.map((s) => s.compound)));
  return (
    <div className="key" style={{ color: QUIET, marginTop: 12 }}>
      {order
        .filter((c) => used.has(c))
        .map((c) => (
          <span key={c}>
            <i style={{ background: compoundOnDark(c), borderRadius: 0 }} />
            {capital(c === "WET" ? "full wet" : c.toLowerCase())}
          </span>
        ))}
      {used.has(null) && (
        <span>
          <i style={{ background: compoundOnDark(null), borderRadius: 0 }} />
          Not recorded
        </span>
      )}
      <span>Numbers are laps on the set</span>
    </div>
  );
}
