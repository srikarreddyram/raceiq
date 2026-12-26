/** The race from start to finish: each run of green laps, and each interruption between them. */

import type { RaceReport } from "../../api/types";
import { How, Section } from "../../design/primitives";

const NAME = { green: "Racing", sc: "Safety car", vsc: "Virtual safety car", red: "Red flag" } as const;

export function RacePhases({ r }: { r: RaceReport }) {
  if (r.phases.length < 2) return null;
  const surname = (id: string) => r.cars.find((c) => c.driver_id === id)?.surname ?? id;
  return (
    <Section id="phases" title="How it unfolded" lede="Long green runs are split into parts of about 16 laps.">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Laps</th>
              <th className="l">What it was</th>
              <th className="l">Led at the end</th>
              <th className="l">Quickest on equal tyres</th>
              <th>Passes</th>
              <th>Stops</th>
              <th className="l">Dropped out</th>
            </tr>
          </thead>
          <tbody>
            {r.phases.map((p) => (
              <tr key={p.from} className={p.kind === "green" ? undefined : "sub"}>
                <td style={{ fontWeight: 700 }}>{p.from === p.to ? p.from : `${p.from}–${p.to}`}</td>
                <td className="l">
                  <span className="named">
                    {p.kind !== "green" && <i style={{ width: 14, height: 14, background: p.kind === "red" ? "#F9CFCD" : "#FFF1C2" }} />}
                    {NAME[p.kind]}
                  </span>
                </td>
                <td className="l">{p.leader ? surname(p.leader) : "–"}</td>
                <td className="l">
                  {p.quickest.length ? p.quickest.map(surname).join(", ") : <span className="sub">{p.kind === "green" ? "Too close to call" : "–"}</span>}
                  {p.quickest_by != null && <span className="sub"> by {p.quickest_by.toFixed(2)} s a lap</span>}
                </td>
                <td className={p.passes ? undefined : "sub"}>{p.passes}</td>
                <td className={p.stops ? undefined : "sub"}>{p.stops}</td>
                <td className="l wrap">{p.out.length ? p.out.map(surname).join(", ") : <span className="sub">–</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <How>
        <p>
          Quickest compares race pace within the phase, with tyres and fuel taken out. Where two or three cars are named, their pace can't be told
          apart; more than three, or too few clean laps, and nobody is. Passes don't include lap 1.
        </p>
      </How>
    </Section>
  );
}
