/**
 * The wet-race plan (race_plan/wet.py). When rain is likely it leads the page
 * and the dry strip below becomes "if the track stays dry".
 *
 * It gives the calls teams have actually made on a wet track, measured,
 * rather than a simulated wet race the data can't support.
 */

import type { WetPlan } from "../../api/types";
import { How, Section, Tyre } from "../../design/primitives";
import { C, compoundColor } from "../../design/tokens";

const pct = (v: number | null) => (v == null ? "?" : `${Math.round(v * 100)}%`);

/** Chance of rain, hour by hour from the start. */
function RainHours({ plan }: { plan: WetPlan }) {
  if (!plan.hourly.length) return null;
  return (
    <div role="img" aria-label={plan.hourly.map((h, i) => `${i === 0 ? "start" : `plus ${i} hours`}: ${pct(h.rain_probability)}`).join(", ")} style={{ display: "flex", gap: 4, alignItems: "flex-end" }}>
      {plan.hourly.map((h, i) => (
        <div key={h.hour_utc} style={{ width: 62, textAlign: "center" }}>
          <div style={{ fontWeight: 700 }}>{pct(h.rain_probability)}</div>
          <div style={{ height: 70, display: "flex", alignItems: "flex-end", borderBottom: `1px solid ${C.ink}` }}>
            <div style={{ width: "100%", height: `${(h.rain_probability ?? 0) * 100}%`, background: compoundColor("WET") }} />
          </div>
          <div className="sub" style={{ fontSize: 13 }}>
            {i === 0 ? "Start" : `+${i} h`}
            <br />
            {h.rain_mm == null ? "" : `${h.rain_mm.toFixed(1)} mm`}
          </div>
        </div>
      ))}
    </div>
  );
}

export function WetPlanSection({ plan }: { plan: WetPlan }) {
  const tyre = plan.start_tyre === "WET" ? "full wets" : "intermediates";
  const intro =
    plan.source === "measured"
      ? "This race was wet."
      : plan.source === "override"
        ? "You've asked for a wet race."
        : `${pct(plan.chance_at_start)} chance of rain at the start and ${pct(plan.chance_during)} at some point in the race${plan.source === "typical" ? ", going by past weather here" : ""}.`;
  return (
    <div style={plan.leads ? { marginBottom: 40 } : undefined}>
      <Section title={plan.leads ? `Rain likely: start on ${tyre}` : `If it rains, go to ${tyre}`} lede={intro}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "24px 56px" }}>
          <div style={{ display: "flex", gap: 14, flex: "2 1 520px" }}>
            <Tyre compound={plan.start_tyre} size={38} />
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 280px), 1fr))", gap: "18px 40px", flex: 1 }}>
              {plan.calls.map((c) => (
                <div key={c.title}>
                  <h3>{c.title}</h3>
                  <p style={{ color: C.ink2, marginTop: 2 }}>{c.text.replace(/\s*—\s*/g, ", ")}</p>
                </div>
              ))}
            </div>
          </div>
          <RainHours plan={plan} />
        </div>
        <How title="Why these are calls and not a simulation">
          <p>
            Only about twenty races since 2018 were run mostly on wet-weather tyres. That's too few to fit wet pace and wear the way the dry
            plan is fitted, and an hourly forecast can't say which laps will be wet. So these are the calls teams have really made, measured
            across every wet race in the data. Which plan to run is decided on the day, by looking at the track.
          </p>
        </How>
      </Section>
    </div>
  );
}
