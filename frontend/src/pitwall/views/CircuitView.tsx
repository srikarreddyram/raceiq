/**
 * Circuits: the track, and the few things about it that change a strategy.
 * Opens on the circuit of the race weekend you're working on.
 *
 * The map and corner speeds come from one real lap, and are labelled with its
 * season: corner speeds, and whether DRS exists at all, belong to a set of
 * regulations, not to the circuit forever.
 */

import { useEffect, useState, type ReactNode } from "react";
import { api } from "../../api/client";
import type { Circuit, CircuitMap, CircuitProfile } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, How, Masthead, Section, Skeleton } from "../../design/primitives";
import { pct, signed } from "../../lib/names";
import { TrackMap } from "../components/TrackMap";
import { useWeekend } from "../WeekendContext";

function CircuitSelect({ circuits, value, onChange }: { circuits: Circuit[]; value: string; onChange: (id: string) => void }) {
  const { races, season } = useWeekend();
  const thisYear = [...(races.data ?? [])].sort((a, b) => a.round - b.round);
  const ids = new Set(thisYear.map((r) => r.circuit_id));
  const rest = circuits.filter((c) => !ids.has(c.circuit_id)).sort((a, b) => a.name.localeCompare(b.name));
  return (
    <select className="ctl" value={value} onChange={(e) => onChange(e.target.value)}>
      <optgroup label={`${season ?? ""} calendar`}>
        {thisYear.map((r) => (
          <option key={r.race_id} value={r.circuit_id}>
            {r.circuit_name}
          </option>
        ))}
      </optgroup>
      <optgroup label="Not on it this year">
        {rest.map((c) => (
          <option key={c.circuit_id} value={c.circuit_id}>
            {c.name}
          </option>
        ))}
      </optgroup>
    </select>
  );
}

function Facts({ rows }: { rows: [string, ReactNode, ReactNode?][] }) {
  return (
    <table className="t">
      <tbody>
        {rows.map(([k, v, note]) => (
          <tr key={k}>
            <td>{k}</td>
            <td className="wrap" style={{ fontWeight: 700 }}>
              {v}
              {note && (
                <div className="sub" style={{ fontSize: 14 }}>
                  {note}
                </div>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ForStrategy({ p, map }: { p: CircuitProfile; map: CircuitMap | null }) {
  const races = p.prior_races_at_circuit;
  const wear = map?.tyre_stress_index;
  return (
    <Section title="What it means for strategy">
      <Facts
        rows={[
          [
            "Races with a safety car",
            p.historical_sc_rate == null ? "No history" : pct(p.historical_sc_rate),
            races ? `${Math.round((p.historical_sc_rate ?? 0) * races)} of ${races} since 2018` : undefined,
          ],
          ["A pit stop costs", map ? `${map.pit_lane_delta.toFixed(1)} s` : "–"],
          [
            "Tyre wear",
            wear == null ? "–" : Math.abs(wear) < 0.01 ? "Average" : wear > 0 ? "Hard on tyres" : "Easy on tyres",
            wear == null ? undefined : `${signed(wear, 3)} s per lap against the average circuit`,
          ],
          ["Usual track temperature", p.circuit_baseline_track_temp == null ? "–" : `${p.circuit_baseline_track_temp.toFixed(0)} °C`],
        ]}
      />
    </Section>
  );
}

function TheLap({ map }: { map: CircuitMap }) {
  const speeds = [map.sector1_avg_speed, map.sector2_avg_speed, map.sector3_avg_speed];
  return (
    <Section title="The lap">
      <Facts
        rows={[
          ["Length", `${(map.lap_length_m / 1000).toFixed(3)} km`],
          ["Corners", map.corner_count, `${map.slow_corner_count} slow, ${map.medium_corner_count} medium, ${map.fast_corner_count} fast`],
          ["Not flat out for", pct(map.downforce_demand_index), "the more, the more downforce pays"],
          ["Braking", `${map.total_braking_distance_m.toFixed(0)} m a lap`],
          ["Climb from lowest to highest", `${map.elevation_range_m.toFixed(0)} m`],
          ["Average speed by sector", speeds.map((v) => (v == null ? "–" : v.toFixed(0))).join(" / "), "km/h"],
          ...(map.drs_zone_total_length_m != null ? ([["DRS", `${map.drs_zone_total_length_m.toFixed(0)} m a lap`]] as [string, ReactNode][]) : []),
        ]}
      />
    </Section>
  );
}

export function CircuitView() {
  const { race } = useWeekend();
  const circuits = useAsync(() => api.circuits(), []);
  const [selected, setSelected] = useState("");
  useEffect(() => {
    if (!selected && race) setSelected(race.circuit_id);
  }, [race, selected]);

  const profile = useAsync(() => api.circuitProfile(selected), [selected], Boolean(selected));
  const map = useAsync(() => api.circuitMap(selected), [selected], Boolean(selected));
  const p = profile.data?.circuit_id === selected ? profile.data : null;
  const m = map.data?.circuit_id === selected ? map.data : null;
  const place = p ? [...new Set([p.locality, p.country])].join(", ") : "";

  return (
    <div>
      <Masthead title={p?.name ?? " "}>{place && `${place}.`}</Masthead>
      {circuits.data && (
        <div className="controls">
          <Field label="Circuit">
            <CircuitSelect circuits={circuits.data} value={selected} onChange={setSelected} />
          </Field>
        </div>
      )}
      {(circuits.error || profile.error) && <ErrorState message={(circuits.error || profile.error)!} />}
      {!p && profile.loading && <Skeleton heights={[460, 200]} />}

      {p && (
        <div className="split wide-left" style={{ marginTop: 28, alignItems: "start" }}>
          <div>
            {m ? (
              <>
                <TrackMap map={m} />
                <p className="note" style={{ marginTop: 10 }}>
                  Drawn from a real lap in {m.reference_season}. {m.drs_zones ? "Those rules had DRS; the 2026 rules don't." : m.reference_season >= 2026 ? "There's no DRS under the 2026 rules." : ""}
                </p>
              </>
            ) : map.error ? (
              <Empty>There's no lap telemetry for this circuit, so there's no map.</Empty>
            ) : (
              <Skeleton heights={[460]} />
            )}
          </div>
          <div className="beside">
            <ForStrategy p={p} map={m} />
            {m && <TheLap map={m} />}
            <How title="Where these come from">
              <p>
                The safety-car rate counts races here since 2018 and is what the simulation draws from when it weighs up waiting for one. Tyre
                wear is how fast lap times fall away within a stint, against the average circuit. It's context: the plan uses wear measured per
                compound instead.
              </p>
            </How>
          </div>
        </div>
      )}
    </div>
  );
}
