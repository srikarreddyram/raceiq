/**
 * What kind of car is it: eight traits inferred from its races this season
 * (car_profiles/), each with its 95% range.
 *
 * Every row has its own scale because the units differ. The grey band is the
 * spread of the whole grid and the tick its average; the dot and line are this
 * car and its range. A trait is only drawn in the team's colour when that
 * range clears the grid's average. Most don't, and staying grey is the honest
 * way to show it, rather than ranking noise.
 */

import { useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import type { CarCharacteristic, CarProfile } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, How, Section, Skeleton } from "../../design/primitives";
import { C } from "../../design/tokens";
import { count, roundOf, signed } from "../../lib/names";
import { ACCENT, AXIS_LINE, AXIS_TICK, GRID_STROKE, TOOLTIP_STYLE, everyNth, niceAxis } from "../components/chartStyle";
import type { TeamSelection } from "../components/TeamPicker";

/** The traits in the words you'd use to describe a car, and what the number is. */
const TRAITS: Record<string, { name: string; what: string }> = {
  tyre_warmup_rate: { name: "Tyre warm-up", what: "Pace on the first three laps of a stint against laps 4 to 10. Lower gets its tyres working sooner." },
  cold_tyre_pace_loss: { name: "Out-lap", what: "Seconds lost on the lap out of the pits against the lap after it, pit exit included. Lower is better." },
  downforce_proxy: { name: "Middle-sector bias", what: "Pace in sector 2 against sectors 1 and 3. Below zero is relatively stronger in sector 2, often the twisty one." },
  degradation_vs_field: { name: "Tyre wear", what: "How fast lap times fall away in a stint, against the field in the same race. Lower is kinder to its tyres." },
  safety_car_restart_pace: { name: "Safety-car restarts", what: "Pace on the first lap after a safety car against its own normal pace. Lower switches its tyres back on faster." },
  undercut_vulnerability: { name: "Places lost at a stop", what: "Positions lost from the lap of a stop to three laps later." },
  tyre_temp_sensitivity: { name: "Trouble in the heat", what: "Whether its tyre wear gets worse, against the field, when the track is hot. Above zero means yes." },
  aero_sensitivity: { name: "Trouble in the wind", what: "Whether its lap times get more erratic when it's windy. Above zero means yes." },
};
const nameOf = (c: CarCharacteristic) => TRAITS[c.key]?.name ?? c.label;

const digitsOf = (c: CarCharacteristic) => (c.unit === "s/lap" ? 3 : 2);
const unitOf = (c: CarCharacteristic) => ({ "s/lap": "s per lap", s: "s", places: "places", r: "correlation" })[c.unit] ?? c.unit;

/** Does this car's range clear the grid's average? */
const isDistinct = (c: CarCharacteristic) =>
  c.ci95 != null && c.field_mean != null && (c.ci95[0] > c.field_mean || c.ci95[1] < c.field_mean);

function verdict(c: CarCharacteristic): string {
  if (c.value == null) return "Not enough laps";
  if (!isDistinct(c)) return "Can't tell it from the field";
  if (c.rank != null) return c.rank === 1 ? `Best of ${c.teams_ranked}` : `${c.rank} of ${c.teams_ranked}`;
  return c.value > (c.field_mean ?? 0) ? "Above the field" : "Below the field";
}

function TraitRow({ c, active, onSelect }: { c: CarCharacteristic; active: boolean; onSelect: () => void }) {
  const values = [c.field_min, c.field_max, c.value, ...(c.ci95 ?? [])].filter((v): v is number => v != null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const at = (v: number) => `${2 + ((v - lo) / (hi - lo || 1)) * 96}%`;
  const wide = (a: number, b: number) => `${((b - a) / (hi - lo || 1)) * 96}%`;
  const distinct = isDistinct(c);
  const colour = distinct ? ACCENT : C.ink3;
  return (
    <tr className={active ? "pick on" : "pick"} onClick={onSelect} style={active ? { background: C.wash } : undefined}>
      <td style={{ paddingLeft: 10 }}>
        <button type="button" className="link" style={{ textDecoration: "none", fontWeight: "inherit" }} aria-pressed={active}>
          {nameOf(c)}
        </button>
        <div className="phone-only sub" style={{ fontSize: 13 }}>
          {verdict(c)}
        </div>
      </td>
      <td style={{ width: "42%", minWidth: 120 }}>
        <div style={{ position: "relative", height: 20 }} aria-hidden>
          {c.field_min != null && c.field_max != null && (
            <span style={{ position: "absolute", left: at(c.field_min), width: wide(c.field_min, c.field_max), top: 5, height: 10, background: active ? "#dcdce2" : C.rule }} />
          )}
          {c.field_mean != null && <span style={{ position: "absolute", left: at(c.field_mean), top: 1, height: 18, width: 2, marginLeft: -1, background: C.ink }} />}
          {c.ci95 && <span style={{ position: "absolute", left: at(c.ci95[0]), width: wide(c.ci95[0], c.ci95[1]), top: 9, height: 2, background: colour }} />}
          {c.value != null && (
            <span style={{ position: "absolute", left: at(c.value), top: 4, width: 12, height: 12, marginLeft: -6, borderRadius: "50%", background: colour, border: `2px solid ${C.paper}` }} />
          )}
        </div>
      </td>
      <td>{signed(c.value, digitsOf(c))}</td>
      <td className={distinct ? "l wrap not-phone" : "l wrap sub not-phone"} style={{ fontWeight: distinct ? 700 : 400 }}>
        {verdict(c)}
      </td>
    </tr>
  );
}

/** How the estimate settled as races went by. */
function Trajectory({ c, minRaces }: { c: CarCharacteristic; minRaces: number }) {
  // Scaled to the estimates from `minRaces` on. After two races the range can
  // be ten times the season's settled spread and would flatten everything else.
  const settled = c.trajectory.filter((p) => p.n >= minRaces);
  const extent = (settled.length ? settled : c.trajectory).flatMap((p) => [p.value, ...(p.ci95 ?? [])].filter((v): v is number => v != null));
  if (c.field_mean != null) extent.push(c.field_mean);
  const axis = extent.length ? niceAxis(Math.min(...extent), Math.max(...extent), 5) : niceAxis(-1, 1, 4);
  const data = c.trajectory.map((p) => ({ race: roundOf(p.race_id), value: p.value, band: p.ci95 ?? undefined }));
  return (
    <ResponsiveContainer width="100%" height={250}>
      <ComposedChart data={data} margin={{ top: 8, right: 4, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={GRID_STROKE} vertical={false} />
        <XAxis dataKey="race" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} interval={everyNth(data.length, 9)} />
        <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={46} domain={axis.domain} ticks={axis.ticks} allowDataOverflow tickFormatter={(v: number) => signed(v, axis.digits)} />
        {c.field_mean != null && <ReferenceLine y={c.field_mean} stroke={C.ink} />}
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(value, name) =>
            name === "band" && Array.isArray(value)
              ? [`${signed(Number(value[0]), digitsOf(c))} to ${signed(Number(value[1]), digitsOf(c))}`, "95% range"]
              : [signed(Number(value), digitsOf(c)), "Estimate"]
          }
          labelFormatter={(label) => `After ${label}`}
        />
        <Area dataKey="band" stroke="none" fill={ACCENT} fillOpacity={0.16} isAnimationActive={false} connectNulls />
        <Line dataKey="value" stroke={ACCENT} strokeWidth={2.5} dot={false} isAnimationActive={false} connectNulls />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/** For the heat trait, the races themselves say more than the running correlation. */
function HeatScatter({ profile }: { profile: CarProfile }) {
  const points = profile.tyre_window.filter((p) => p.track_temp != null && p.degradation_vs_field != null);
  if (!points.length) return <Empty>No race this season has both a track temperature and a wear reading.</Empty>;
  const xAxis = niceAxis(Math.min(...points.map((p) => p.track_temp!)), Math.max(...points.map((p) => p.track_temp!)), 5);
  const yAxis = niceAxis(Math.min(...points.map((p) => p.degradation_vs_field!), 0), Math.max(...points.map((p) => p.degradation_vs_field!), 0), 5);
  return (
    <ResponsiveContainer width="100%" height={250}>
      <ScatterChart margin={{ top: 8, right: 14, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={GRID_STROKE} />
        <XAxis type="number" dataKey="track_temp" domain={xAxis.domain} ticks={xAxis.ticks} tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} tickFormatter={(v: number) => `${v} °C`} />
        <YAxis type="number" dataKey="degradation_vs_field" domain={yAxis.domain} ticks={yAxis.ticks} tick={AXIS_TICK} axisLine={false} tickLine={false} width={46} tickFormatter={(v: number) => signed(v, yAxis.digits)} />
        <ReferenceLine y={0} stroke={C.ink} />
        <Tooltip
          cursor={false}
          content={({ payload }) => {
            const p = payload?.[0]?.payload;
            return p ? (
              <div className="tip">
                <b>{p.race_name}</b>
                Track {p.track_temp.toFixed(0)} °C, wear {signed(p.degradation_vs_field, 3)} s per lap against the field
              </div>
            ) : null;
          }}
        />
        <Scatter data={points} fill={ACCENT} stroke={C.paper} strokeWidth={1.5} isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function CarProfileSection({ team }: { team: TeamSelection }) {
  const profile = useAsync(() => api.carProfile(team.teamId, team.season), [team.teamId, team.season], team.ready);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const data = profile.data;

  if (profile.error) return <ErrorState message={profile.error} />;
  if (!data || profile.loading) return <Skeleton heights={[340]} />;

  const distinct = data.characteristics.filter(isDistinct);
  // What the data can actually say goes first.
  const rows = [...distinct, ...data.characteristics.filter((c) => !isDistinct(c))];
  const selected = data.characteristics.find((c) => c.key === selectedKey) ?? rows[0];
  const early = data.races_observed < data.min_races_for_confidence;
  const lede = early
    ? `Only ${data.races_observed} race${data.races_observed === 1 ? "" : "s"} so far, so treat all of this as a guess.`
    : distinct.length === 0
      ? `After ${data.races_observed} races, nothing here separates this car from the rest of the grid.`
      : `After ${data.races_observed} races, the data can separate this car from the field on ${count(distinct.length)} of ${count(data.characteristics.length)} traits.`;

  return (
    <Section title="What kind of car it is" lede={lede} id="characteristics">
      <div className="split wide-left" style={{ alignItems: "start", rowGap: 28 }}>
        <div>
          <div className="t-wrap">
            <table className="t">
              <thead>
                <tr>
                  <th style={{ paddingLeft: 10 }}>Trait</th>
                  <th className="l">This car and the grid</th>
                  <th>Reading</th>
                  <th className="l not-phone">So</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
                  <TraitRow key={c.key} c={c} active={c.key === selected?.key} onSelect={() => setSelectedKey(c.key)} />
                ))}
              </tbody>
            </table>
          </div>
          <div className="key" style={{ marginTop: 12 }}>
            <span>
              <i style={{ background: C.ink3 }} /> This car, with its 95% range
            </span>
            <span>
              <span aria-hidden style={{ width: 2, height: 15, background: C.ink }} /> Grid average
            </span>
            <span>
              <span aria-hidden style={{ width: 20, height: 10, background: C.rule }} /> Whole grid
            </span>
          </div>
        </div>
        {selected && (
          <div>
            <h3>
              {nameOf(selected)}
              {selected.key === "tyre_temp_sensitivity" ? ": each race" : `, race by race (${unitOf(selected)})`}
            </h3>
            <p style={{ color: C.ink2, margin: "2px 0 10px", maxWidth: "52ch" }}>{TRAITS[selected.key]?.what ?? selected.description}</p>
            {selected.key === "tyre_temp_sensitivity" ? <HeatScatter profile={data} /> : <Trajectory c={selected} minRaces={data.min_races_for_confidence} />}
            {selected.key !== "tyre_temp_sensitivity" && (
              <p className="note" style={{ marginTop: 6 }}>
                The black line is the grid average. The band is the 95% range, which narrows as races add up.
              </p>
            )}
          </div>
        )}
      </div>
      <How title="What isn't here">
        <p>
          These are inferred from lap times. Engineering facts such as downforce philosophy or setup sensitivity come from technical journalism
          that this project doesn't ingest, so they're left out rather than made up.
        </p>
      </How>
    </Section>
  );
}
