/**
 * Cars: one page per team and season. Where the car makes its lap time, what
 * the data can say about its character, and how it treats its tyres.
 *
 * The map puts every team on two axes: speed-trap km/h against the field and
 * race pace against the field. The chosen team is the only coloured mark; the
 * rest are grey and named, so nobody has to tell eleven liveries apart.
 */

import { useMemo } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import type { SpeedProfile, TeamSpeed } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Fig, Figures, How, Masthead, Section, Skeleton } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { accentVars, teamAccent } from "../../design/theme";
import { C, svgText } from "../../design/tokens";
import { roundOf, signed, teamName } from "../../lib/names";
import { AXIS_LINE, AXIS_TICK, GRID_STROKE, TOOLTIP_STYLE, everyNth, niceAxis } from "../components/chartStyle";
import { TeamPicker, useTeamSelection } from "../components/TeamPicker";
import { CarProfileSection } from "./CarProfileView";
import { TyreSection } from "./TyreView";

type Label = { x: number; y: number; anchor: "start" | "end" | "middle" };
type Box = { x0: number; x1: number; y0: number; y1: number };
const hit = (a: Box, b: Box) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

/** Put each name beside its dot, on whichever side is on the chart and free of other names and dots. */
function placeLabels(points: { id: string; text: string; x: number; y: number }[], left: number, right: number): Map<string, Label> {
  const taken: Box[] = points.map((p) => ({ x0: p.x - 8, x1: p.x + 8, y0: p.y - 8, y1: p.y + 8 }));
  const out = new Map<string, Label>();
  points.forEach((p, i) => {
    const w = p.text.length * 7.4;
    const options: Label[] = [
      { x: p.x + 12, y: p.y + 5, anchor: "start" },
      { x: p.x - 12, y: p.y + 5, anchor: "end" },
      { x: p.x, y: p.y - 13, anchor: "middle" },
      { x: p.x, y: p.y + 24, anchor: "middle" },
      { x: p.x + 10, y: p.y - 11, anchor: "start" },
      { x: p.x + 10, y: p.y + 21, anchor: "start" },
    ];
    const box = (l: Label): Box => {
      const x0 = l.anchor === "start" ? l.x : l.anchor === "end" ? l.x - w : l.x - w / 2;
      return { x0, x1: x0 + w, y0: l.y - 12, y1: l.y + 4 };
    };
    const fits = options.filter((l) => box(l).x0 >= left && box(l).x1 <= right);
    const best = fits.find((l) => !taken.some((t, j) => j !== i && hit(box(l), t))) ?? fits[0] ?? options[0];
    taken.push(box(best));
    out.set(p.id, best);
  });
  return out;
}

function SpeedMap({ W, data, teamId }: { W: number; data: SpeedProfile; teamId: string }) {
  const small = W < 520;
  const H = small ? 400 : 470;
  const pad = { l: small ? 46 : 58, r: small ? 6 : 24, t: 14, b: 48 };
  const xAxis = niceAxis(Math.min(...data.teams.map((t) => t.top_speed_delta_kph), -2) - 0.5, Math.max(...data.teams.map((t) => t.top_speed_delta_kph), 2) + 0.5, small ? 3 : 6);
  const yAxis = niceAxis(Math.min(...data.teams.map((t) => t.pace_delta_s), -0.4) - 0.1, Math.max(...data.teams.map((t) => t.pace_delta_s), 0.4) + 0.1, 6);
  const x = (v: number) => pad.l + ((v - xAxis.domain[0]) / (xAxis.domain[1] - xAxis.domain[0])) * (W - pad.l - pad.r);
  // Quicker (a negative gap) plots up.
  const y = (v: number) => pad.t + ((v - yAxis.domain[0]) / (yAxis.domain[1] - yAxis.domain[0])) * (H - pad.t - pad.b);
  const points = data.teams.map((t) => ({ id: t.team_id, text: teamName(t.team_id), x: x(t.top_speed_delta_kph), y: y(t.pace_delta_s) }));
  const labels = placeLabels([...points].sort((a, b) => (a.id === teamId ? -1 : b.id === teamId ? 1 : a.y - b.y)), pad.l + 4, W);

  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label="Straight-line speed against race pace for every team">
      {xAxis.ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={pad.t} y2={H - pad.b} stroke={t === 0 ? C.edge : C.rule} strokeWidth={t === 0 ? 2 : 1} />
          <text x={x(t)} y={H - pad.b + 18} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
            {t === 0 ? "Field" : signed(t, xAxis.digits)}
          </text>
        </g>
      ))}
      {yAxis.ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? C.edge : C.rule} strokeWidth={t === 0 ? 2 : 1} />
          <text x={pad.l - 10} y={y(t) + 5} textAnchor="end" fill={C.ink3} style={svgText(13)}>
            {t === 0 ? "Field" : `${signed(t, yAxis.digits)} s`}
          </text>
        </g>
      ))}
      {points.map((p) => {
        const on = p.id === teamId;
        const label = labels.get(p.id)!;
        return (
          <g key={p.id}>
            <circle cx={p.x} cy={p.y} r={on ? 8 : 6} fill={on ? "var(--rq-accent)" : C.mark} stroke={C.paper} strokeWidth={2} />
            <text x={label.x} y={label.y} textAnchor={label.anchor} fill={on ? C.ink : C.ink2} style={svgText(on ? 15 : 14, on ? 700 : 400)}>
              {p.text}
            </text>
          </g>
        );
      })}
      <text x={(pad.l + W - pad.r) / 2} y={H - 5} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
        Speed trap against the field, km/h
      </text>
    </svg>
  );
}

function TrapByRace({ team }: { team: TeamSpeed }) {
  const bars = useMemo(() => team.by_race.map((r) => ({ race: roundOf(r.race_id), delta: r.trap_delta_kph, circuit: r.circuit_name, kph: r.trap_kph })), [team]);
  const axis = niceAxis(Math.min(0, ...bars.map((b) => b.delta)), Math.max(0, ...bars.map((b) => b.delta)), 4);
  return (
    <ResponsiveContainer width="100%" height={210}>
      <BarChart data={bars} margin={{ top: 8, right: 0, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={GRID_STROKE} vertical={false} />
        <XAxis dataKey="race" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} interval={everyNth(bars.length, 9)} />
        <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={34} ticks={axis.ticks} domain={axis.domain} tickFormatter={(v: number) => signed(v, axis.digits)} />
        <ReferenceLine y={0} stroke={C.ink} />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          cursor={{ fill: C.wash }}
          labelFormatter={(_, payload) => payload?.[0]?.payload?.circuit ?? ""}
          formatter={(v, _n, item) => [`${signed(Number(v), 1)} km/h (${item?.payload?.kph} at the trap)`, "Against the field"]}
        />
        <Bar dataKey="delta" isAnimationActive={false}>
          {bars.map((b) => (
            <Cell key={b.race} fill={b.delta >= 0 ? "var(--rq-accent)" : C.mark} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function SpeedSection({ season, teamId }: { season: number; teamId: string }) {
  const speed = useAsync(() => api.speed(season), [season], season >= 2023);
  const data = speed.data?.season === season ? speed.data : null;
  const team = data?.teams.find((t) => t.team_id === teamId);
  const title = "Where the lap time comes from";

  if (season < 2023) {
    return (
      <Section title={title}>
        <Empty>Speed-trap data starts in 2023. Pick a later season to see this.</Empty>
      </Section>
    );
  }
  if (speed.error) return <ErrorState message={speed.error} />;
  if (!data) return <Skeleton heights={[440]} />;

  return (
    <Section title={title} lede="Up is quicker over a race lap; right is quicker on the straights.">
      <div className="split wide-left" style={{ alignItems: "start", rowGap: 28 }}>
        <Sized>{(w) => <SpeedMap W={w} data={data} teamId={teamId} />}</Sized>
        {team ? (
          <div>
            <Figures small>
              <Fig value={signed(team.pace_delta_s, 2)} unit="s a lap" label="Race pace against the field" />
              <Fig value={signed(team.top_speed_delta_kph, 1)} unit="km/h" label="Speed trap against the field" />
            </Figures>
            <p style={{ marginTop: 16, fontSize: 16, maxWidth: "56ch" }}>{team.reading.split(" 2026 cars have ")[0]}</p>
            <h3 style={{ marginTop: 24 }}>Speed trap, race by race</h3>
            <TrapByRace team={team} />
            <How>
              <p>
                {data.races} races, green-flag laps only, and each race compared with itself so circuits cancel out.
                {team.top_speed_ci95 &&
                  ` The 95% range on this car's speed-trap gap is ${signed(team.top_speed_ci95[0], 1)} to ${signed(team.top_speed_ci95[1], 1)} km/h.`}
              </p>
              <p>
                Top speed is power against drag, and nobody publishes the power on its own.
                {season >= 2026 && " In 2026 it's also about when a car spends its battery, with active aero, a near-even split between engine and electric power, and no DRS."}
              </p>
            </How>
          </div>
        ) : (
          <Empty>No speed-trap laps for this team in {season}.</Empty>
        )}
      </div>
    </Section>
  );
}

export function CarView() {
  const team = useTeamSelection();
  return (
    <div style={accentVars(teamAccent(team.teamId || null))}>
      <Masthead
        title={
          <>
            <span className="flash" aria-hidden />
            {team.teamName || " "} <span style={{ color: C.ink3 }}>{team.season}</span>
          </>
        }
      />
      <TeamPicker state={team} />
      {team.error && <ErrorState message={team.error} />}
      {team.ready ? (
        <>
          <SpeedSection season={team.season} teamId={team.teamId} />
          <CarProfileSection team={team} />
          <TyreSection team={team} />
        </>
      ) : (
        !team.error && <Skeleton heights={[440, 300]} />
      )}
    </div>
  );
}
