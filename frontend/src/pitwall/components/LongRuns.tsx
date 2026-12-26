/**
 * Practice long runs (race_plan/long_runs.py): Friday's race simulations per
 * driver and team.
 *
 * One driver is highlighted, the weekend's driver unless another is clicked.
 * Everyone else is grey and compound is the only other colour, so the charts
 * never ask anyone to tell sixteen liveries apart.
 *
 * It ends with what the plan really takes from practice, because pace and
 * team-by-team degradation on a Friday were measured and don't predict Sunday.
 */

import { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { LongRuns } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, How, KeyItem, Section, Skeleton, Tabs } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { C, compoundColor, svgText } from "../../design/tokens";
import { capital, signed, teamName } from "../../lib/names";
import { niceAxis } from "./chartStyle";

/** Every driver's push laps on one row, quickest at the top. */
function PaceStrip({ W, data, highlight, onPick }: { W: number; data: LongRuns; highlight: string; onPick: (code: string) => void }) {
  const rowH = 25;
  const small = W < 480;
  const pad = { l: small ? 42 : 46, r: small ? 98 : 150, t: 24, b: 26 };
  const H = pad.t + rowH * data.drivers.length + pad.b;
  const times = data.laps.map((l) => l.lap_time);
  const lo = Math.min(...times) - 0.2;
  const hi = Math.max(...times) + 0.2;
  const x = (t: number) => pad.l + ((t - lo) / (hi - lo)) * (W - pad.l - pad.r);
  const ticks = niceAxis(lo, hi, small ? 4 : 5).ticks.filter((t) => t >= lo && t <= hi);
  const lapsBy = useMemo(() => {
    const m = new Map<string, LongRuns["laps"]>();
    for (const l of data.laps) m.set(l.code, [...(m.get(l.code) ?? []), l]);
    return m;
  }, [data]);
  const cols: [string, number][] = [
    ["Gap", W - (small ? 38 : 78)],
    ["Laps", W - (small ? 4 : 12)],
  ];

  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label="Push-lap times for each driver, quickest average first">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={pad.t - 4} y2={H - pad.b} stroke={C.rule} />
          <text x={x(t)} y={H - pad.b + 17} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
            {t} s
          </text>
        </g>
      ))}
      {cols.map(([label, cx]) => (
        <text key={label} x={cx} y={pad.t - 9} textAnchor="end" fill={C.ink3} style={svgText(13, 600)}>
          {label}
        </text>
      ))}
      {data.drivers.map((d, i) => {
        const y = pad.t + i * rowH + rowH / 2;
        const on = d.code === highlight;
        return (
          <g key={d.code} onClick={() => onPick(d.code)} style={{ cursor: "pointer" }}>
            <rect x={0} y={y - rowH / 2} width={W} height={rowH} fill={on ? "var(--rq-tint)" : "transparent"} />
            <text x={small ? 2 : 6} y={y + 5} fill={d.ranked ? C.ink : C.ink3} style={svgText(14, on ? 700 : 400)}>
              {d.code}
            </text>
            <line x1={x(d.mean_lap)} x2={x(d.mean_lap)} y1={y - 9} y2={y + 9} stroke={C.ink} strokeWidth={2} />
            {(lapsBy.get(d.code) ?? []).map((l, k) => (
              <circle key={k} cx={x(l.lap_time)} cy={y} r={4} fill={compoundColor(l.compound)} stroke={C.paper} strokeWidth={1}>
                <title>{`${d.code}, ${l.lap_time.toFixed(3)} s, ${(l.compound ?? "unknown").toLowerCase()}${l.tyre_age == null ? "" : `, ${l.tyre_age} laps old`}, ${l.session}`}</title>
              </circle>
            ))}
            <text x={cols[0][1]} y={y + 5} textAnchor="end" fill={d.ranked ? C.ink : C.ink3} style={svgText(14, on ? 700 : 400)}>
              {i === 0 ? d.mean_lap.toFixed(3) : signed(d.gap, 3)}
            </text>
            <text x={cols[1][1]} y={y + 5} textAnchor="end" fill={C.ink3} style={svgText(14)}>
              {d.push_laps}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Lap time against tyre age, one line per run. */
function RunLines({ W, data, highlight }: { W: number; data: LongRuns; highlight: string }) {
  const H = W < 480 ? 300 : 380;
  const pad = { l: 40, r: 14, t: 14, b: 44 };
  const laps = data.laps.filter((l) => l.tyre_age != null);
  if (!laps.length) return <Empty>These laps have no tyre age recorded.</Empty>;
  const teamOf = data.drivers.find((d) => d.code === highlight)?.team_id;
  const ages = laps.map((l) => l.tyre_age as number);
  const times = laps.map((l) => l.lap_time);
  const aLo = Math.min(...ages) - 0.5;
  const aHi = Math.max(...ages) + 0.5;
  const tLo = Math.min(...times) - 0.15;
  const tHi = Math.max(...times) + 0.15;
  const x = (a: number) => pad.l + ((a - aLo) / (aHi - aLo)) * (W - pad.l - pad.r);
  const y = (t: number) => pad.t + ((tHi - t) / (tHi - tLo)) * (H - pad.t - pad.b);
  const inside = (lo: number, hi: number) => (t: number) => t >= lo && t <= hi;

  const runs = new Map<string, typeof laps>();
  for (const l of laps) {
    const key = `${l.code}|${l.session}|${l.run}`;
    runs.set(key, [...(runs.get(key) ?? []), l]);
  }
  const rank = (code: string) => (code === highlight ? 2 : data.drivers.find((d) => d.code === code)?.team_id === teamOf ? 1 : 0);
  const ordered = [...runs.entries()].sort(([a], [b]) => rank(a.split("|")[0]) - rank(b.split("|")[0]));

  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label="Lap time against tyre age for every long run">
      {niceAxis(tLo, tHi, 5).ticks.filter(inside(tLo, tHi)).map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke={C.rule} />
          <text x={0} y={y(t) + 5} fill={C.ink3} style={svgText(13)}>
            {t} s
          </text>
        </g>
      ))}
      {niceAxis(aLo, aHi, 6).ticks.filter(inside(aLo, aHi)).map((a) => (
        <text key={a} x={x(a)} y={H - pad.b + 18} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
          {a}
        </text>
      ))}
      {ordered.map(([key, run]) => {
        const who = rank(key.split("|")[0]);
        const pts = [...run].sort((a, b) => (a.tyre_age as number) - (b.tyre_age as number));
        const path = pts.map((p, i) => `${i ? "L" : "M"}${x(p.tyre_age as number)},${y(p.lap_time)}`).join(" ");
        return (
          <g key={key}>
            <path d={path} fill="none" stroke={who ? "var(--rq-accent)" : C.rule} strokeWidth={who === 2 ? 2.5 : who ? 1.8 : 1.4} strokeDasharray={who === 1 ? "5 4" : undefined} />
            {who > 0 &&
              pts.map((p, i) => (
                <circle key={i} cx={x(p.tyre_age as number)} cy={y(p.lap_time)} r={who === 2 ? 4.5 : 3.5} fill={compoundColor(p.compound)} stroke={C.paper} strokeWidth={1}>
                  <title>{`${p.code}, ${p.lap_time.toFixed(3)} s, ${(p.compound ?? "unknown").toLowerCase()}, ${p.tyre_age} laps old`}</title>
                </circle>
              ))}
          </g>
        );
      })}
      <text x={(pad.l + W - pad.r) / 2} y={H - 4} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
        Tyre age, laps
      </text>
    </svg>
  );
}

const degCell = (v: number | null) => (v == null ? <span className="sub">–</span> : signed(v, 3));

function Teams({ data, team }: { data: LongRuns; team: string | undefined }) {
  return (
    <Section title="Teams on the long runs">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Team</th>
              <th>Gap</th>
              <th>Laps</th>
              <th>Soft wear</th>
              <th>Medium</th>
              <th>Hard</th>
            </tr>
          </thead>
          <tbody>
            {data.teams.map((t, i) => (
              <tr key={t.team_id} className={[t.team_id === team && "on", !t.ranked && "sub"].filter(Boolean).join(" ") || undefined}>
                <td>
                  {teamName(t.team_id)} <span className="sub">{t.drivers.join(", ")}</span>
                </td>
                <td>{i === 0 ? "Quickest" : signed(t.gap, 3)}</td>
                <td className="sub">{t.push_laps}</td>
                <td>{degCell(t.deg_soft)}</td>
                <td>{degCell(t.deg_medium)}</td>
                <td>{degCell(t.deg_hard)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 12 }}>
        Wear is seconds lost per lap of tyre age, fuel removed. It tells you about Friday: which team wears its tyres hardest in practice hasn't
        predicted which one does in the race.
      </p>
    </Section>
  );
}

function PlanTakes({ data }: { data: LongRuns }) {
  return (
    <Section title="What the plan takes from practice">
      <table className="t">
        <thead>
          <tr>
            <th>Tyre wear, s per lap</th>
            <th>Practice</th>
            <th>History</th>
            <th>Plan uses</th>
          </tr>
        </thead>
        <tbody>
          {data.wear.map((w) => (
            <tr key={w.compound}>
              <td>{capital(w.compound.toLowerCase())}</td>
              <td>{w.practice == null ? <span className="sub">–</span> : w.practice.toFixed(3)}</td>
              <td>{w.history.toFixed(3)}</td>
              <td style={{ fontWeight: 700 }}>{w.used.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note" style={{ marginTop: 12 }}>
        {data.practice_in_plan
          ? "Only the whole field's wear goes into the plan, blended with this circuit's history. Who was quick on Friday doesn't."
          : "No practice long runs yet, so the plan uses history alone."}
      </p>
      <How title="The evidence">
        <p>{data.evidence.replace(/\s*—\s*/g, ", ")}</p>
      </How>
    </Section>
  );
}

export function LongRunsSection({ raceId, driverId }: { raceId: string; driverId: string }) {
  // null until the race's own default arrives: the session with the most
  // long-run laps. Pooling sessions mixes fuel loads and track conditions.
  const [session, setSession] = useState<string | null>(null);
  const first = useAsync(() => api.longRuns(raceId), [raceId], Boolean(raceId));
  useEffect(() => setSession(null), [raceId]);
  const chosen = session ?? first.data?.default_session ?? "";
  const runs = useAsync(
    () => (chosen === "" && first.data ? Promise.resolve(first.data) : api.longRuns(raceId, chosen || undefined)),
    [raceId, chosen, first.data],
    Boolean(raceId) && !first.loading,
  );
  const [picked, setPicked] = useState<string | null>(null);
  useEffect(() => setPicked(null), [raceId, driverId]);

  const title = "Practice long runs";
  if (first.loading || (runs.loading && !runs.data)) {
    return (
      <Section title={title}>
        <Skeleton heights={[360]} />
      </Section>
    );
  }
  const error = first.error ?? runs.error;
  if (error || !runs.data) {
    return (
      <Section title={title}>
        <Empty>{!error || /no practice/i.test(error) ? "Nobody has run in practice yet this weekend." : error}</Empty>
      </Section>
    );
  }

  const data = runs.data;
  const highlight = picked ?? data.drivers.find((d) => d.driver_id === driverId)?.code ?? data.drivers[0]?.code ?? "";
  const mine = data.drivers.find((d) => d.code === highlight);
  const wear = mine
    ? ([["softs", mine.deg_soft], ["mediums", mine.deg_medium], ["hards", mine.deg_hard]] as const).filter(([, v]) => v != null)
    : [];

  return (
    <>
      <Section
        title={title}
        aside={
          <Tabs
            label="Practice session"
            value={chosen}
            onChange={setSession}
            options={[...data.sessions_available.map((s) => ({ value: s, label: s })), { value: "", label: "All" }]}
          />
        }
      >
        {data.drivers.length === 0 ? (
          <Empty>Nobody did a long run in this session.</Empty>
        ) : (
          <>
            <div className="key" style={{ marginBottom: 14 }}>
              {[...new Set(data.laps.map((l) => l.compound).filter((c): c is string => Boolean(c)))].map((c) => (
                <KeyItem key={c} colour={compoundColor(c)}>
                  {capital(c.toLowerCase())}
                </KeyItem>
              ))}
              <span>
                <span aria-hidden style={{ width: 2, height: 15, background: C.ink }} /> Average
              </span>
            </div>
            <div className="split" style={{ alignItems: "start" }}>
              <Sized>{(w) => <PaceStrip W={w} data={data} highlight={highlight} onPick={setPicked} />}</Sized>
              <div>
                <Sized>{(w) => <RunLines W={w} data={data} highlight={highlight} />}</Sized>
                {mine && (
                  <p style={{ marginTop: 10, maxWidth: "60ch" }}>
                    <b>{mine.code}</b> (solid; teammate dashed) averaged {mine.mean_lap.toFixed(3)} s over {mine.push_laps} push laps
                    {!mine.ranked ? ", too few to rank" : mine.gap > 0 ? `, ${mine.gap.toFixed(3)} s off the quickest` : ", the quickest"}.{" "}
                    {wear.length
                      ? `Wear: ${wear.map(([c, v]) => `${signed(v as number, 3)} s per lap on ${c}`).join(", ")}.`
                      : "Too few laps on one compound to measure wear."}
                  </p>
                )}
                <p className="note" style={{ marginTop: 6 }}>
                  Pick a driver in the list to highlight them. Fuel loads aren't published, so treat the gaps as a guide.
                  {data.drivers.some((d) => !d.ranked) && " Drivers in grey at the bottom ran fewer than five push laps, so they aren't ranked."}
                </p>
              </div>
            </div>
            <How title="What counts as a push lap">
              <p>
                A lap from a run of five or more on one set of tyres, under green flags, within 1.5% of the run's median time. That drops laps in
                traffic and cool-down laps. If fewer than half of a run's laps qualify, none of it counts.
              </p>
            </How>
          </>
        )}
      </Section>
      {data.drivers.length > 0 && (
        <div className="split">
          <Teams data={data} team={mine?.team_id} />
          <PlanTakes data={data} />
        </div>
      )}
    </>
  );
}
