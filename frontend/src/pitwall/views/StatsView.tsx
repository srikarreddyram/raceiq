/**
 * One question at a time, over every race since 2018. The question lives in
 * the address (?stat=win_rate&by=driver&seasons=2022-2025), so an answer can
 * be linked to and the back button undoes a change.
 */

import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../../api/client";
import type { StatAnswer, StatBy, StatInfo, StatRow } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, How, Masthead, Section, Skeleton } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { C, svgText } from "../../design/tokens";
import { capital, signed, teamName } from "../../lib/names";
import { useWeekend } from "../WeekendContext";

const FIRST = 2018;
const SHOWN = 20;
const BY: Record<StatBy, string> = { driver: "Drivers", team: "Teams", circuit: "Circuits", season: "Seasons", race: "Single races" };

/** A value the way the stat is read: 37%, +0.31 s, 4.1. */
function show(stat: StatInfo, v: number): string {
  if (stat.unit === "%") return `${(v * 100).toFixed(stat.digits === 0 ? 0 : 1)}%`;
  const text = stat.signed ? signed(v, stat.digits) : v.toFixed(stat.digits);
  return stat.unit === "s" ? `${text} s` : text;
}
/** The rule changes a row's seasons straddle. */
const rulesChanged = (r: StatRow) => [2022, 2026].filter((y) => y > r.seasons[0].season && y <= r.seasons[r.seasons.length - 1].season);
/** What a row's count is of. A team enters two cars a race, so its count is starts. */
const counted = (a: StatAnswer) => (a.of === "undercuts" ? "tries" : a.by === "team" ? "starts" : "races");
const nameOf = (by: StatBy, r: StatRow) => (by === "team" ? teamName(r.id) : r.name);

export function StatsView() {
  const { season } = useWeekend();
  const last = season ?? FIRST;
  const [params, setParams] = useSearchParams();
  const catalog = useAsync(() => api.stats(), []);
  const circuits = useAsync(() => api.circuits(), []);

  const stat = catalog.data?.find((s) => s.key === params.get("stat")) ?? catalog.data?.find((s) => s.key === "win_rate");
  const by = stat?.by.find((b) => b === params.get("by")) ?? stat?.by[0] ?? "driver";
  const seasons = params.get("seasons") ?? `${FIRST}-${last}`;
  const [from, to] = seasons.split("-").map(Number);
  const circuit = by === "circuit" ? "" : (params.get("circuit") ?? "");
  const weather = params.get("weather") ?? "";
  const answer = useAsync(() => api.stat(stat!.key, { by, first: from, last: to, circuit, weather }), [stat?.key, by, from, to, circuit, weather], Boolean(stat && season));

  const set = (change: Record<string, string>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(change)) if (v) next.set(k, v);
      else next.delete(k);
    setParams(next);
  };

  if (catalog.error) return <ErrorState message={catalog.error} />;
  if (!catalog.data || !stat) return <Skeleton heights={[90, 60, 420]} />;
  const groups = [...new Set(catalog.data.map((s) => s.group))];
  const a = answer.data;
  const stale = answer.loading && a != null;

  return (
    <>
      <Masthead title="Stats">Every Grand Prix since 2018. Pick a stat, what to rank by it, and which races count.</Masthead>
      <div className="controls">
        <Field label="Stat">
          <select className="ctl" value={stat.key} onChange={(e) => set({ stat: e.target.value })}>
            {groups.map((g) => (
              <optgroup key={g} label={g}>
                {catalog.data!
                  .filter((s) => s.group === g)
                  .map((s) => (
                    <option key={s.key} value={s.key}>
                      {s.name}
                    </option>
                  ))}
              </optgroup>
            ))}
          </select>
        </Field>
        <Field label="Rank">
          <select className="ctl" value={by} onChange={(e) => set({ by: e.target.value })}>
            {stat.by.map((b) => (
              <option key={b} value={b}>
                {BY[b]}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Seasons">
          <select className="ctl" value={seasons} onChange={(e) => set({ seasons: e.target.value === `${FIRST}-${last}` ? "" : e.target.value })}>
            <option value={`${FIRST}-${last}`}>All since 2018</option>
            <optgroup label="By rules">
              <option value="2018-2021">2018 to 2021</option>
              <option value="2022-2025">2022 to 2025</option>
              {last > 2026 && <option value={`2026-${last}`}>2026 on</option>}
            </optgroup>
            <optgroup label="One season">
              {Array.from({ length: last - FIRST + 1 }, (_, i) => last - i).map((y) => (
                <option key={y} value={`${y}-${y}`}>
                  {y}
                </option>
              ))}
            </optgroup>
          </select>
        </Field>
        {by !== "circuit" && (
          <Field label="Circuit">
            <select className="ctl" value={circuit} onChange={(e) => set({ circuit: e.target.value })}>
              <option value="">Every circuit</option>
              {[...(circuits.data ?? [])]
                .sort((x, y) => x.name.localeCompare(y.name))
                .map((c) => (
                  <option key={c.circuit_id} value={c.circuit_id}>
                    {c.name}
                  </option>
                ))}
            </select>
          </Field>
        )}
        <Field label="Weather">
          <select className="ctl" value={weather} onChange={(e) => set({ weather: e.target.value })}>
            <option value="">Any</option>
            <option value="dry">Dry races</option>
            <option value="wet">Wet races</option>
          </select>
        </Field>
      </div>
      {answer.error && <ErrorState message={answer.error} />}
      {!a && answer.loading && <Skeleton heights={[60, 480]} />}
      {a && !answer.error && (
        <div className={stale ? "busy" : undefined} aria-busy={stale}>
          <Answer key={`${a.stat.key}${a.by}${seasons}${circuit}${weather}`} a={a} />
        </div>
      )}
    </>
  );
}

function Answer({ a: given }: { a: StatAnswer }) {
  const [picked, setPicked] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  // One race's passes or places are whole numbers; the decimals are only for averages.
  const whole = given.by === "race" && given.rows.every((r) => Number.isInteger(r.value));
  const a = whole ? { ...given, stat: { ...given.stat, digits: 0 } } : given;
  const { stat, by } = a;
  const races = `${a.races} race${a.races === 1 ? "" : "s"}`;
  if (!a.rows.length) {
    return (
      <Section title={stat.name} lede={stat.what}>
        <Empty>No races match. Try more seasons, another circuit or any weather.</Empty>
      </Section>
    );
  }
  const rows = all || by === "season" ? a.rows : a.rows.slice(0, SHOWN);
  const chosen = a.rows.find((r) => r.id === picked) ?? a.rows[0];
  const trend = by !== "season" && by !== "race" && a.rows.some((r) => r.seasons.length > 1);
  const list = (
    <Section title={by === "race" ? `${stat.name}: single races` : `${stat.name}, by ${by}`} lede={stat.what} aside={<span className="sub">{by === "race" ? "" : races}</span>}>
      <Ranked a={a} rows={rows} picked={trend ? chosen.id : null} onPick={trend ? setPicked : undefined} />
      {a.rows.length > SHOWN && by !== "season" && (
        <button type="button" className="link" style={{ marginTop: 14 }} onClick={() => setAll(!all)}>
          {all ? `Show the top ${SHOWN}` : `Show ${by === "race" ? "the top" : "all"} ${a.rows.length}`}
        </button>
      )}
      <Reading a={a} rows={rows} />
    </Section>
  );
  if (!trend) return list;
  return (
    <div className="split wide-left" style={{ alignItems: "start" }}>
      {list}
      <Section title={nameOf(by, chosen)} lede="Season by season, with the same filters.">
        <Sized>{(w) => <Seasons W={w} stat={stat} row={chosen} of={by === "team" ? "start" : "race"} />}</Sized>
        <p className="note" style={{ marginTop: 10 }}>
          The number under each year is how many {by === "team" ? "starts" : "races"} it rests on. Pick a row to see another.
          {rulesChanged(chosen).length > 0 && ` The dashed line${rulesChanged(chosen).length > 1 ? "s mark" : " marks"} new car rules.`}
        </p>
      </Section>
    </div>
  );
}

function Ranked({ a, rows, picked, onPick }: { a: StatAnswer; rows: StatRow[]; picked: string | null; onPick?: (id: string) => void }) {
  const { stat, by } = a;
  // Ranges from two or three races would stretch the scale until nothing else shows; they're drawn cut off instead.
  const wide = rows.filter((r) => r.ranked);
  const basis = wide.length ? wide : rows;
  const lo = Math.min(0, ...basis.map((r) => r.low ?? r.value), ...rows.map((r) => r.value));
  const hi = Math.max(0, ...basis.map((r) => r.high ?? r.value), ...rows.map((r) => r.value));
  const at = (v: number) => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo || 1)) * 100;
  return (
    <div className="t-wrap">
      <table className={by === "race" ? "t ranked one-race" : "t ranked"}>
        <thead>
          <tr>
            <th />
            <th className="l">{by === "race" ? "Race" : BY[by].slice(0, -1)}</th>
            <th className="bars" aria-hidden />
            <th>{stat.unit === "s" ? "Time" : stat.unit === "%" ? "Share" : stat.unit === "places" ? "Places" : "Value"}</th>
            {by !== "race" && <th>{capital(counted(a))}</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const x0 = at(0);
            const x = at(r.value);
            const name = nameOf(by, r);
            return (
              <tr key={`${r.id}${r.driver_id ?? ""}`} className={[picked === r.id && "on", onPick && "pick", !r.ranked && "sub"].filter(Boolean).join(" ") || undefined} onClick={onPick && (() => onPick(r.id))}>
                <td className="sub">{r.rank ?? ""}</td>
                <td className="l">
                  {r.race_id ? (
                    <Link to={`/pitwall/races/${r.race_id}`}>{name}</Link>
                  ) : onPick ? (
                    <button type="button" className="plain" aria-pressed={picked === r.id} onClick={() => onPick(r.id)}>
                      {name}
                    </button>
                  ) : (
                    name
                  )}
                </td>
                <td className="bars" aria-hidden>
                  <div>
                    <i style={{ left: `${Math.min(x0, x)}%`, width: `${Math.abs(x - x0)}%`, background: picked === r.id ? C.ink : r.ranked ? C.mark : C.rule }} />
                    {r.low != null && r.high != null && <b style={{ left: `${at(r.low)}%`, width: `${at(r.high) - at(r.low)}%`, background: picked === r.id ? "#8b8b99" : C.ink }} />}
                    {lo < 0 && <u style={{ left: `${x0}%` }} />}
                  </div>
                </td>
                <td style={{ fontWeight: 700 }} title={r.low != null && r.high != null ? `95% range ${show(stat, r.low)} to ${show(stat, r.high)}` : undefined}>
                  {show(stat, r.value)}
                </td>
                {by !== "race" && <td className="sub">{r.n}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** What the ranges and the grey rows mean, said only when there are some. */
function Reading({ a, rows }: { a: StatAnswer; rows: StatRow[] }) {
  const ranged = a.rows.some((r) => r.low != null);
  const thin = rows.some((r) => !r.ranked);
  const [first, second] = a.rows.filter((r) => r.ranked);
  const tied =
    a.by !== "season" && a.by !== "race" && first?.low != null && second?.high != null && first.high != null && second.low != null && (a.stat.low_first ? second.low <= first.high : second.high >= first.low);
  return (
    <>
      {tied && (
        <p style={{ marginTop: 14, maxWidth: "70ch" }}>
          {nameOf(a.by, first)} and {nameOf(a.by, second)} can't be told apart on this: their ranges overlap.
        </p>
      )}
      {thin && (
        <p className="note" style={{ marginTop: 10 }}>
          Rows in grey rest on fewer than {a.least} {counted(a)}, so they aren't ranked.
        </p>
      )}
      {(ranged || a.by === "team") && (
        <How title="How to read this">
          {ranged && (
            <p>
              The thin line is the 95% range: how far the figure could move with another set of races like these. When two overlap, the order between
              them could be luck.
            </p>
          )}
          {a.by === "team" && a.of === "starts" && <p>Each race counts twice for a team, once for each car. Teams are listed under the name they raced with at the time, so Racing Point and Aston Martin are separate.</p>}
          <p>A wet race is one where most of the field was on wet-weather tyres at some point. Rain on its own doesn't count.</p>
        </How>
      )}
    </>
  );
}

/** One column a season, since a season's figure doesn't run into the next one's. */
function Seasons({ W, stat, row, of }: { W: number; stat: StatInfo; row: StatRow; of: string }) {
  const H = 270;
  const pad = { t: 24, b: 48 };
  const s = row.seasons;
  const [first, last] = [s[0].season, s[s.length - 1].season];
  const slot = W / (last - first + 1);
  const wide = Math.min(44, slot * 0.62);
  const values = s.map((p) => p.value);
  const [lo, hi] = [Math.min(0, ...values), Math.max(0, ...values)];
  // Room under the lowest column for its number, which sits outside the end of the bar.
  const floor = H - pad.b - (lo < 0 ? 20 : 0);
  const x = (year: number) => (year - first + 0.5) * slot;
  const y = (v: number) => pad.t + ((hi - v) / (hi - lo || 1)) * (floor - pad.t);
  // Nine percentages with decimals don't fit across a phone.
  const tight = slot < 42 && stat.unit === "%" ? { ...stat, digits: 0 } : stat;
  return (
    <svg width={W} height={H} style={{ display: "block" }} role="img" aria-label={`Season by season: ${s.map((p) => `${p.season} ${show(stat, p.value)}`).join(", ")}`}>
      {rulesChanged(row).map((r) => (
        <line key={r} x1={x(r - 0.5)} x2={x(r - 0.5)} y1={0} y2={H - pad.b} stroke={C.mark} strokeDasharray="4 4" />
      ))}
      {s.map((p) => (
        <g key={p.season}>
          <title>{`${p.season}: ${show(stat, p.value)}, ${p.n} ${of}${p.n === 1 ? "" : "s"}`}</title>
          <rect x={x(p.season) - wide / 2} width={wide} y={Math.min(y(p.value), y(0))} height={Math.abs(y(p.value) - y(0))} fill={C.ink} />
          <text x={x(p.season)} y={p.value < 0 ? y(p.value) + 16 : y(p.value) - 7} textAnchor="middle" fill={C.ink} style={svgText(13, 600)}>
            {show(tight, p.value).replace(" s", "")}
          </text>
          <text x={x(p.season)} y={H - 26} textAnchor="middle" fill={C.ink2} style={svgText(13)}>
            {slot < 42 ? `’${String(p.season).slice(2)}` : p.season}
          </text>
          <text x={x(p.season)} y={H - 8} textAnchor="middle" fill={C.ink3} style={svgText(13)}>
            {p.n}
          </text>
        </g>
      ))}
      <line x1={0} x2={W} y1={y(0)} y2={y(0)} stroke={C.ink} />
    </svg>
  );
}
