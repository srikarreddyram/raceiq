/**
 * Track record: how right RaceIQ has been.
 *
 * First the only test nothing can leak into, predictions written down before
 * a race and scored after it. Then each model on this season, which none of
 * them was trained on, against the figure it was promoted with
 * (monitoring/run.py does the scoring; this page only reads it).
 *
 * "Inputs that have moved" judges each input against its own noise rather
 * than a textbook threshold. Air temperature has one value per race, not one
 * per lap, and looks alarming from sampling alone.
 */

import { useEffect, useMemo, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import type { ModelHealth, RecordedRace } from "../../api/types";
import { useAsync } from "../../api/useAsync";
import { Empty, ErrorState, Field, Fig, Figures, How, KeyItem, Masthead, Section, Skeleton } from "../../design/primitives";
import { C } from "../../design/tokens";
import { count, pct, raceShort, roundOf, shortDate, surname } from "../../lib/names";
import { ACCENT, AXIS_LINE, AXIS_TICK, GRID_STROKE, TOOLTIP_STYLE, everyNth, niceAxis } from "../components/chartStyle";
import { useWeekend } from "../WeekendContext";

const SEASON = 2026;

/** What each model answers, and the one number that says how well, in words. */
const MODELS: Record<string, { name: string; asks: string }> = {
  win_probability: { name: "Win chance", asks: "Will this car win from here?" },
  final_race_position: { name: "Finishing place", asks: "Where will it finish?" },
  pit_stop_recommendation: { name: "Pit stop timing", asks: "Will it stop this lap?" },
  safety_car_probability: { name: "Safety car", asks: "Is one about to come out?" },
  tyre_degradation: { name: "Tyre life", asks: "How many laps are left in the set?" },
  lap_time_prediction: { name: "Next lap time", asks: "How quick is the next lap?" },
};
const METRICS: Record<string, { name: string; unit?: string; what: string }> = {
  auc_roc: { name: "Ranking score", what: "Chance it scores a real case above a false one. 0.5 is guessing, 1 is perfect." },
  log_loss: { name: "Log loss", what: "Penalty for confident mistakes. Lower is better." },
  top3_accuracy: { name: "Right within its top three", what: "How often the real place is among its three likeliest." },
  mean_abs_position_error: { name: "Average miss", unit: "places", what: "Distance from the real finishing place." },
  "precision_at_0.5": { name: "Calls that were right", what: "Of the laps it called, how many were real." },
  "recall_at_0.5": { name: "Real cases caught", what: "Of the real ones, how many it called." },
  pr_auc: { name: "Rare-event score", what: "Precision against recall over every threshold. Higher is better." },
  mae: { name: "Average miss", what: "Typical distance from the real value." },
  rmse: { name: "Miss, weighted to big errors", what: "Like the average miss, but large errors count more." },
  mae_stable_regime: { name: "Average miss on normal laps", unit: "s", what: "Leaving out laps with a stop, a flag or a safety car." },
};
const UNITS: Record<string, string> = { tyre_degradation: "laps", lap_time_prediction: "s", final_race_position: "places" };
const metric = (key: string) => METRICS[key.replace(/^current_test_/, "")] ?? { name: key.replace(/_/g, " "), what: "" };
const modelName = (m: ModelHealth) => MODELS[m.experiment]?.name ?? m.label;

const FEATURES: Record<string, string> = {
  gap_to_leader: "Gap to the leader", gap_to_car_ahead: "Gap to the car ahead", gap_to_car_behind: "Gap to the car behind",
  current_position: "Position", tyre_age: "Tyre age", laps_remaining: "Laps left", degradation_rate: "Lap-time fade in the stint",
  condition_delta: "Track temperature against usual", pace_delta_this_lap: "Pace on this lap", driver_avg_pace_delta: "Driver's season pace",
  driver_consistency_score: "Driver's consistency", driver_overtaking_score: "Driver's places gained", car_downforce_proxy: "Car: middle-sector bias",
  car_degradation_vs_field: "Car: tyre wear against the field", car_degradation_rate_soft: "Car: wear on softs",
  car_degradation_rate_medium: "Car: wear on mediums", car_degradation_rate_hard: "Car: wear on hards",
  car_safety_car_restart_pace: "Car: restart pace", car_undercut_vulnerability: "Car: places lost at a stop", car_tyre_warmup_rate: "Car: tyre warm-up",
  car_cold_tyre_pace_loss: "Car: out-lap", car_tyre_temp_sensitivity: "Car: trouble in the heat", car_aero_sensitivity: "Car: trouble in the wind",
};
const feature = (id: string) => {
  const words = FEATURES[id] ?? id.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
};

/* ---- Predictions written down before a race ------------------------------- */

function OneRace({ r }: { r: RecordedRace }) {
  const { drivers } = useWeekend();
  const s = r.score;
  return (
    <div className="split wide-left" style={{ rowGap: 24, alignItems: "start" }}>
      <div>
        <h3 style={{ fontSize: 20 }}>{r.race_name ?? r.race_id}</h3>
        <p className="sub" style={{ marginBottom: 14 }}>
          Recorded {shortDate(r.recorded_at)} at {r.recorded_at.slice(11, 16)} UTC, from the {r.grid_real ? "real" : "expected"} grid.
        </p>
        {s ? (
          <>
            <Figures>
              <Fig value={s.mae.toFixed(2)} unit="places" label={`Average miss (grid order: ${s.mae_grid.toFixed(2)})`} />
              <Fig value={`${s.podium_hits} of 3`} label="Podium called" />
              <Fig value={s.winner_called ? "Yes" : "No"} label="Winner called" />
              <Fig value={pct(s.stops_right)} label="Stop counts right" />
              <Fig value={pct(s.start_tyre_right)} label="Starting tyres right" />
            </Figures>
            {r.wet_plan_led && (
              <p className="note" style={{ marginTop: 14 }}>
                The plan led with rain.{" "}
                {s.field_started_on_wet_tyres === 0 ? "It stayed dry at the start: nobody went out on wet tyres." : `${pct(s.field_started_on_wet_tyres)} of the field started on wet tyres.`}
              </p>
            )}
          </>
        ) : (
          <p>Waiting for the result.</p>
        )}
      </div>
      <table className="t">
        <thead>
          <tr>
            <th>Predicted</th>
            <th>Place</th>
            <th>Win</th>
            <th>Finished</th>
          </tr>
        </thead>
        <tbody>
          {r.top.map((t) => (
            <tr key={t.driver_id}>
              <td>{surname(t.driver_id, drivers.data)}</td>
              <td>P{t.expected_finish.toFixed(1)}</td>
              <td>{t.win_probability == null ? "–" : pct(t.win_probability)}</td>
              <td style={{ fontWeight: 700 }}>{t.actual == null ? "–" : `P${t.actual}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note" style={{ marginTop: 12 }}>
        Each car is simulated on its own, so the win chances can add up to more than 100%.
      </p>
    </div>
  );
}

function LivePredictions() {
  const races = useAsync(() => api.recordedPredictions(SEASON), []);
  return (
    <Section
      title="Written down before the race"
      lede="The planner's expected finish for every car, saved after qualifying and before the start, then scored against the result. Nothing about the result can have leaked in."
    >
      {races.error && <ErrorState message={races.error} />}
      {races.loading && <Skeleton heights={[180]} />}
      {races.data?.length === 0 && <Empty>Nothing recorded yet. The weekend refresh records one as soon as qualifying is in.</Empty>}
      <div style={{ display: "grid", gap: 40 }}>{races.data?.map((r) => <OneRace key={r.race_id} r={r} />)}</div>
      {races.data?.length === 1 && (
        <p className="note" style={{ marginTop: 18 }}>
          That's one race, which proves very little. The models below are scored on every race of the season.
        </p>
      )}
    </Section>
  );
}

/* ---- The models this season --------------------------------------------------- */

function Status({ m }: { m: ModelHealth }) {
  if (m.status === "skipped") return <span className="sub">No races yet</span>;
  return m.status === "warn" ? <span style={{ color: C.red, fontWeight: 700 }}>Slipping</span> : <span style={{ color: C.green, fontWeight: 700 }}>Holding</span>;
}

/** The metric each model is followed by, race by race, at sparkline size. */
function Spark({ m }: { m: ModelHealth }) {
  const v = m.per_race.map((r) => r.value).filter((x): x is number => x != null);
  if (v.length < 2) return null;
  const all = m.per_race_baseline != null ? [...v, m.per_race_baseline] : v;
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const x = (i: number) => 3 + (i / (v.length - 1)) * 134;
  const y = (n: number) => 27 - ((n - lo) / (hi - lo || 1)) * 24;
  return (
    <svg width={140} height={30} aria-hidden style={{ display: "block" }}>
      {m.per_race_baseline != null && <line x1={0} x2={140} y1={y(m.per_race_baseline)} y2={y(m.per_race_baseline)} stroke={C.mark} strokeDasharray="3 3" />}
      <polyline points={v.map((n, i) => `${x(i)},${y(n)}`).join(" ")} fill="none" stroke={C.ink} strokeWidth={1.8} strokeLinejoin="round" />
    </svg>
  );
}

function ModelTable({ models, active, onSelect }: { models: ModelHealth[]; active: ModelHealth; onSelect: (id: string) => void }) {
  return (
    <div className="t-wrap">
      <table className="t">
        <thead>
          <tr>
            <th style={{ paddingLeft: 10 }}>Model</th>
            <th className="l not-phone">Question</th>
            <th className="l not-phone">Judged by</th>
            <th>This season</th>
            <th>When trained</th>
            <th className="l not-phone">Race by race</th>
            <th className="l" style={{ paddingRight: 10 }}>
              Status
            </th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => {
            const key = Object.keys(m.metrics).find((k) => k.replace(/^current_test_/, "") === m.per_race_metric) ?? Object.keys(m.metrics)[0];
            const v = m.metrics[key];
            const unit = UNITS[m.experiment] && metric(key).name.startsWith("Average miss") ? ` ${UNITS[m.experiment]}` : "";
            const on = m.experiment === active.experiment;
            return (
              <tr key={m.experiment} className={on ? "pick on" : "pick"} onClick={() => onSelect(m.experiment)} style={on ? { background: C.wash } : undefined}>
                <td style={{ paddingLeft: 10 }}>
                  <button type="button" className="link" style={{ textDecoration: "none", fontWeight: 700 }} aria-pressed={on}>
                    {modelName(m)}
                  </button>
                </td>
                <td className="l not-phone" style={{ fontWeight: 400 }}>
                  {MODELS[m.experiment]?.asks}
                </td>
                <td className="l sub not-phone">{metric(key ?? "").name}</td>
                <td>{v ? `${v.current.toFixed(2)}${unit}` : "–"}</td>
                <td className="sub">{v?.baseline == null ? "–" : `${v.baseline.toFixed(2)}${unit}`}</td>
                <td className="l not-phone">
                  <Spark m={m} />
                </td>
                <td className="l" style={{ paddingRight: 10 }}>
                  <Status m={m} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function PerRace({ m }: { m: ModelHealth }) {
  const data = m.per_race.map((r) => ({ race: roundOf(r.race_id), value: r.value }));
  const values = data.map((d) => d.value).filter((v): v is number => v != null);
  const axis = niceAxis(Math.min(...values, m.per_race_baseline ?? Infinity), Math.max(...values, m.per_race_baseline ?? -Infinity), 5);
  const missing = data.length - values.length;
  const spec = metric(m.per_race_metric);
  return (
    <div>
      <h3>
        {modelName(m)}: {spec.name.toLowerCase()} in each race
      </h3>
      <p className="note">
        {spec.what} {m.per_race_lower_is_better ? "Lower is better." : "Higher is better."}
      </p>
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data} margin={{ top: 14, right: 6, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="race" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} interval={everyNth(data.length, 9)} />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={40} domain={axis.domain} ticks={axis.ticks} tickFormatter={(v: number) => v.toFixed(axis.digits)} />
          {m.per_race_baseline != null && <ReferenceLine y={m.per_race_baseline} stroke={C.ink3} strokeDasharray="5 4" />}
          <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [v == null ? "–" : Number(v).toFixed(3), spec.name]} />
          <Line dataKey="value" stroke={C.ink} strokeWidth={2.5} dot={{ r: 3.5, fill: C.ink, strokeWidth: 0 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <p className="note">
        Dashed: its score on 2025 when it was trained.{missing > 0 && ` ${missing} race${missing === 1 ? " has" : "s have"} no score, because there was nothing to detect.`}
      </p>
    </div>
  );
}

function Moved({ m }: { m: ModelHealth }) {
  const moved = m.feature_drift.filter((d) => d.drifted).sort((a, b) => b.psi / Math.max(b.null_p95, 1e-6) - a.psi / Math.max(a.null_p95, 1e-6));
  return (
    <div>
      <h3>Inputs that have moved since training</h3>
      <p className="note">
        {moved.length === 0
          ? `None of the ${m.feature_drift.length} it was checked on.`
          : `${count(moved.length).replace(/^\w/, (x) => x.toUpperCase())} of ${m.feature_drift.length} look different in ${SEASON} from the seasons it learned from.`}
      </p>
      {moved.length > 0 && (
        <table className="t" style={{ marginTop: 10 }}>
          <thead>
            <tr>
              <th>Input</th>
              <th>Shift</th>
              <th>Normal race-to-race shift</th>
            </tr>
          </thead>
          <tbody>
            {moved.slice(0, 8).map((d) => (
              <tr key={d.feature}>
                <td>{feature(d.feature)}</td>
                <td style={{ fontWeight: 700 }}>{d.psi.toFixed(2)}</td>
                <td className="sub">up to {d.null_p95.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {moved.length > 8 && <p className="note">And {moved.length - 8} more.</p>}
      {m.notes.map((n) => (
        <p key={n} className="note">
          {n}
        </p>
      ))}
    </div>
  );
}

/* ---- One driver's race, lap by lap ---------------------------------------------- */

function LapTimes() {
  const { races, drivers, standings } = useWeekend();
  const [raceId, setRaceId] = useState("");
  const [driverId, setDriverId] = useState("");
  useEffect(() => {
    if (!raceId && races.data?.length) setRaceId([...races.data].filter((r) => r.has_results).sort((a, b) => b.round - a.round)[0]?.race_id ?? "");
    if (!driverId && standings.data?.drivers.length) setDriverId(standings.data.drivers[0].id);
  }, [races.data, standings.data, raceId, driverId]);

  const overlay = useAsync(() => api.lapTimeOverlay(raceId, driverId), [raceId, driverId], Boolean(raceId && driverId));
  const laps = overlay.data?.laps ?? [];
  // Scale to racing laps. One 130-second pit lap would flatten the rest.
  const racing = laps.filter((l) => l.stable).flatMap((l) => [l.actual, l.predicted]);
  const axis = racing.length ? niceAxis(Math.min(...racing), Math.max(...racing), 5) : niceAxis(80, 100);
  const last = laps[laps.length - 1]?.lap_number ?? 1;

  return (
    <Section title="Next lap time, predicted and real">
      <div className="controls" style={{ marginBottom: 16 }}>
        <Field label="Race">
          <select className="ctl" value={raceId} onChange={(e) => setRaceId(e.target.value)}>
            {[...(races.data ?? [])]
              .filter((r) => r.has_results)
              .sort((a, b) => a.round - b.round)
              .map((r) => (
                <option key={r.race_id} value={r.race_id}>
                  {raceShort(r.name)}
                </option>
              ))}
          </select>
        </Field>
        <Field label="Driver">
          <select className="ctl" value={driverId} onChange={(e) => setDriverId(e.target.value)}>
            {[...(drivers.data ?? [])]
              .sort((a, b) => (a.family_name ?? "").localeCompare(b.family_name ?? ""))
              .map((d) => (
                <option key={d.driver_id} value={d.driver_id}>
                  {d.family_name}
                </option>
              ))}
          </select>
        </Field>
      </div>
      {overlay.error ? (
        <Empty>There are no predictions stored for that driver in that race.</Empty>
      ) : !overlay.data ? (
        <Skeleton heights={[290]} />
      ) : (
        <>
          <div className="key">
            <KeyItem colour={ACCENT} shape="line">
              Predicted
            </KeyItem>
            <KeyItem colour={C.mark} shape="line">
              Real
            </KeyItem>
            {overlay.data.mae_stable != null && <span>Out by {overlay.data.mae_stable.toFixed(2)} s on a normal lap</span>}
          </div>
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={laps} margin={{ top: 14, right: 6, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={GRID_STROKE} vertical={false} />
              <XAxis dataKey="lap_number" type="number" domain={["dataMin", "dataMax"]} ticks={niceAxis(0, last, 10).ticks.filter((t) => t > 0 && t <= last)} tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} />
              <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={48} domain={axis.domain} ticks={axis.ticks} allowDataOverflow tickFormatter={(v: number) => `${v.toFixed(axis.digits)} s`} />
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                labelFormatter={(lap, payload) => `Lap ${lap}${payload?.[0]?.payload?.stable ? "" : ", not scored"}`}
                formatter={(v, name) => [`${Number(v).toFixed(3)} s`, String(name)]}
              />
              <Line dataKey="actual" name="Real" stroke={C.mark} strokeWidth={2.5} dot={false} isAnimationActive={false} />
              <Line dataKey="predicted" name="Predicted" stroke={ACCENT} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
          <p className="note">
            Laps with a stop, a flag or a safety car aren't scored, since nothing on the lap before gives them away. Their times run off the top.
          </p>
        </>
      )}
    </Section>
  );
}

/* ---- How fast the car profiles become useful --------------------------------------- */

function ProfileConfidence() {
  const conf = useAsync(() => api.profileConfidence(SEASON), []);
  const rows = useMemo(
    () => (conf.data ?? []).map((p) => ({ races: p.races, median: p.median_relative_halfwidth, band: [p.p25_relative_halfwidth, p.p75_relative_halfwidth] as [number, number], distinct: p.distinct_share })),
    [conf.data],
  );
  if (conf.error) return <ErrorState message={conf.error} />;
  if (!rows.length) return null;
  const end = rows[rows.length - 1];
  return (
    <Section
      title="How sure the car profiles are"
      lede={`After ${end.races} races, a typical range on a car's trait is ${end.median.toFixed(1)} times as wide as the whole grid's spread, and ${pct(end.distinct)} of traits stand out from the field.`}
    >
      <ResponsiveContainer width="100%" height={240}>
        <ComposedChart data={rows} margin={{ top: 8, right: 6, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="races" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} interval={everyNth(rows.length, 12)} />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={36} domain={[0, 2]} ticks={[0, 0.5, 1, 1.5, 2]} allowDataOverflow tickFormatter={(v: number) => v.toFixed(1)} />
          <ReferenceLine y={1} stroke={C.ink3} strokeDasharray="5 4" />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(k) => `After ${k} races`}
            formatter={(v) => (Array.isArray(v) ? [`${Number(v[0]).toFixed(2)} to ${Number(v[1]).toFixed(2)}`, "Middle half"] : [Number(v).toFixed(2), "Median"])}
          />
          <Area dataKey="band" stroke="none" fill={C.ink} fillOpacity={0.1} isAnimationActive={false} />
          <Line dataKey="median" stroke={C.ink} strokeWidth={2.5} dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
      <p className="note">
        Along the bottom: races run. Up the side: uncertainty as a share of the grid's spread. At the dashed line, a car's range is as wide as
        the difference between the best and worst car, so it says nothing.
      </p>
    </Section>
  );
}

export function ModelPerformanceView() {
  const health = useAsync(() => api.modelHealth(), []);
  const [selected, setSelected] = useState("final_race_position");
  const models = health.data ?? [];
  const active = models.find((m) => m.experiment === selected) ?? models[0];
  const slipping = models.filter((m) => m.status === "warn").length;

  return (
    <div>
      <Masthead title="Track record">How close RaceIQ's predictions have come in {SEASON}, a season none of its models was trained on.</Masthead>
      <LivePredictions />
      {health.error && <ErrorState message={health.error} />}
      {health.loading && <Skeleton heights={[320]} />}
      {active && (
        <Section
          title="The models this season"
          lede={
            slipping
              ? `${count(slipping).replace(/^\w/, (x) => x.toUpperCase())} of ${count(models.length)} ${slipping === 1 ? "is" : "are"} doing clearly worse than when trained.`
              : `All ${count(models.length)} are holding close to the score they were trained to.`
          }
          aside={<span className="sub">Scored {shortDate(active.evaluated_at)}</span>}
        >
          <ModelTable models={models} active={active} onSelect={setSelected} />
          <div className="split" style={{ marginTop: 34, rowGap: 32, alignItems: "start" }}>
            <PerRace m={active} />
            <Moved m={active} />
          </div>
          <How title="What the scores mean">
            {Object.entries(active.metrics).map(([k, v]) => (
              <p key={k}>
                <b>{metric(k).name}</b>: {v.current.toFixed(3)} this season{v.baseline != null && `, ${v.baseline.toFixed(3)} when trained`}. {metric(k).what}
              </p>
            ))}
          </How>
        </Section>
      )}
      <LapTimes />
      <ProfileConfidence />
    </div>
  );
}
