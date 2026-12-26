/** A finished race's tyres: what each compound did, the plans that were run, and who looked after their set. */

import { useState } from "react";
import type { RaceCompound, RaceReport, RaceTyres } from "../../api/types";
import { How, Section, Tyre } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { capital, count, signed } from "../../lib/names";
import { RangeDots } from "./RangeDots";
import { TyreLife } from "./TyreLife";

const Z = 1.96;
const kind = (c: string) => (c === "WET" ? "full wet" : c.toLowerCase());
const laps = (n: number) => `${n} lap${n === 1 ? "" : "s"}`;
/** Two plans closer than this over a whole race cost the same. */
const EVEN_S = 3;

/** A measured figure with its range, in grey when the range takes in zero. */
function Measured({ value, se, sign = false }: { value: number | null; se: number | null; sign?: boolean }) {
  if (value == null || se == null) return <span className="sub">–</span>;
  const clear = Math.abs(value) > Z * se;
  return (
    <span className={clear ? undefined : "sub"}>
      <span style={clear ? { fontWeight: 700 } : undefined}>{sign ? signed(value, 2) : value.toFixed(2).replace(/^-0\.00$/, "0.00").replace("-", "−")}</span> ± {(Z * se).toFixed(2)}
    </span>
  );
}

/** "On wear alone two stops cost the least, 7 s less than one and 9 s less than three." */
function stopsSentence(t: RaceTyres, r: RaceReport): string | null {
  if (!t.by_stops || t.stop_cost_s == null) return null;
  const best = Math.min(...t.by_stops);
  const n = t.by_stops.indexOf(best);
  const others = t.by_stops.map((v, i) => ({ stops: i + 1, more: v - best })).filter((o) => o.stops !== n + 1);
  const even = others.filter((o) => o.more < EVEN_S);
  const real = r.cars.filter((c) => c.classified && c.stops != null).map((c) => c.stops!);
  const tally = new Map<number, number>();
  for (const s of real) tally.set(s, (tally.get(s) ?? 0) + 1);
  const usual = [...tally].sort((a, b) => b[1] - a[1])[0]?.[0];
  const stopped = `A stop cost ${t.stop_cost_s.toFixed(0)} s. `;
  const did = usual == null ? "" : ` The usual number in the race was ${usual === 0 ? "none" : count(usual)}.`;
  if (even.length) {
    const tied = [n + 1, ...even.map((o) => o.stops)].sort();
    return `${stopped}Set against the wear, ${tied.map(count).join(" and ")} stops cost about the same.${did}`;
  }
  return `${stopped}Set against the wear, ${count(n + 1)} stop${n ? "s" : ""} cost the least: ${others.map((o) => `${o.more.toFixed(0)} s less than ${count(o.stops)}`).join(" and ")}.${did}`;
}

export function TyresWorked({ r }: { r: RaceReport }) {
  const t = r.tyres;
  if (!t || !t.compounds.length) return null;
  const surname = (id: string) => r.cars.find((c) => c.driver_id === id)?.surname ?? id;
  const measured = t.reference != null;
  const advice = stopsSentence(t, r);
  const lede = measured
    ? "Worked out from this race alone, by comparing cars on the same lap with different tyres."
    : r.wet
      ? "The track changed too much between wet and dry to measure how the tyres wore, so this is how they were used."
      : "Too little clean running to measure how the tyres wore, so this is how they were used.";
  const row = (c: RaceCompound) => (
    <tr key={c.compound}>
      <td>
        <span className="named">
          <Tyre compound={c.compound} size={24} />
          {capital(kind(c.compound))}
        </span>
      </td>
      {measured && (
        <>
          <td>{c.compound === t.reference ? <span className="sub">Yardstick</span> : <Measured value={c.level} se={c.level_se} sign />}</td>
          <td>
            <Measured value={c.wear} se={c.wear_se} />
          </td>
        </>
      )}
      <td>{c.typical == null ? <span className="sub">–</span> : laps(Math.round(c.typical))}</td>
      <td>
        {laps(c.longest)} <span className="sub">{surname(c.longest_by)}</span>
      </td>
      <td>{c.cars}</td>
      <td>{c.share > 0 && c.share < 0.005 ? "<1" : (c.share * 100).toFixed(0)}%</td>
    </tr>
  );
  return (
    <Section id="tyres" title="How the tyres worked" lede={lede}>
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Tyre</th>
              {measured && (
                <>
                  <th>When new</th>
                  <th>Lost per lap of age</th>
                </>
              )}
              <th>Typical stint</th>
              <th>Longest</th>
              <th>Cars</th>
              <th>Of all laps</th>
            </tr>
          </thead>
          <tbody>{t.compounds.map(row)}</tbody>
        </table>
      </div>
      {measured && (
        <p className="note" style={{ marginTop: 12 }}>
          Seconds a lap with the 95% range, and when new it's against a new {kind(t.reference!)}. In grey, the range takes in zero, so there may be no
          difference at all.
          {t.wear != null && t.usual_wear != null && ` Across all compounds tyres lost ${t.wear.toFixed(3)} s per lap of age; the ${r.season} average is ${t.usual_wear.toFixed(3)}.`}
        </p>
      )}
      {advice && <p style={{ marginTop: 14, maxWidth: "74ch" }}>{advice}</p>}
      {t.crossover.length > 0 && (
        <p style={{ marginTop: 14, maxWidth: "74ch" }}>
          With cars on both kinds of tyre,{" "}
          {t.crossover.map((x, i) => `${i ? ", then " : ""}${x.quicker} were quicker on ${x.from === x.to ? `lap ${x.from}` : `laps ${x.from} to ${x.to}`}, by ${x.from === x.to ? "" : "up to "}${x.by.toFixed(1)} s`)}.
        </p>
      )}
      {measured && <TyreLife curve={t.curve} reference={t.reference!} />}
      {measured && (
        <How>
          <p>
            Every car on a given lap has burned the same fuel and has the same track and weather, so once each car's own pace is allowed for, what's
            left between two cars is their tyres. Laps within 1.5 s of the car ahead are allowed for separately. The faint lines on the chart are the
            95% range, and points too vague to be useful are left out.
          </p>
          <p>
            Checked over every dry race since 2018 by measuring two halves of the field separately: the two answers agree within their 95% ranges 95%
            of the time. The gap between new compounds is harder to see, and four in five can't be told from zero.
          </p>
          <p>
            The cost of each number of stops counts only the stop and the wear, with evenly spaced stops. It leaves out traffic, safety cars and the
            compounds' own pace, and matches the field's usual number in 74% of dry races.
          </p>
        </How>
      )}
    </Section>
  );
}

const PLANS = 6;

export function Plans({ r }: { r: RaceReport }) {
  const [all, setAll] = useState(false);
  if (!r.strategies.length) return null;
  const code = (id: string) => r.cars.find((c) => c.driver_id === id)?.code ?? id;
  const shown = all ? r.strategies : r.strategies.slice(0, PLANS);
  const missing = r.cars.filter((c) => c.classified).length - r.strategies.reduce((n, s) => n + s.drivers.length, 0);
  return (
    <Section title="The plans they ran" lede="Finishers only, grouped by the tyres they used in order.">
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Tyres</th>
              <th className="l">Drivers</th>
              <th className="l">Changed on lap</th>
              <th>Best</th>
              <th>Average finish</th>
              <th>Places gained</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((s) => (
              <tr key={s.compounds.join()}>
                <td>
                  <span style={{ display: "inline-flex", gap: 4, verticalAlign: "middle" }}>
                    {s.compounds.map((c, i) => (
                      <Tyre key={i} compound={c} size={22} />
                    ))}
                  </span>
                </td>
                <td className="l wrap" style={{ minWidth: 150 }}>
                  {s.drivers.map(code).join(", ")}
                </td>
                <td className="l">{s.changes.length ? s.changes.map((c) => (c.first === c.last ? c.first : `${c.first}–${c.last}`)).join(", ") : <span className="sub">Never</span>}</td>
                <td>{s.best}</td>
                <td>{s.finish.toFixed(1)}</td>
                <td>{signed(s.gained, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {r.strategies.length > PLANS && (
        <button type="button" className="link" style={{ marginTop: 14 }} onClick={() => setAll(!all)}>
          {all ? `Show the ${PLANS} most used` : `Show all ${r.strategies.length}`}
        </button>
      )}
      <p className="note" style={{ marginTop: 12 }}>
        {missing > 0 && `${capital(count(missing))} finisher${missing === 1 ? " is" : "s are"} left out, because a tyre they used was never recorded. `}
        Free changes under a red flag are included. A plan isn't the only reason a car gained or lost: quicker cars also pick different ones.
      </p>
    </Section>
  );
}

/** Laps on a set, at which the difference in tyre care is quoted. */
const AFTER = 10;

export function TyreCare({ r, picks }: { r: RaceReport; picks: string[] }) {
  const rows = r.cars
    .filter((c) => c.tyre_care != null && c.tyre_care_se != null)
    .sort((a, b) => a.tyre_care! - b.tyre_care!)
    .map((car) => {
      const value = car.tyre_care! * AFTER;
      const reach = Z * car.tyre_care_se! * AFTER;
      return { car, value, reach, text: signed(value, 2), title: `${car.name}: ${signed(value, 2)} s a lap after ${AFTER} laps, give or take ${reach.toFixed(2)}` };
    });
  if (rows.length < 4) return null;
  return (
    <Section title="Who looked after their tyres" lede={`Seconds a lap each car had lost after ${AFTER} laps on a set, against what the same tyres cost everyone else. Below zero is kinder.`}>
      <Sized>{(w) => <RangeDots W={w} rows={rows} picks={picks} unit="s a lap" label="Tyre wear against the field for each car, kindest first" />}</Sized>
      <How>
        <p>
          It's how much faster or slower a car's laps faded within each stint than its compound's usual fade in this race. A driver told to push early
          and nurse the car home looks hard on tyres, and one with time in hand looks kind.
        </p>
        <p>It isn't just noise: over a season, a driver's odd-numbered rounds and even-numbered rounds agree (correlation 0.41).</p>
      </How>
    </Section>
  );
}

export function StintTable({ r }: { r: RaceReport }) {
  const cars = r.cars.filter((c) => c.started && c.stints.length > 0);
  const most = Math.max(...cars.map((c) => c.stints.length));
  if (!cars.length) return null;
  return (
    <Section
      id="stints"
      title="Every stint"
      lede="Under each stint, its pace in seconds a lap against the average car on the same laps, with tyres and fuel taken out. Below zero is quicker."
    >
      <div className="t-wrap">
        <table className="t">
          <thead>
            <tr>
              <th>Driver</th>
              {Array.from({ length: most }, (_, i) => (
                <th key={i} className="l">
                  {i === 0 ? "First stint" : i + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cars.map((c) => (
              <tr key={c.driver_id}>
                <td>{c.surname}</td>
                {Array.from({ length: most }, (_, i) => {
                  const s = c.stints[i];
                  return (
                    <td key={i} className="l">
                      {s && (
                        <span className="named" title={`Laps ${s.from} to ${s.to}${s.used ? ", used set" : ""}${s.free ? ", fitted under the red flag" : ""}`}>
                          {s.compound ? <Tyre compound={s.compound} size={22} /> : <span className="sub">?</span>}
                          <span style={{ lineHeight: 1.25 }}>
                            {laps(s.to - s.from + 1)}
                            <br />
                            <span className="sub">{s.pace == null ? "–" : signed(s.pace, 2)}</span>
                          </span>
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 12 }}>
        A dash means fewer than five clean laps to go on. Point at a stint for its laps and whether the set was used.
      </p>
    </Section>
  );
}
