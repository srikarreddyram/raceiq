/**
 * How things are written on screen. The API speaks in ids (`max_verstappen`,
 * `yas_marina`, `2026_23`); nothing on a page should.
 */

import type { CalendarRound, Driver } from "../api/types";

/** The three-letter codes F1's own timing uses. */
const ROUND_CODES: Record<string, string> = {
  albert_park: "AUS", shanghai: "CHN", suzuka: "JPN", bahrain: "BRN", jeddah: "KSA", miami: "MIA", villeneuve: "CAN",
  monaco: "MON", catalunya: "BCN", red_bull_ring: "AUT", silverstone: "GBR", spa: "BEL", hungaroring: "HUN",
  zandvoort: "NED", monza: "ITA", madring: "ESP", baku: "AZE", sepang: "MAS", marina_bay: "SIN", americas: "USA",
  rodriguez: "MXC", interlagos: "SAO", vegas: "LVG", losail: "QAT", yas_marina: "ABU", imola: "EMI",
  ricard: "FRA", hockenheimring: "GER", nurburgring: "EIF", sochi: "RUS", mugello: "TUS", portimao: "POR", istanbul: "TUR",
};
/** Rounds the circuit alone would get wrong: a second race at one track, or Spain before it moved to Madrid. */
const NAMED_ROUNDS: Record<string, string> = { Spanish: "ESP", Styrian: "STY", "70th": "70A", Sakhir: "SKH" };
export const roundCode = (r: Pick<CalendarRound, "circuit_id" | "name">) =>
  NAMED_ROUNDS[r.name.split(" ")[0]] ?? ROUND_CODES[r.circuit_id] ?? r.name.replace(/[^A-Za-z]/g, "").slice(0, 3).toUpperCase();

/** "Abu Dhabi Grand Prix" -> "Abu Dhabi". */
export const raceShort = (name: string | null | undefined) => (name ?? "").replace(/ Grand Prix\b/, "").trim();

const TEAMS: Record<string, string> = {
  mclaren: "McLaren", ferrari: "Ferrari", red_bull: "Red Bull", mercedes: "Mercedes", aston_martin: "Aston Martin",
  alpine: "Alpine", williams: "Williams", rb: "Racing Bulls", sauber: "Sauber", haas: "Haas", audi: "Audi",
  cadillac: "Cadillac", alphatauri: "AlphaTauri", toro_rosso: "Toro Rosso", alfa: "Alfa Romeo", renault: "Renault",
  racing_point: "Racing Point", force_india: "Force India",
};
const titled = (id: string) => id.replace(/_/g, " ").replace(/(^|\s)\p{L}/gu, (m) => m.toUpperCase());
export const teamName = (id: string | null | undefined) => (id ? (TEAMS[id] ?? titled(id)) : "");

/** The surname, from the season's driver list when it's loaded, otherwise read out of the id. */
export function surname(id: string | null | undefined, drivers?: Driver[] | null): string {
  if (!id) return "";
  return drivers?.find((d) => d.driver_id === id)?.family_name ?? titled(id.split("_").slice(-1)[0]);
}
export const fullName = (d: Driver | undefined) => (d ? `${d.given_name ?? ""} ${d.family_name ?? ""}`.trim() : "");

/** "2026_23" -> "R23". */
export const roundOf = (raceId: string) => `R${raceId.split("_")[1]}`;

/** "mediums", "hards", but "intermediates" and "full wets". */
export const compoundPlural = (c: string) => (c === "WET" ? "full wets" : `${c.toLowerCase()}s`);

/** "Pit lap 33 -> MEDIUM, Pit lap 45 -> SOFT" becomes "mediums on lap 33, softs on 45". */
export function planWords(plan: string): string {
  const stops = [...plan.matchAll(/lap (\d+) -> (\w+)/g)];
  if (!stops.length) return "no more stops";
  return stops.map(([, lap, c], i) => `${compoundPlural(c)} on ${i === 0 ? "lap " : ""}${lap}`).join(", ");
}

/** 1st, 2nd, 3rd, 11th. */
export const ordinal = (n: number) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th")}`;

/** 98.226 as 1:38.226. */
export const lapTime = (s: number | null) => (s == null ? "–" : `${Math.floor(s / 60)}:${(s % 60).toFixed(3).padStart(6, "0")}`);

const COUNT = ["no", "one", "two", "three", "four", "five"];
export const count = (n: number) => COUNT[n] ?? String(n);
export const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** In UTC, like the data: a race date read in local time lands a day early in the Americas. */
export const longDate = (iso: string) =>
  new Date(iso).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", timeZone: "UTC" });
export const shortDate = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

/** A probability as people say it: 40%, but 2.4% when it's small. */
export const pct = (v: number) => {
  const p = v * 100;
  if (p > 0 && p < 0.1) return "<0.1%";
  return `${p.toFixed(p > 0 && p < 9.95 ? 1 : 0)}%`;
};
/** A signed number with a real minus sign, and no sign on a number that rounds to zero. */
export const signed = (v: number | null | undefined, digits = 2) => {
  if (v == null) return "–";
  const text = Math.abs(v).toFixed(digits);
  return `${Number(text) === 0 ? "" : v > 0 ? "+" : "−"}${text}`;
};
