/**
 * What every chart shares: quiet axes, one tooltip, and tick marks on round
 * numbers. ACCENT is the CSS variable, not a hex: SVG attributes resolve it,
 * so a chart inside a team-themed subtree draws in that team's colour.
 */

import { C, FONT } from "../../design/tokens";

export const AXIS_TICK = { fill: C.ink3, fontSize: 13, fontFamily: FONT };
export const AXIS_LINE = { stroke: C.edge };
export const GRID_STROKE = C.rule;
export const ACCENT = "var(--rq-accent)";
export const TOOLTIP_STYLE = {
  background: C.paper,
  border: `1px solid ${C.ink}`,
  borderRadius: 3,
  padding: "8px 11px",
  fontFamily: FONT,
  fontSize: 14,
  color: C.ink,
};

/**
 * Round-numbered ticks covering [lo, hi], and the domain they span. Left to
 * itself recharts divides the range evenly and labels it 8%, 23%, 0.33.
 */
export function niceAxis(lo: number, hi: number, target = 5): { ticks: number[]; domain: [number, number]; digits: number } {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { ticks: [0, 1], domain: [0, 1], digits: 0 };
  if (hi - lo < 1e-9) hi = lo + 1;
  const raw = (hi - lo) / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const start = Math.floor(lo / step + 1e-9) * step;
  const ticks: number[] = [];
  for (let t = start; t < hi + step - 1e-9; t += step) ticks.push(Number(t.toFixed(10)));
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (Math.abs(step / mag - 2.5) < 1e-9 ? 1 : 0));
  return { ticks, domain: [ticks[0], ticks[ticks.length - 1]], digits };
}

/** Lap numbers along the bottom, leaving room for the "Lap 69" that ends the axis. `px` is the axis's width. */
export const lapTicks = (laps: number, px: number): number[] =>
  niceAxis(0, laps, px < 480 ? 4 : 7).ticks.filter((t) => t > 0 && ((laps - t) / laps) * px > 60);

/** Every nth category, so round labels never collide. */
export const everyNth = (n: number, max = 12) => Math.max(0, Math.ceil(n / max) - 1);
