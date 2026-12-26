/**
 * Design tokens for anything that can't be a class: SVG marks, recharts
 * props, and one-off inline styles. The same values are declared as custom
 * properties in global.css, which also holds the layout rules.
 *
 * Look: the official F1 app's light surfaces and carbon type, F1 red only
 * where something is active, constructor colours only for team-scoped marks.
 */

import type { CSSProperties } from "react";

export const C = {
  paper: "#FFFFFF",
  wash: "#F3F3F5", // selected rows, chart bands
  rule: "#E3E3E8", // hairlines and gridlines
  edge: "#C9C9D1", // control borders, axis lines
  mark: "#B4B4BF", // marks that aren't the point of the chart
  ink: "#15151E", // F1's carbon
  ink2: "#44444F", // secondary text
  ink3: "#6A6A75", // labels and axis ticks; 5:1 on white
  accent: "var(--rq-accent)", // F1 red, or a team's colour inside accentVars()
  red: "#C8102E", // bad, always with a word beside it
  amber: "#9A6200", // caution text; dark enough to read on white
  green: "#0B7A43", // good
} as const;

/** One family for everything. Titillium's digits are all the same width, so columns line up without a mono face. */
export const FONT = "'Titillium Web', 'Segoe UI', Arial, sans-serif";

export const svgText = (size = 13, weight = 400): CSSProperties => ({ fontFamily: FONT, fontSize: size, fontWeight: weight });

/**
 * Pirelli's colours, adjusted to read on white: the medium is a deeper
 * yellow and the hard a mid grey. Validated with the dataviz palette script;
 * the medium sits just under 3:1, so charts that use these name their series.
 */
export const COMPOUND_COLORS: Record<string, string> = {
  SOFT: "#D6231E",
  MEDIUM: "#C28F00",
  HARD: "#7C7C86",
  INTERMEDIATE: "#1E9E4A",
  WET: "#1F5FD1",
  // 2018 had three more dry compounds, all softer than the soft.
  SUPERSOFT: "#D9661F",
  ULTRASOFT: "#7A3FC4",
  HYPERSOFT: "#D13F86",
};

/** The colours as Pirelli prints them, for use on carbon: the strategy strip and the tyre badge. */
export const COMPOUND_ON_DARK: Record<string, string> = {
  SOFT: "#FF4A3D",
  MEDIUM: "#FFD12E",
  HARD: "#FFFFFF",
  INTERMEDIATE: "#49C96D",
  WET: "#5AA2FF",
  SUPERSOFT: "#FF9552",
  ULTRASOFT: "#B98AFF",
  HYPERSOFT: "#FF8FC4",
};

export function compoundColor(compound: string | null | undefined): string {
  return (compound && COMPOUND_COLORS[compound.toUpperCase()]) || C.ink3;
}
export function compoundOnDark(compound: string | null | undefined): string {
  return (compound && COMPOUND_ON_DARK[compound.toUpperCase()]) || C.mark;
}
