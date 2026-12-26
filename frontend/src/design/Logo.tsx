/**
 * The RaceIQ mark: three bars rising left to right on the lean of a speed
 * line, the tallest in F1 red. The wordmark is Titillium bold italic, "RACE"
 * in the surface's ink and "IQ" in red.
 */

import { C, FONT } from "./tokens";
import { DEFAULT_ACCENT } from "./theme";

function LogoMark({ size, ink }: { size: number; ink: string }) {
  // Parallelograms on a 32x32 grid, 6 wide, each leaning 16 degrees.
  const lean = Math.tan((16 * Math.PI) / 180);
  const bar = (x: number, h: number, fill: string) => {
    const dx = h * lean;
    return <path d={`M${x + dx} ${32 - h} L${x + dx + 6} ${32 - h} L${x + 6} 32 L${x} 32 Z`} fill={fill} />;
  };
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      {bar(0.5, 14, ink)}
      {bar(8.5, 22, ink)}
      {bar(16.5, 32, DEFAULT_ACCENT)}
    </svg>
  );
}

export function Logo({ height = 24, onDark = false }: { height?: number; onDark?: boolean }) {
  const ink = onDark ? "#FFFFFF" : C.ink;
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: height * 0.28 }} role="img" aria-label="RaceIQ">
      <LogoMark size={height} ink={ink} />
      <span style={{ fontFamily: FONT, fontWeight: 700, fontStyle: "italic", fontSize: height, letterSpacing: "-0.02em", lineHeight: 1, color: ink }}>
        RACE<span style={{ color: DEFAULT_ACCENT }}>IQ</span>
      </span>
    </span>
  );
}
