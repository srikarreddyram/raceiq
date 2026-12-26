/**
 * The circuit, drawn by track_maps/ from one reference lap of position
 * telemetry: one path, a numbered circle per corner, no charting library.
 *
 * Corners are filled by apex speed on one ramp, light for slow to dark for
 * fast, because speed is an amount and not a verdict. DRS zones are drawn only when the
 * API has them: null means the reference lap ran under rules without DRS.
 */

import { useMemo, useState } from "react";
import type { CircuitMap, CornerNode } from "../../api/types";
import { KeyItem } from "../../design/primitives";
import { Sized } from "../../design/Sized";
import { C, svgText } from "../../design/tokens";
import { useCrop } from "./TrackOutline";

const SPEED: Record<CornerNode["speed_class"], { fill: string; text: string; label: string }> = {
  slow: { fill: "#FFFFFF", text: C.ink, label: "Slow, under 120 km/h" },
  medium: { fill: "#B4B4BF", text: C.ink, label: "Medium" },
  fast: { fill: C.ink, text: "#FFFFFF", label: "Fast, over 200 km/h" },
};
const DRS = "#1F5FD1";

/** Where a sector's label goes: across the track from the line, on whichever side has more room. */
function sectorLabel([x, y]: number[], points: number[][], reach: number) {
  const i = points.reduce((best, p, k) => (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(points[best][0] - x, points[best][1] - y) ? k : best), 0);
  const [a, b] = [points[(i - 2 + points.length) % points.length], points[(i + 2) % points.length]];
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const [nx, ny] = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
  const room = (side: number) => Math.min(...points.map((p) => Math.hypot(p[0] - x - side * nx * reach, p[1] - y - side * ny * reach)));
  const side = room(1) >= room(-1) ? 1 : -1;
  return { nx, ny, x: x + side * nx * reach, y: y + side * ny * reach };
}

export function TrackMap(props: { map: CircuitMap }) {
  return <Sized>{(w) => <Drawing W={w} {...props} />}</Sized>;
}

function Drawing({ W, map }: { W: number; map: CircuitMap }) {
  const [hovered, setHovered] = useState<CornerNode | null>(null);
  const { ref, box } = useCrop(map.svg_path, W < 560 ? 80 : 44);
  const [sx, sy] = map.start_finish;
  // Marks are sized against the cropped drawing so every circuit's look the same on screen, and up on a phone.
  const u = (Math.max(box?.w ?? map.viewbox, (box?.h ?? map.viewbox) * 1.5) / 900) * (W < 560 ? 1.6 : 1);
  const points = useMemo(() => [...map.svg_path.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]), [map.svg_path]);

  return (
    <div>
      <div style={{ position: "relative" }}>
        <svg
          viewBox={box ? `${box.x} ${box.y} ${box.w} ${box.h}` : `0 0 ${map.viewbox} ${map.viewbox}`}
          style={{ width: "100%", maxHeight: 560, display: "block" }}
          role="img"
          aria-label={`Track map with ${map.corner_count} corners`}
        >
          <path ref={ref} d={map.svg_path} fill="none" stroke={C.ink} strokeWidth={7 * u} strokeLinejoin="round" />
          {map.drs_zones?.map((zone, i) => (
            <path key={i} d={zone} fill="none" stroke={DRS} strokeWidth={7 * u} />
          ))}
          {map.sector_boundaries.map((p, i) => {
            const l = sectorLabel(p, points, 30 * u);
            const t = 13 * u;
            return (
              <g key={i}>
                <line x1={p[0] - l.nx * t} y1={p[1] - l.ny * t} x2={p[0] + l.nx * t} y2={p[1] + l.ny * t} stroke={C.ink3} strokeWidth={3 * u} />
                <text x={l.x} y={l.y + 6 * u} textAnchor="middle" fill={C.ink3} style={svgText(17 * u, 700)}>
                  S{i + 2}
                </text>
              </g>
            );
          })}
          <rect x={sx - 4 * u} y={sy - 17 * u} width={8 * u} height={34 * u} fill="#E10600" />
          {map.corners.map((c) => (
            <g key={c.number} onMouseEnter={() => setHovered(c)} onMouseLeave={() => setHovered(null)}>
              <circle cx={c.x} cy={c.y} r={(hovered?.number === c.number ? 18 : 14.5) * u} fill={SPEED[c.speed_class].fill} stroke={C.ink} strokeWidth={2 * u} />
              <text x={c.x} y={c.y + 5.6 * u} textAnchor="middle" fill={SPEED[c.speed_class].text} style={svgText(16 * u, 700)} pointerEvents="none">
                {c.number}
              </text>
            </g>
          ))}
        </svg>
        {hovered && (
          <div className="tip" style={{ position: "absolute", top: 0, right: 0 }}>
            <b>Turn {hovered.number}</b>
            {hovered.min_speed_kph.toFixed(0)} km/h at the apex
            {hovered.radius_m != null && `, ${hovered.radius_m.toFixed(0)} m radius`}
          </div>
        )}
      </div>
      <div className="key" style={{ marginTop: 14 }}>
        {(["slow", "medium", "fast"] as const).map((s) => (
          <span key={s}>
            <i style={{ background: SPEED[s].fill, border: `1.5px solid ${C.ink}`, width: 13, height: 13 }} />
            {SPEED[s].label}
          </span>
        ))}
        {map.drs_zones && (
          <KeyItem colour={DRS} shape="line">
            DRS zone
          </KeyItem>
        )}
        <KeyItem colour="#E10600" shape="line">
          Start and finish
        </KeyItem>
        {map.sector_boundaries.length > 0 && <span className="sub">S2, S3: where those sectors start</span>}
      </div>
    </div>
  );
}
