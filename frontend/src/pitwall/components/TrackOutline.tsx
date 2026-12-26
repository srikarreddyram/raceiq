/** Just the shape of the circuit, cropped to its own bounds: the page's one picture of where the race is. */

import { useLayoutEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { useAsync } from "../../api/useAsync";
import { C } from "../../design/tokens";

/** The drawn bounds of a path, padded, as a viewBox. The API's maps sit in a square with a lot of air. */
export function useCrop(d: string | undefined, pad: number) {
  const ref = useRef<SVGPathElement>(null);
  const [box, setBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  useLayoutEffect(() => {
    if (!d || !ref.current) return;
    const b = ref.current.getBBox();
    setBox({ x: b.x - pad, y: b.y - pad, w: b.width + 2 * pad, h: b.height + 2 * pad });
  }, [d, pad]);
  return { ref, box };
}

export function TrackOutline({ circuitId, width = 250, height = 130 }: { circuitId: string | undefined; width?: number; height?: number }) {
  const map = useAsync(() => api.circuitMap(circuitId!), [circuitId], Boolean(circuitId));
  // Nothing to draw for a circuit no one has lapped yet; the title carries on without it.
  if (!map.data || map.data.circuit_id !== circuitId) return <div style={{ width, height }} />;
  return <Outline data={map.data} width={width} height={height} />;
}

export function Outline({ data, width, height }: { data: { svg_path: string; start_finish: number[]; viewbox: number }; width: number; height: number }) {
  const { ref, box } = useCrop(data.svg_path, 14);
  const [sx, sy] = data.start_finish;
  return (
    <svg width={width} height={height} viewBox={box ? `${box.x} ${box.y} ${box.w} ${box.h}` : `0 0 ${data.viewbox} ${data.viewbox}`} aria-hidden style={{ display: "block" }}>
      <path ref={ref} d={data.svg_path} fill="none" stroke={C.ink} strokeWidth={5} strokeLinejoin="round" vectorEffect="non-scaling-stroke" style={{ strokeWidth: 3.5 }} />
      <circle cx={sx} cy={sy} r={(box?.w ?? 1000) / 45} fill="#E10600" />
    </svg>
  );
}
