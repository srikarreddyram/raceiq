/**
 * A race drawn as tyre stints, start to flag, the way Pirelli and the
 * broadcast draw a strategy. Sits on carbon (.strip) so the tyre colours can
 * be the real ones, white hards included.
 *
 * Plain positioned elements rather than SVG: the bar stretches with the page
 * while its type stays the size it was set.
 */

import { capital } from "../../lib/names";
import { compoundOnDark } from "../../design/tokens";

export type Stint = {
  /** null: laps already run on tyres we aren't told about. */
  compound: string | null;
  from: number;
  to: number;
};
export type PitWindow = { from: number; to: number; label: string };

export function StrategyBar({
  totalLaps,
  stints,
  windows = [],
  holds = [],
  now,
}: {
  totalLaps: number;
  stints: Stint[];
  windows?: PitWindow[];
  /** Laps over which it's worth waiting for a safety car. */
  holds?: { from: number; to: number }[];
  /** The lap being called, for an in-race strip. */
  now?: number;
}) {
  const at = (lap: number) => `${(Math.max(0, Math.min(lap, totalLaps)) / totalLaps) * 100}%`;
  const width = (a: number, b: number) => `${(Math.max(b - a, 0) / totalLaps) * 100}%`;
  // Every ten laps, dropping one that would crowd the flag's own label.
  const ticks = Array.from({ length: Math.floor(totalLaps / 10) + 1 }, (_, i) => i * 10).filter((t) => t === 0 || totalLaps - t >= totalLaps * 0.15);

  return (
    <div className="bar" style={now != null ? { marginTop: 42 } : undefined}>
      {windows.length > 0 && (
        <div className="bar-over">
          {windows.map((w, i) => (
            <div key={i}>
              <div className="bar-mark" style={{ left: at(w.from), width: `max(${width(w.from, w.to)}, 6px)` }} />
              <div className="bar-label" style={w.from / totalLaps > 0.6 ? { right: `calc(100% - ${at(w.to)})` } : { left: at(w.from) }}>
                {w.label}
              </div>
            </div>
          ))}
        </div>
      )}
      <div className="bar-stints" role="img" aria-label={stints.map((s) => `${s.compound ?? "earlier stint"}, laps ${s.from} to ${s.to}`).join("; ")}>
        {stints.map((s, i) => {
          const laps = s.to - s.from;
          const share = laps / totalLaps;
          // The marker for the lap being called would cross this stint's label, so the label starts after it.
          const pushed = now != null && now > s.from && (s.to - now) / totalLaps > 0.2;
          return (
            <div
              key={i}
              className="bar-stint"
              style={{
                left: at(s.from),
                width: `calc(${width(s.from, s.to)} - ${i < stints.length - 1 ? 3 : 0}px)`,
                background: s.compound ? compoundOnDark(s.compound) : "#3A3A47",
                color: s.compound ? undefined : "#b9b9c4",
                paddingLeft: pushed ? `calc(${width(s.from, now)} + 14px)` : undefined,
              }}
            >
              {s.compound && share > 0.13 && <span>{share > 0.2 ? capital(s.compound.toLowerCase()) : s.compound[0]}</span>}
              {share > 0.08 && <small>{share > 0.2 ? `${laps} laps` : laps}</small>}
            </div>
          );
        })}
        {now != null && (
          <div aria-hidden className="bar-now" style={{ left: at(now) }}>
            <span>Now</span>
          </div>
        )}
      </div>
      {holds.length > 0 && (
        <div className="bar-under" aria-hidden>
          {holds.map((h, i) => (
            <div key={i} className="bar-hold" style={{ left: at(h.from), width: `max(${width(h.from, h.to)}, 6px)` }} />
          ))}
        </div>
      )}
      <div className="bar-axis" aria-hidden style={{ marginTop: holds.length ? 0 : 12 }}>
        {ticks.map((t) => (
          <span key={t} style={{ left: at(t) }}>
            {t === 0 ? "Start" : t}
          </span>
        ))}
        <span style={{ left: "100%" }}>Lap {totalLaps}</span>
      </div>
    </div>
  );
}
