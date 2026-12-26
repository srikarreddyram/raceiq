/**
 * The small shared pieces. Layout lives in global.css; these put the right
 * markup around it so every page is built the same way: a masthead, then
 * ruled sections, with method notes folded into <How>.
 */

import type { ReactNode } from "react";
import { compoundOnDark } from "./tokens";

/** Page title. `aside` is for a picture (a track outline), and is dropped on phones. */
export function Masthead({ title, children, aside }: { title: ReactNode; children?: ReactNode; aside?: ReactNode }) {
  return (
    <header className="masthead">
      <div style={{ minWidth: 0 }}>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {aside && <div className="aside">{aside}</div>}
    </header>
  );
}

export function Section({
  title,
  lede,
  aside,
  id,
  children,
}: {
  title: ReactNode;
  /** One sentence, only when the reader can't use the section without it. */
  lede?: ReactNode;
  aside?: ReactNode;
  id?: string;
  children: ReactNode;
}) {
  return (
    <section className="sec" id={id}>
      <div className="sec-h">
        <h2>{title}</h2>
        {aside}
      </div>
      {lede && <p className="lede">{lede}</p>}
      <div className="sec-b">{children}</div>
    </section>
  );
}

/** Where method, caveats and definitions go: one click away, out of the reader's path. */
export function How({ title = "How this is worked out", children }: { title?: string; children: ReactNode }) {
  return (
    <details className="how">
      <summary>{title}</summary>
      <div>{children}</div>
    </details>
  );
}

export function Figures({ small, children }: { small?: boolean; children: ReactNode }) {
  return <dl className={small ? "figs sm" : "figs"}>{children}</dl>;
}
export function Fig({ value, label, unit }: { value: ReactNode; label: ReactNode; unit?: string }) {
  return (
    <div className="fig">
      <dt>{label}</dt>
      <dd>
        {value}
        {unit && <small>{unit}</small>}
      </dd>
    </div>
  );
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="field">
      {label}
      {children}
    </label>
  );
}

export function Tabs<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A tyre as the broadcast draws it: black rubber, the compound's colour round the sidewall, its initial. */
export function Tyre({ compound, size = 26 }: { compound: string; size?: number }) {
  const colour = compoundOnDark(compound);
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" role="img" aria-label={compound.toLowerCase()} style={{ flex: "none", display: "block" }}>
      <title>{compound.toLowerCase()}</title>
      <circle cx="16" cy="16" r="16" fill="#15151E" />
      <path d="M8.2 25.3 A12.2 12.2 0 0 1 8.2 6.7 M23.8 6.7 A12.2 12.2 0 0 1 23.8 25.3" fill="none" stroke={colour} strokeWidth="3.2" />
      <text x="16" y="21.4" textAnchor="middle" fill={colour} fontFamily="'Titillium Web', Arial, sans-serif" fontWeight="700" fontSize="15.5">
        {compound[0]}
      </text>
    </svg>
  );
}

/** Loading: blocks the shape of what's coming, so the page doesn't jump when it lands. */
export function Skeleton({ heights = [180, 60, 220] }: { heights?: number[] }) {
  return (
    <div aria-busy="true" aria-label="Loading" style={{ display: "flex", flexDirection: "column", gap: 18, marginTop: 18 }}>
      {heights.map((h, i) => (
        <div key={i} className="sk" style={{ height: h, animationDelay: `${i * 0.12}s` }} />
      ))}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

/** An error names what the reader can go and check. */
export function ErrorState({ message }: { message: string }) {
  const offline = message.startsWith("Could not reach");
  return (
    <div className="error" role="alert">
      <b>{offline ? "The RaceIQ API isn't answering" : "That didn't work"}</b>
      {offline ? "Start it with: uv run uvicorn serving.api.main:app" : message}
    </div>
  );
}

export function KeyItem({ colour, shape = "dot", children }: { colour: string; shape?: "dot" | "line" | "dash"; children: ReactNode }) {
  return (
    <span>
      <i className={shape === "dot" ? undefined : shape} style={{ background: colour, borderTopColor: colour }} />
      {children}
    </span>
  );
}
