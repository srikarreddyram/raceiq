/**
 * How far a reader is through a column of steps beside a pinned figure, as
 * one number: 2.5 is halfway between the third step and the fourth.
 *
 * Measured from the steps themselves rather than from the page's scroll
 * offset, so it holds when the text wraps differently on a phone. The value
 * is rounded, so React re-renders only when the figure would visibly move.
 */

import { useEffect, useRef, useState } from "react";

export function useStoryScroll(steps: number) {
  const figure = useRef<HTMLDivElement>(null);
  const items = useRef<(HTMLElement | null)[]>([]);
  const [at, setAt] = useState(0);

  useEffect(() => {
    const read = () => {
      const mids = items.current.slice(0, steps).map((el) => {
        const r = el?.getBoundingClientRect();
        return r ? (r.top + r.bottom) / 2 : 0;
      });
      if (mids.length < steps || !figure.current) return;
      // The reading line: the middle of whatever part of the screen the text has to itself.
      const fig = figure.current.getBoundingClientRect();
      const stacked = fig.left <= (items.current[0]?.getBoundingClientRect().left ?? 0);
      const line = ((stacked ? fig.bottom : 56) + window.innerHeight) / 2;
      const next = mids.findIndex((m) => m > line);
      const value = next === -1 ? steps - 1 : next === 0 ? 0 : next - 1 + (line - mids[next - 1]) / (mids[next] - mids[next - 1]);
      setAt(Math.round(value * 100) / 100);
    };
    read();
    window.addEventListener("scroll", read, { passive: true });
    window.addEventListener("resize", read);
    return () => {
      window.removeEventListener("scroll", read);
      window.removeEventListener("resize", read);
    };
  }, [steps]);

  return { figure, items, at };
}
