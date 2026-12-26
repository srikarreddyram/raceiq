/**
 * Hands a chart the width it really has. SVGs drawn to a fixed viewBox shrink
 * their text along with everything else, which is unreadable on a phone;
 * drawing to the measured width keeps type the size it was set.
 */

import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

export function Sized({ children }: { children: (width: number) => ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const watch = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, []);
  return <div ref={ref}>{width > 0 && children(width)}</div>;
}
