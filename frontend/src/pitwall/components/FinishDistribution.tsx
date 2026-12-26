/**
 * The simulated finishing places. One chart, two questions: how likely is
 * exactly P5, and how likely is P5 or better. Podium places take the accent,
 * the other points places carbon, the rest grey.
 */

import { useMemo, useState } from "react";
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { KeyItem, Tabs } from "../../design/primitives";
import { C, svgText } from "../../design/tokens";
import { pct } from "../../lib/names";
import { AXIS_LINE, AXIS_TICK, TOOLTIP_STYLE } from "./chartStyle";

const colour = (position: number) => (position <= 3 ? C.accent : position <= 10 ? C.ink : C.mark);

export function FinishDistribution({ distribution, height = 250 }: { distribution: Record<string, number>; height?: number }) {
  const [view, setView] = useState<"exact" | "better">("exact");
  const data = useMemo(() => {
    const rows = Object.entries(distribution)
      .map(([position, probability]) => ({ position: Number(position), probability }))
      .sort((a, b) => a.position - b.position);
    if (view === "exact") return rows;
    let running = 0;
    return rows.map((r) => ({ ...r, probability: Math.min(1, (running += r.probability)) }));
  }, [distribution, view]);

  return (
    <div>
      <Tabs
        label="Which probability"
        value={view}
        onChange={setView}
        options={[
          { value: "exact", label: "Exactly here" },
          { value: "better", label: "Here or better" },
        ]}
      />
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={{ top: 26, right: 0, bottom: 0, left: 0 }} barCategoryGap={3}>
          <XAxis dataKey="position" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} tickFormatter={(p: number) => `P${p}`} interval={0} />
          <YAxis hide domain={[0, "dataMax"]} />
          <Tooltip
            cursor={{ fill: C.wash }}
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(p) => (view === "exact" ? `Finishes P${p}` : `P${p} or better`)}
            formatter={(v) => [pct(Number(v)), "Chance"]}
          />
          <Bar dataKey="probability" isAnimationActive={false}>
            {data.map((r) => (
              <Cell key={r.position} fill={colour(r.position)} />
            ))}
            {data.length <= 14 && (
              <LabelList dataKey="probability" position="top" fill={C.ink2} style={svgText(13)} formatter={(v) => (Number(v) >= 0.01 ? `${Math.round(Number(v) * 100)}%` : "")} />
            )}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="key" style={{ marginTop: 6 }}>
        <KeyItem colour={C.accent}>Podium</KeyItem>
        {data.length > 3 && <KeyItem colour={C.ink}>Points</KeyItem>}
        {data.length > 10 && <KeyItem colour={C.mark}>No points</KeyItem>}
      </div>
    </div>
  );
}
