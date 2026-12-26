/**
 * Season and team, shared by everything on the Cars page. The team list comes
 * from the season itself, so 2026 offers Cadillac and Audi and 2019 offers
 * Toro Rosso: the grid as it was, not today's names projected backwards.
 */

import { useEffect, useState } from "react";
import { api } from "../../api/client";
import { useAsync } from "../../api/useAsync";
import { Field } from "../../design/primitives";
import { teamName } from "../../lib/names";

const SEASONS = [2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018];

export function SeasonSelect({ value, onChange }: { value: number; onChange: (s: number) => void }) {
  return (
    <Field label="Season">
      <select className="ctl" value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {SEASONS.map((s) => (
          <option key={s}>{s}</option>
        ))}
      </select>
    </Field>
  );
}

export function useTeamSelection() {
  const [season, setSeason] = useState(SEASONS[0]);
  const [teamId, setTeamId] = useState("");
  const teams = useAsync(() => api.teams(season), [season]);
  const standings = useAsync(() => api.standings(season), [season]);
  const settled = !teams.loading && !standings.loading;

  // Default to the constructors' leader once both lists are in. Choosing as
  // soon as the teams arrived picked whoever came first in the alphabet.
  useEffect(() => {
    if (!settled || !teams.data?.length || teams.data.some((t) => t.team_id === teamId)) return;
    const leader = standings.data?.constructors.find((c) => teams.data!.some((t) => t.team_id === c.id));
    setTeamId(leader?.id ?? teams.data[0].team_id);
  }, [settled, teams.data, standings.data, teamId]);

  // Championship order, which is how anyone who follows the sport would list them.
  const order = new Map(standings.data?.constructors.map((c, i) => [c.id, i]));
  const list = [...(teams.data ?? [])].sort((a, b) => (order.get(a.team_id) ?? 99) - (order.get(b.team_id) ?? 99));
  const ready = settled && Boolean(teams.data?.some((t) => t.team_id === teamId));
  return { season, setSeason, teamId, setTeamId, list, error: teams.error, ready, teamName: teamName(teamId) };
}

export type TeamSelection = ReturnType<typeof useTeamSelection>;

export function TeamPicker({ state }: { state: TeamSelection }) {
  return (
    <div className="controls">
      <Field label="Team">
        <select className="ctl" value={state.teamId} onChange={(e) => state.setTeamId(e.target.value)}>
          {state.list.map((t) => (
            <option key={t.team_id} value={t.team_id}>
              {teamName(t.team_id)}
            </option>
          ))}
        </select>
      </Field>
      <SeasonSelect value={state.season} onChange={state.setSeason} />
    </div>
  );
}
