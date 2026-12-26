/**
 * Mirrors serving/api/schemas.py exactly. Any field that's optional there
 * is optional here — the Gold layer genuinely has nulls (a circuit's
 * first-ever race has no prior-race history, a driver mid-season may have
 * no constructor yet), and pretending otherwise just moves the crash from
 * the API boundary into a component.
 */

export type Circuit = {
  circuit_id: string;
  name: string;
  country: string;
  locality: string;
  latitude: number;
  longitude: number;
};

export type CircuitProfile = Circuit & {
  prior_races_at_circuit: number | null;
  historical_sc_rate: number | null;
  circuit_baseline_track_temp: number | null;
};

export type CornerNode = {
  number: string;
  x: number;
  y: number;
  speed_class: "slow" | "medium" | "fast";
  min_speed_kph: number;
  radius_m: number | null;
};

/** GET /circuits/{id}/map — coordinates live in a square viewBox of side `viewbox`. */
export type CircuitMap = {
  circuit_id: string;
  reference_race_id: string;
  reference_season: number;
  viewbox: number;
  svg_path: string;
  start_finish: [number, number];
  sector_boundaries: [number, number][];
  corners: CornerNode[];
  // null when the reference race's regulations have no DRS (2026+) or DRS
  // wasn't observed — never [] meaning "has none".
  drs_zones: string[] | null;
  lap_length_m: number;
  corner_count: number;
  slow_corner_count: number;
  medium_corner_count: number;
  fast_corner_count: number;
  slow_corner_pct: number | null;
  avg_corner_radius_m: number | null;
  total_braking_distance_m: number;
  elevation_range_m: number;
  elevation_variance: number;
  sector1_avg_speed: number | null;
  sector2_avg_speed: number | null;
  sector3_avg_speed: number | null;
  downforce_demand_index: number;
  drs_zone_total_length_m: number | null;
  pit_lane_delta: number;
  tyre_stress_index: number | null;
  track_evolution_rate: number | null;
  detection_recall: number | null;
  detected_corner_count: number;
};

export type Driver = {
  driver_id: string;
  driver_code: string | null;
  given_name: string | null;
  family_name: string | null;
  nationality: string | null;
  season: number;
  constructor_id: string | null;
};

export type Race = {
  race_id: string;
  season: number;
  round: number;
  circuit_id: string;
  name: string;
  date: string;
};

export type LapTimePrediction = {
  driver_id: string;
  lap_number: number;
  predicted_next_lap_time_seconds: number;
  actual_current_lap_time_seconds: number;
};

export type ScoredStrategy = {
  action: string;
  /** The same strategy as data, so it can be re-simulated or charted
   *  without parsing `action`'s display text. */
  pit_plan: PitPlan;
  win_probability: number;
  podium_probability: number;
  expected_finish: number;
  expected_points: number;
  risk_score: number;
  strategy_score: number;
};

/** The top-ranked strategy carries its full outcome distribution too. */
export type RecommendedStrategy = ScoredStrategy & {
  points_probability: number;
  safety_car_encounter_rate: number;
  finish_distribution: Record<string, number>;
};

export type StrategyRecommendation = {
  circuit_id: string;
  driver_id: string;
  team_id: string;
  current_lap: number;
  laps_remaining: number;
  /** The car's situation on the lap being called. */
  now: {
    position: number;
    compound: string;
    tyre_age: number;
    gap_ahead: number | null;
    driver_ahead: string | null;
    gap_behind: number | null;
  };
  n_simulations: number;
  n_candidates_evaluated: number;
  /** Independent cross-checks from the Win Probability / Race Position
   *  classifiers — deliberately NOT the simulation's own numbers. */
  win_probability_model_estimate: number;
  expected_finish_model_estimate: number;
  recommended_strategy: RecommendedStrategy;
  reasoning: string[];
  alternatives: ScoredStrategy[];
};

export type SimulationOutcome = {
  action: string;
  win_probability: number;
  podium_probability: number;
  points_probability: number;
  expected_finish: number;
  expected_points: number;
  risk_score: number;
  /** Keyed by finishing position; JSON object keys arrive as strings. */
  finish_distribution: Record<string, number>;
};

export type PitPlan = [number, string][];

export type Team = { team_id: string; name: string; season: number };

export type EstimatePoint = { race_id: string; value: number | null; ci95: [number, number] | null; n: number };

export type CarCharacteristic = {
  key: string;
  label: string;
  unit: string;
  kind: "mean" | "correlation";
  better: "lower" | "higher" | null;
  description: string;
  value: number | null;
  ci95: [number, number] | null;
  n: number;
  field_mean: number | null;
  field_min: number | null;
  field_max: number | null;
  rank: number | null;
  teams_ranked: number;
  trajectory: EstimatePoint[];
};

export type TyreWindowPoint = {
  race_id: string;
  race_name: string;
  track_temp: number | null;
  circuit_baseline_track_temp: number | null;
  degradation_vs_field: number | null;
};

/** GET /teams/{id}/car-profile — every completed race of the season included. */
export type CarProfile = {
  team_id: string;
  season: number;
  races_observed: number;
  last_race_id: string;
  min_races_for_confidence: number;
  characteristics: CarCharacteristic[];
  tyre_window: TyreWindowPoint[];
  seeded_priors: Record<string, unknown> | null;
  seeded_priors_note: string;
};

export type CurvePoint = { tyre_age: number; median_delta_s: number; p25_delta_s: number; p75_delta_s: number; laps: number };

export type CompoundReport = {
  compound: "SOFT" | "MEDIUM" | "HARD";
  stints: number;
  wear_s_per_lap: number | null;
  wear_ci95: [number, number] | null;
  field_wear_s_per_lap: number | null;
  curve: CurvePoint[];
  field_curve: CurvePoint[];
  by_race: { race_id: string; track_temp: number; wear_s_per_lap: number; laps: number }[];
};

export type RemainingLifeLap = {
  driver_id: string;
  lap_number: number;
  stint_number: number;
  compound: string;
  tyre_age: number;
  predicted_remaining: number;
  actual_remaining: number;
};

/** GET /teams/{id}/tyres — fuel-corrected wear, see car_profiles/degradation_curves.py. */
export type TyreReport = {
  team_id: string;
  season: number;
  fuel_track_seconds_per_lap: number;
  compounds: CompoundReport[];
  remaining_life: { race_id: string; laps: RemainingLifeLap[] } | null;
};

export type DriverRaceResult = {
  race_id: string;
  race_name: string | null;
  circuit_id: string | null;
  team_id: string | null;
  grid: number | null;
  position: number | null;
  classified: boolean;
  status: string | null;
  points: number | null;
  teammate_id: string | null;
  teammate_position: number | null;
  teammate_gap_s: number | null;
  teammate_gap_laps: number | null;
};

export type DriverProfile = {
  driver_id: string;
  code: string | null;
  given_name: string | null;
  family_name: string | null;
  nationality: string | null;
  season: number;
  seasons: number[];
  summary: {
    races: number;
    points: number | null;
    wins: number;
    podiums: number;
    not_classified: number;
    avg_grid: number | null;
    avg_finish: number | null;
    ahead_of_teammate: number;
    head_to_head_races: number;
    median_teammate_gap_s: number | null;
  };
  races: DriverRaceResult[];
  career: {
    season: number;
    era: string;
    teams: string[];
    races: number;
    points: number | null;
    wins: number;
    podiums: number;
    avg_finish: number | null;
    not_classified: number;
    median_teammate_gap_s: number | null;
  }[];
  circuits: {
    circuit_id: string;
    circuit_name: string | null;
    races: number;
    best_finish: number | null;
    avg_finish: number | null;
    wins: number;
    last_race_id: string;
    last_position: number | null;
    last_status: string | null;
    median_teammate_gap_s: number | null;
  }[];
  wet_dry: {
    era: string;
    dry_laps: number;
    wet_laps: number;
    wet_races: number;
    dry_teammate_gap_s: number | null;
    wet_teammate_gap_s: number | null;
    dry_field_delta_s: number | null;
    wet_field_delta_s: number | null;
  }[];
  min_wet_laps: number;
};

export type MetricComparison = { current: number; baseline: number | null; status: "ok" | "WARN" | "no baseline" };

export type ModelHealth = {
  experiment: string;
  label: string;
  kind: string;
  evaluated_at: string;
  status: "ok" | "warn" | "skipped";
  n_rows: number | null;
  n_races: number | null;
  per_race_metric: string;
  per_race_lower_is_better: boolean;
  per_race_baseline: number | null;
  metrics: Record<string, MetricComparison>;
  per_race: { race_id: string; n_rows: number; value: number | null }[];
  feature_drift: { feature: string; psi: number; null_p95: number; drifted: boolean }[];
  notes: string[];
};

export type LapTimeOverlay = {
  race_id: string;
  driver_id: string;
  laps: { lap_number: number; predicted: number; actual: number; stable: boolean }[];
  mae_stable: number | null;
};

export type ProfileConfidencePoint = {
  races: number;
  median_relative_halfwidth: number;
  p25_relative_halfwidth: number;
  p75_relative_halfwidth: number;
  distinct_share: number;
  pairs: number;
};

export type WaitWindow = {
  open_lap: number;
  pull_the_plug_lap: number;
  latest_safe_lap: number;
  caution_saving_seconds: number;
  per_lap_caution_probability: number;
  has_window: boolean;
  reason: string;
};

export type PlannedStop = {
  stop_number: number;
  compound: string;
  window_open: number;
  window_close: number;
  nominal_lap: number;
  wait: WaitWindow | null;
};

/** GET /races/{id}/plan — the race weekend planner (race_plan/). */
export type RacePlan = {
  race_id: string;
  race_name: string;
  circuit_id: string;
  circuit_name: string | null;
  date: string;
  driver_id: string;
  team_id: string;
  grid_position: number;
  actual_grid_position: number | null;
  grid_is_expected: boolean;
  total_laps: number;
  laps_known: boolean;
  is_future: boolean;
  prior_races_at_circuit: number | null;
  n_simulations: number;
  conditions: {
    track_temp: number;
    air_temp: number;
    rain_expected: boolean;
    circuit_baseline_track_temp: number | null;
    historical_sc_rate: number | null;
    historical_overtaking_rate: number | null;
    pit_loss_seconds: number;
    cold_start_circuit: boolean;
    source: "measured" | "forecast" | "typical" | "override";
    note: string;
    rain_probability: number | null;
  };
  starting_compound: string;
  compound_sequence: string[];
  compound_choice_is_decisive: boolean;
  start_tyre_basis: string;
  start_tyre_share: number | null;
  /** What cars most often start on here, whatever the plan picked. */
  usual_start_compound: string | null;
  usual_start_share: number | null;
  stops: PlannedStop[];
  expected_finish: number;
  win_probability: number;
  points_probability: number;
  expected_points: number;
  /** The same car on a typical strategy for this circuit — the validated number. */
  typical_expected_finish: number | null;
  typical_win_probability: number | null;
  typical_points_probability: number | null;
  typical_expected_points: number | null;
  strategy_edge_note: string;
  rival_stops_source: string;
  qualifying_in_pace: boolean;
  starting_options: { starting_compound: string; plan: string; strategy_score: number; expected_finish: number; expected_points: number }[];
  tyres: {
    allocation: Record<string, number>;
    race_reserved: Record<string, number>;
    quali_reserved: Record<string, number>;
    practice_budget: Record<string, number>;
    used_in_practice: { compound: string; laps_run: number; first_session: string; sessions: string[] }[];
    warnings: string[];
  };
  wet_plan: WetPlan | null;
};

export type StandingEntry = { id: string; name: string; team_id: string | null; points: number; wins: number };
export type Standings = { season: number; through_race_id: string; drivers: StandingEntry[]; constructors: StandingEntry[] };

export type TeamSpeed = {
  team_id: string;
  name: string;
  races: number;
  top_speed_delta_kph: number;
  top_speed_ci95: [number, number] | null;
  median_trap_kph: number;
  pace_delta_s: number;
  pace_ci95: [number, number] | null;
  reading: string;
  by_race: { race_id: string; circuit_name: string; trap_kph: number; trap_delta_kph: number; pace_delta_s: number }[];
};

/** GET /teams/speed — straight-line speed against overall pace, 2023 onwards. */
export type SpeedProfile = { season: number; races: number; teams: TeamSpeed[] };

/** GET /calendar — every round of a season, run or not. */
export type CalendarRound = Race & { circuit_name: string; country: string; has_results: boolean };

export type LongRunDriver = {
  driver_id: string;
  code: string;
  team_id: string;
  mean_lap: number;
  gap: number;
  sd: number | null;
  push_laps: number;
  /** False when the average is over too few laps to rank; those come last. */
  ranked: boolean;
  compounds: string[];
  deg_soft: number | null;
  deg_medium: number | null;
  deg_hard: number | null;
};
export type LongRunTeam = {
  team_id: string;
  team_name: string;
  drivers: string[];
  mean_lap: number;
  gap: number;
  push_laps: number;
  ranked: boolean;
  deg_soft: number | null;
  deg_medium: number | null;
  deg_hard: number | null;
};
export type LongRunLap = {
  code: string;
  driver_id: string;
  team_id: string;
  session: string;
  run: number;
  compound: string | null;
  tyre_age: number | null;
  lap_time: number;
};
export type LongRuns = {
  race_id: string;
  sessions_available: string[];
  default_session: string | null;
  session: string | null;
  drivers: LongRunDriver[];
  teams: LongRunTeam[];
  laps: LongRunLap[];
  wear: { compound: string; practice: number | null; history: number; used: number }[];
  practice_in_plan: boolean;
  evidence: string;
};

export type WetPlan = {
  chance_at_start: number | null;
  chance_during: number | null;
  hourly: { hour_utc: string; rain_probability: number | null; rain_mm: number | null }[];
  leads: boolean;
  start_tyre: string;
  calls: { title: string; text: string }[];
  source: "forecast" | "typical" | "measured" | "override";
};

export type PredictedCar = { driver_id: string; grid: number; expected_finish: number; win_probability: number | null; actual: number | null };
export type RecordedRace = {
  race_id: string;
  race_name: string | null;
  recorded_at: string;
  cars: number;
  grid_real: boolean;
  wet_plan_led: boolean;
  score: {
    cars: number;
    mae: number;
    mae_grid: number;
    rank_corr: number;
    rank_corr_grid: number;
    winner_called: boolean;
    podium_hits: number;
    stops_right: number;
    start_tyre_right: number;
    wet_plan_led: boolean;
    field_started_on_wet_tyres: number;
  } | null;
  top: PredictedCar[];
};

/* Races already run: race_history/ */

export type LapSpan = { kind: "sc" | "vsc" | "red"; from: number; to: number };
export type Stint = { compound: string | null; from: number; to: number; used: boolean | null; /** Fitted under a red flag. */ free: boolean; lap_s: number | null; /** Seconds a lap against the average car on the same laps. */ pace: number | null };
export type PitVisit = {
  lap: number;
  kind: "tyres" | "red_flag" | "no_tyres";
  under: "green" | "sc" | "vsc" | "red";
  tyre_on: string | null;
  pit_s: number | null;
};
export type Cause = "start" | "on_track" | "stops" | "red_flag" | "retired" | "penalties";
export type ReportCar = {
  driver_id: string;
  code: string;
  name: string;
  surname: string;
  team_id: string;
  /** 0 is a pit-lane start. */
  grid: number;
  position: number;
  status: string;
  classified: boolean;
  started: boolean;
  laps: number;
  laps_down: number;
  points: number;
  gap_s: number | null;
  best_lap: number | null;
  /** Seconds a lap behind the quickest, on equal tyres at the same point of the race. */
  pace: number | null;
  pace_se: number | null;
  pace_laps: number;
  gains: Record<Cause, number> | null;
  passes: number | null;
  passed: number | null;
  stops: number | null;
  laps_led: number | null;
  /** Wear beyond what its tyres cost everyone else, s/lap per lap of age. */
  tyre_care: number | null;
  tyre_care_se: number | null;
  stints: Stint[];
  visits: PitVisit[];
  places: (number | null)[];
  gaps: (number | null)[];
};
export type RaceCompound = {
  compound: string;
  wet: boolean;
  cars: number;
  started: number;
  stints: number;
  laps: number;
  share: number;
  typical: number | null;
  longest: number;
  longest_by: string;
  measured_laps: number;
  level: number | null;
  level_se: number | null;
  wear: number | null;
  wear_se: number | null;
};
export type TyreAge = { compound: string; age_from: number; age_to: number; pace: number; se: number; laps: number };
export type RaceTyres = {
  compounds: RaceCompound[];
  /** Null for a wet race, or one with too little clean running to compare tyres. */
  reference: string | null;
  curve: TyreAge[];
  wear: number | null;
  usual_wear: number | null;
  stop_cost_s: number | null;
  /** Seconds lost over the race with one, two and three stops. */
  by_stops: number[] | null;
  crossover: { from: number; to: number; quicker: string; by: number }[];
};
export type RacePhase = {
  kind: "green" | "sc" | "vsc" | "red";
  from: number;
  to: number;
  leader: string | null;
  passes: number;
  stops: number;
  out: string[];
  quickest: string[];
  quickest_by: number | null;
};
export type RacePlanRun = { compounds: string[]; drivers: string[]; best: number; finish: number; gained: number; changes: { first: number; usual: number; last: number }[] };
export type RaceReport = {
  race_id: string;
  season: number;
  round: number;
  name: string;
  date: string;
  circuit_id: string;
  circuit_name: string | null;
  laps: number;
  has_laps: boolean;
  wet: boolean;
  track_temp: number | null;
  margin_s: number | null;
  lead_changes: number | null;
  passes: number | null;
  not_classified: number;
  stops_per_car: number | null;
  pit_lane_s: number | null;
  season_usual: { margin_s: number | null; lead_changes: number | null; passes: number | null; not_classified: number | null; stops_per_car: number | null };
  story: { title: string; text: string }[];
  spans: LapSpan[];
  cars: ReportCar[];
  tyres: RaceTyres | null;
  strategies: RacePlanRun[];
  phases: RacePhase[];
  undercuts: { lap: number; chaser: string; target: string; kind: "undercut" | "overcut"; worked: boolean; answer_lap: number }[];
  /** Null when race control's messages weren't collected for the race. */
  penalties: { driver_id: string; lap: number | null; penalty: string; reason: string | null }[] | null;
  timing_faults: string[];
};

export type StatBy = "driver" | "team" | "circuit" | "season" | "race";
export type StatInfo = {
  key: string;
  group: string;
  name: string;
  what: string;
  unit: string;
  digits: number;
  low_first: boolean;
  signed: boolean;
  by: StatBy[];
};
export type StatRow = {
  id: string;
  name: string;
  race_id: string | null;
  driver_id: string | null;
  team_id: string | null;
  value: number;
  low: number | null;
  high: number | null;
  n: number;
  ranked: boolean;
  rank: number | null;
  seasons: { season: number; value: number; n: number }[];
};
export type StatAnswer = { stat: StatInfo; by: StatBy; races: number; of: string; least: number; rows: StatRow[] };
