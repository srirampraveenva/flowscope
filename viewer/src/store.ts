// Application state: one reducer owns runs, playback position and view options.

import type { Health, Sensitivity } from "./lib/api";
import { nearestStep, type Run } from "./lib/fscope";

export const PALETTE = [
  "#4cc9f0",
  "#f78c6b",
  "#a3e635",
  "#c084fc",
  "#facc15",
  "#f472b6",
  "#2dd4bf",
  "#fb7185",
  "#93c5fd",
  "#fdba74",
];

export interface RunEntry {
  run: Run;
  color: string;
  visible: boolean;
}

export type Source = "loading" | "server" | "static";

export interface ViewOptions {
  trails: boolean;
  arrows: boolean;
  x1hat: boolean;
  /** Draw the model's velocity field behind 2-D points (live server only). */
  field: boolean;
}

export interface BrushState {
  enabled: boolean;
  size: number;
  /** Pixel mask (height * width) in [0, 1] for the active image run, or null. */
  mask: Float32Array | null;
  width: number;
  height: number;
}

export interface State {
  source: Source;
  health: Health | null;
  runs: RunEntry[];
  active: string | null;
  step: number;
  playing: boolean;
  selected: number | null;
  view: ViewOptions;
  brush: BrushState;
  /** Sensitivity results from the server, by run name. Server run names are never reused. */
  sensitivity: Record<string, Sensitivity>;
  message: string | null;
  loadError: string | null;
}

export const initialState: State = {
  source: "loading",
  health: null,
  runs: [],
  active: null,
  step: 0,
  playing: false,
  selected: null,
  view: { trails: true, arrows: false, x1hat: false, field: false },
  brush: { enabled: false, size: 2, mask: null, width: 0, height: 0 },
  sensitivity: {},
  message: null,
  loadError: null,
};

export type Action =
  | { type: "source"; source: Source; health?: Health | null }
  | { type: "addRuns"; runs: Run[]; activate?: string | null; show?: boolean; showNames?: string[] }
  | { type: "setActive"; name: string }
  | { type: "toggleVisible"; name: string }
  | { type: "removeRun"; name: string }
  | { type: "setStep"; step: number }
  | { type: "stepBy"; delta: number }
  | { type: "tick" }
  | { type: "setPlaying"; playing: boolean }
  | { type: "select"; sample: number | null }
  | { type: "view"; key: keyof ViewOptions; value: boolean }
  | { type: "brush"; patch: Partial<BrushState> }
  | { type: "sensitivity"; result: Sensitivity }
  | { type: "loadError"; error: string | null };

export function activeRun(state: State): Run | null {
  return state.runs.find((e) => e.run.name === state.active)?.run ?? null;
}

export function activeEntry(state: State): RunEntry | null {
  return state.runs.find((e) => e.run.name === state.active) ?? null;
}

/** Entries drawn alongside the active run, active last so it is on top. */
export function drawnEntries(state: State): RunEntry[] {
  const others = state.runs.filter((e) => e.visible && e.run.name !== state.active);
  const act = activeEntry(state);
  return act ? [...others, act] : others;
}

/** Drawn entries whose samples have the same shape as the active run, so their numbers compare. */
export function comparableEntries(state: State): RunEntry[] {
  const act = activeRun(state);
  if (!act) return [];
  const shape = act.sampleShape.join(",");
  return drawnEntries(state).filter((e) => e.run.sampleShape.join(",") === shape);
}

export function currentT(state: State): number {
  const run = activeRun(state);
  return run ? run.ts[Math.min(state.step, run.steps)] : 0;
}

export function stepFor(run: Run, t: number): number {
  return nearestStep(run, t);
}

function nextColor(used: Set<string>, index: number): string {
  for (const c of PALETTE) if (!used.has(c)) return c;
  return PALETTE[index % PALETTE.length];
}

function clampStep(run: Run | null, step: number): number {
  if (!run) return 0;
  return Math.max(0, Math.min(run.steps, Math.round(step)));
}

function wantVisible(action: { show?: boolean; showNames?: string[] }, name: string): boolean | undefined {
  if (action.showNames) return action.showNames.includes(name);
  return action.show;
}

function switchActive(state: State, name: string): State {
  const prev = activeRun(state);
  const next = state.runs.find((e) => e.run.name === name)?.run;
  if (!next) return state;
  const t = prev ? prev.ts[Math.min(state.step, prev.steps)] : 0;
  const sameBatch = prev && prev.batch === next.batch;
  return {
    ...state,
    active: name,
    step: nearestStep(next, t),
    selected: sameBatch ? state.selected : null,
    runs: state.runs.map((e) => (e.run.name === name ? { ...e, visible: true } : e)),
  };
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "source":
      return { ...state, source: action.source, health: action.health ?? null };
    case "addRuns": {
      const runs = [...state.runs];
      const used = new Set(runs.map((e) => e.color));
      for (const run of action.runs) {
        const i = runs.findIndex((e) => e.run.name === run.name);
        if (i >= 0) {
          runs[i] = { ...runs[i], run, visible: wantVisible(action, run.name) ?? runs[i].visible };
        } else {
          const color = nextColor(used, runs.length);
          used.add(color);
          runs.push({ run, color, visible: wantVisible(action, run.name) ?? false });
        }
      }
      let next: State = { ...state, runs, loadError: null };
      const target = action.activate ?? (state.active ? null : action.runs[0]?.name ?? null);
      if (target) next = switchActive(next, target);
      else if (state.active && action.runs.some((r) => r.name === state.active)) {
        next = { ...next, step: clampStep(activeRun(next), next.step) };
      }
      return next;
    }
    case "setActive":
      return switchActive(state, action.name);
    case "toggleVisible":
      return {
        ...state,
        runs: state.runs.map((e) =>
          e.run.name === action.name && e.run.name !== state.active ? { ...e, visible: !e.visible } : e,
        ),
      };
    case "removeRun": {
      const runs = state.runs.filter((e) => e.run.name !== action.name);
      const active = state.active === action.name ? runs[0]?.run.name ?? null : state.active;
      const { [action.name]: _dropped, ...sensitivity } = state.sensitivity;
      return {
        ...state,
        runs,
        active,
        sensitivity,
        step: active === state.active ? state.step : 0,
        playing: false,
      };
    }
    case "setStep":
      return { ...state, step: clampStep(activeRun(state), action.step) };
    case "stepBy":
      return { ...state, step: clampStep(activeRun(state), state.step + action.delta), playing: false };
    case "tick": {
      const run = activeRun(state);
      if (!run || state.step >= run.steps) return { ...state, playing: false };
      const step = state.step + 1;
      return { ...state, step, playing: step < run.steps };
    }
    case "setPlaying":
      return { ...state, playing: action.playing };
    case "select":
      return { ...state, selected: action.sample };
    case "view":
      return { ...state, view: { ...state.view, [action.key]: action.value } };
    case "brush":
      return { ...state, brush: { ...state.brush, ...action.patch } };
    case "sensitivity":
      return { ...state, sensitivity: { ...state.sensitivity, [action.result.run]: action.result } };
    case "loadError":
      return { ...state, loadError: action.error };
  }
}
