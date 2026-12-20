// Loading traces from the server, a URL or local files into the store.

import type { Dispatch } from "react";
import { api } from "./lib/api";
import { fetchTrace, parseFscope, type Run } from "./lib/fscope";
import type { Action } from "./store";

function withTimeout<T>(p: (signal: AbortSignal) => Promise<T>, ms: number): Promise<T> {
  const ctl = new AbortController();
  const id = setTimeout(() => ctl.abort(), ms);
  return p(ctl.signal).finally(() => clearTimeout(id));
}

/** Runs shown on first load: every run with the same sample shape as the first. */
function initialVisible(runs: Run[]): string[] {
  const first = runs[0];
  if (!first) return [];
  const shape = first.sampleShape.join(",");
  return runs.filter((r) => r.sampleShape.join(",") === shape).slice(0, 8).map((r) => r.name);
}

export function addFileRuns(dispatch: Dispatch<Action>, runs: Run[], existing: string[]): string[] {
  const taken = new Set(existing);
  const renamed = runs.map((r) => {
    if (!taken.has(r.name)) {
      taken.add(r.name);
      return r;
    }
    let i = 2;
    while (taken.has(`${r.name} (${i})`)) i++;
    const name = `${r.name} (${i})`;
    taken.add(name);
    return { ...r, name };
  });
  const firstLoad = existing.length === 0;
  dispatch({
    type: "addRuns",
    runs: renamed,
    activate: renamed[0]?.name ?? null,
    showNames: firstLoad ? initialVisible(renamed) : renamed.map((r) => r.name),
  });
  return renamed.map((r) => r.name);
}

export async function startup(dispatch: Dispatch<Action>): Promise<void> {
  try {
    const health = await withTimeout((signal) => api.health(signal), 2500);
    dispatch({ type: "source", source: "server", health });
    try {
      const file = await api.getTrace();
      if (file.runs.length > 0) addFileRuns(dispatch, file.runs, []);
    } catch (err) {
      if (health.runs.length > 0) dispatch({ type: "loadError", error: (err as Error).message });
    }
    return;
  } catch {
    // No server, fall through to static mode.
  }
  dispatch({ type: "source", source: "static" });
  const url = new URLSearchParams(window.location.search).get("trace");
  if (!url) return;
  try {
    const file = await fetchTrace(url);
    addFileRuns(dispatch, file.runs, []);
  } catch (err) {
    dispatch({ type: "loadError", error: (err as Error).message });
  }
}

export async function openFiles(dispatch: Dispatch<Action>, files: Iterable<File>, existing: string[]) {
  const names = [...existing];
  for (const f of files) {
    try {
      const parsed = parseFscope(await f.arrayBuffer());
      names.push(...addFileRuns(dispatch, parsed.runs, names));
    } catch (err) {
      dispatch({ type: "loadError", error: `${f.name}: ${(err as Error).message}` });
    }
  }
}
