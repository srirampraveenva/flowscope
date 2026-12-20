// Derived data cached per Run object. Runs are immutable once parsed.

import { summarize, sameStart, straightness, finalError, mean, type RunDiagnostics } from "./diagnostics";
import type { Run } from "./fscope";

function memo<T>(fn: (run: Run) => T): (run: Run) => T {
  const cache = new WeakMap<Run, T>();
  return (run) => {
    let v = cache.get(run);
    if (v === undefined) {
      v = fn(run);
      cache.set(run, v);
    }
    return v;
  };
}

export const diagnosticsOf = memo<RunDiagnostics>(summarize);
export const straightnessOf = memo((run) => mean(straightness(run)));

/** Largest per-sample velocity norm over the whole run. */
export const maxVelocityNorm = memo((run) => {
  let m = 0;
  const D = run.sampleSize;
  for (let off = 0; off < run.vs.length; off += D) {
    let s = 0;
    for (let i = 0; i < D; i++) s += run.vs[off + i] * run.vs[off + i];
    if (s > m) m = s;
  }
  return Math.sqrt(m);
});

/** Largest per-element absolute velocity over the run, for image heatmap scaling. */
export const maxAbsVelocity = memo((run) => {
  let m = 0;
  for (let i = 0; i < run.vs.length; i++) {
    const a = Math.abs(run.vs[i]);
    if (a > m) m = a;
  }
  return m;
});

/**
 * Reference for comparisons: the run named "reference" when it shares the
 * starting state, else the run with the most NFE that does.
 */
export function referenceFor(run: Run, all: Run[]): Run | null {
  const candidates = all.filter((r) => r === run || sameStart(r, run));
  const named = candidates.find((r) => r.name === "reference");
  if (named) return named;
  // Most NFE wins. On a tie prefer an unedited run, then the earlier one.
  const edited = (r: Run) => (r.meta.branched_from_step !== undefined ? 1 : 0);
  let best: Run | null = null;
  for (const r of candidates) {
    if (!best || r.totalNfe > best.totalNfe || (r.totalNfe === best.totalNfe && edited(r) < edited(best))) best = r;
  }
  return best;
}

export function meanFinalError(run: Run, ref: Run | null): number | null {
  if (!ref) return null;
  const err = finalError(run, ref);
  return err ? mean(err) : null;
}
