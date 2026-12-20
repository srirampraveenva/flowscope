// Per-sample diagnostics, matching flowscope/diagnostics.py.
// Norms are L2 over every non-batch dimension, computed in float64.

import { x1HatAt, stateAt, velocityAt, type Run } from "./fscope";

const EPS = 1e-12;

/** Row-major (rows, cols) matrix of float64 values. */
export interface Matrix {
  rows: number;
  cols: number;
  data: Float64Array;
}

function matrix(rows: number, cols: number): Matrix {
  return { rows, cols, data: new Float64Array(rows * cols) };
}

export function at(m: Matrix, r: number, c: number): number {
  return m.data[r * m.cols + c];
}

function norm(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

function diffNorm(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

/** Norm of the velocity at the start of each step, (S, B). */
export function velocityNorm(run: Run): Matrix {
  const m = matrix(run.steps, run.batch);
  for (let k = 0; k < run.steps; k++) {
    for (let b = 0; b < run.batch; b++) m.data[k * run.batch + b] = norm(velocityAt(run, k, b));
  }
  return m;
}

/** Cosine between vs[k] and vs[k+1], (S-1, B). Both zero gives 1, one zero gives 0. */
export function stepCosine(run: Run): Matrix {
  const rows = Math.max(run.steps - 1, 0);
  const m = matrix(rows, run.batch);
  for (let k = 0; k < rows; k++) {
    for (let b = 0; b < run.batch; b++) {
      const a = velocityAt(run, k, b);
      const c = velocityAt(run, k + 1, b);
      let dot = 0;
      let na = 0;
      let nc = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * c[i];
        na += a[i] * a[i];
        nc += c[i] * c[i];
      }
      na = Math.sqrt(na);
      nc = Math.sqrt(nc);
      const den = na * nc;
      let cos = den > 0 ? dot / den : 0;
      if (na <= EPS && nc <= EPS) cos = 1;
      m.data[k * run.batch + b] = Math.min(1, Math.max(-1, cos));
    }
  }
  return m;
}

/** Length of the polyline through the recorded states, (B). */
export function pathLength(run: Run): Float64Array {
  const out = new Float64Array(run.batch);
  for (let b = 0; b < run.batch; b++) {
    let len = 0;
    for (let k = 0; k < run.steps; k++) len += diffNorm(stateAt(run, k + 1, b), stateAt(run, k, b));
    out[b] = len;
  }
  return out;
}

/** Chord over path length, (B). A sample that never moves gets 1. */
export function straightness(run: Run): Float64Array {
  const len = pathLength(run);
  const out = new Float64Array(run.batch);
  for (let b = 0; b < run.batch; b++) {
    const chord = diffNorm(stateAt(run, run.steps, b), stateAt(run, 0, b));
    out[b] = len[b] > EPS ? chord / Math.max(len[b], EPS) : 1;
  }
  return out;
}

/** Relative distance from x1_hat[k] to the final state, (S, B). */
export function endpointDrift(run: Run): Matrix {
  const m = matrix(run.steps, run.batch);
  for (let b = 0; b < run.batch; b++) {
    const final = stateAt(run, run.steps, b);
    const travel = Math.max(diffNorm(final, stateAt(run, 0, b)), EPS);
    for (let k = 0; k < run.steps; k++) {
      m.data[k * run.batch + b] = diffNorm(x1HatAt(run, k, b), final) / travel;
    }
  }
  return m;
}

/** Distance x1_hat moves between steps k and k+1, (S-1, B). */
export function endpointChange(run: Run): Matrix {
  const rows = Math.max(run.steps - 1, 0);
  const m = matrix(rows, run.batch);
  for (let b = 0; b < run.batch; b++) {
    let prev = rows > 0 ? x1HatAt(run, 0, b) : null;
    for (let k = 0; k < rows; k++) {
      const next = x1HatAt(run, k + 1, b);
      m.data[k * run.batch + b] = diffNorm(next, prev!);
      prev = next;
    }
  }
  return m;
}

/** True when two runs can be compared sample by sample and start from the same state. */
export function sameStart(a: Run, b: Run, tol = 1e-5): boolean {
  if (a.batch !== b.batch || a.sampleSize !== b.sampleSize) return false;
  if (a.sampleShape.join(",") !== b.sampleShape.join(",")) return false;
  const n = a.batch * a.sampleSize;
  for (let i = 0; i < n; i++) {
    if (Math.abs(a.xs[i] - b.xs[i]) > tol + tol * Math.abs(b.xs[i])) return false;
  }
  return true;
}

/** RMS difference between final states per sample, (B), or null when starts differ. */
export function finalError(run: Run, reference: Run): Float64Array | null {
  if (!sameStart(run, reference)) return null;
  const out = new Float64Array(run.batch);
  for (let b = 0; b < run.batch; b++) {
    const d = diffNorm(stateAt(run, run.steps, b), stateAt(reference, reference.steps, b));
    out[b] = d / Math.sqrt(run.sampleSize);
  }
  return out;
}

/** Mean over the batch axis of each row, non-finite values skipped. */
export function batchMean(m: Matrix): Float64Array {
  const out = new Float64Array(m.rows);
  for (let r = 0; r < m.rows; r++) {
    let s = 0;
    let n = 0;
    for (let c = 0; c < m.cols; c++) {
      const v = m.data[r * m.cols + c];
      if (Number.isFinite(v)) {
        s += v;
        n++;
      }
    }
    out[r] = n > 0 ? s / n : NaN;
  }
  return out;
}

export function mean(a: ArrayLike<number>): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < a.length; i++) {
    if (Number.isFinite(a[i])) {
      s += a[i];
      n++;
    }
  }
  return n > 0 ? s / n : NaN;
}

export interface RunDiagnostics {
  velocityNorm: Float64Array;
  stepCosine: Float64Array;
  endpointDrift: Float64Array;
  endpointChange: Float64Array;
  straightness: number;
}

/** Batch-mean series used by the metrics panel. */
export function summarize(run: Run): RunDiagnostics {
  return {
    velocityNorm: batchMean(velocityNorm(run)),
    stepCosine: batchMean(stepCosine(run)),
    endpointDrift: batchMean(endpointDrift(run)),
    endpointChange: batchMean(endpointChange(run)),
    straightness: mean(straightness(run)),
  };
}
