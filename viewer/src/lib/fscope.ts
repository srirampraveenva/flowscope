// Reader for .fscope trace files (numpy .npz archives with a JSON manifest).
// See docs/trace-format.md for the format.

import { unzipSync } from "fflate";
import { parseNpy, product, toNumbers, type NpyArray } from "./npy";

export const FORMAT_NAME = "flowscope-trace";
export const FORMAT_VERSION = 1;
const MANIFEST_KEY = "manifest.json.npy";

export type FloatArray = Float32Array | Float64Array;
export type Meta = Record<string, unknown>;

export interface RunManifest {
  num_steps: number;
  batch_size: number;
  sample_shape: number[];
  total_nfe: number;
  dtype: string;
  has_stages: boolean;
  extras: Record<string, number[]>;
  meta: Meta;
}

export interface Manifest {
  format: string;
  version: number;
  runs: Record<string, RunManifest>;
}

export interface Run {
  name: string;
  meta: Meta;
  /** Number of solver steps S. */
  steps: number;
  /** Batch size B. */
  batch: number;
  /** Per-sample shape D. */
  sampleShape: number[];
  /** prod(D), the number of values in one sample. */
  sampleSize: number;
  ts: Float64Array;
  /** (S+1, B, *D), flattened in C order. */
  xs: FloatArray;
  /** (S, B, *D). */
  vs: FloatArray;
  /** (S,) evaluations per step. */
  nfe: Float64Array;
  totalNfe: number;
  /** (S, K) when the run recorded solver stages. */
  stageTs?: Float64Array;
  /** (S, K, B, *D). */
  stageVs?: FloatArray;
  stagesPerStep: number;
  extras: Record<string, NpyArray>;
}

export interface TraceFile {
  manifest: Manifest;
  runs: Run[];
}

function asFloat(arr: NpyArray, what: string): FloatArray {
  if (arr.data instanceof Float32Array || arr.data instanceof Float64Array) return arr.data;
  throw new Error(`${what} must be float32 or float64, got ${arr.dtype}`);
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function expectShape(arr: NpyArray, shape: number[], what: string): void {
  if (!sameShape(arr.shape, shape)) {
    throw new Error(`${what} has shape (${arr.shape.join(", ")}), expected (${shape.join(", ")})`);
  }
}

export function parseManifest(files: Record<string, Uint8Array>): Manifest {
  const raw = files[MANIFEST_KEY];
  if (!raw) throw new Error("not a flowscope trace: manifest missing");
  const arr = parseNpy(raw);
  if (!(arr.data instanceof Uint8Array)) throw new Error("manifest must be a uint8 array");
  const manifest = JSON.parse(new TextDecoder("utf-8").decode(arr.data)) as Manifest;
  if (manifest.format !== FORMAT_NAME) throw new Error("not a flowscope trace: wrong format name");
  if (Number(manifest.version ?? 0) > FORMAT_VERSION) {
    throw new Error(
      `trace format version ${manifest.version} is newer than this viewer supports (${FORMAT_VERSION})`,
    );
  }
  if (!manifest.runs || typeof manifest.runs !== "object") throw new Error("manifest has no runs");
  return manifest;
}

function buildRun(name: string, info: RunManifest, files: Record<string, Uint8Array>): Run {
  const get = (key: string): NpyArray => {
    const bytes = files[`${name}/${key}.npy`];
    if (!bytes) throw new Error(`run ${name}: member ${key} missing`);
    return parseNpy(bytes);
  };
  const has = (key: string) => `${name}/${key}.npy` in files;
  const S = info.num_steps;
  const B = info.batch_size;
  const D = info.sample_shape;
  const where = (f: string) => `run ${name}: ${f}`;

  const tsArr = get("ts");
  expectShape(tsArr, [S + 1], where("ts"));
  const xsArr = get("xs");
  expectShape(xsArr, [S + 1, B, ...D], where("xs"));
  const vsArr = get("vs");
  expectShape(vsArr, [S, B, ...D], where("vs"));
  const nfeArr = get("nfe");
  expectShape(nfeArr, [S], where("nfe"));

  const nfe = toNumbers(nfeArr.data);
  let totalNfe = 0;
  for (const n of nfe) totalNfe += n;

  let stageTs: Float64Array | undefined;
  let stageVs: FloatArray | undefined;
  let K = 0;
  if (has("stage_ts")) {
    const st = get("stage_ts");
    if (st.shape.length !== 2 || st.shape[0] !== S) throw new Error(where("stage_ts must be (S, K)"));
    K = st.shape[1];
    const sv = get("stage_vs");
    expectShape(sv, [S, K, B, ...D], where("stage_vs"));
    stageTs = toNumbers(st.data);
    stageVs = asFloat(sv, where("stage_vs"));
  } else if (info.has_stages) {
    throw new Error(where("manifest lists stages but stage_ts is missing"));
  }

  const extras: Record<string, NpyArray> = {};
  const prefix = `${name}/extras.`;
  for (const key of Object.keys(files)) {
    if (!key.startsWith(prefix) || !key.endsWith(".npy")) continue;
    const ex = key.slice(prefix.length, -4);
    const arr = parseNpy(files[key]);
    if (arr.shape[0] !== S) throw new Error(where(`extra ${ex} must have leading dimension ${S}`));
    const declared = info.extras?.[ex];
    if (declared) expectShape(arr, declared, where(`extra ${ex}`));
    extras[ex] = arr;
  }

  return {
    name,
    meta: info.meta ?? {},
    steps: S,
    batch: B,
    sampleShape: [...D],
    sampleSize: product(D),
    ts: toNumbers(tsArr.data),
    xs: asFloat(xsArr, where("xs")),
    vs: asFloat(vsArr, where("vs")),
    nfe,
    totalNfe,
    stageTs,
    stageVs,
    stagesPerStep: K,
    extras,
  };
}

export function parseFscope(input: ArrayBuffer | Uint8Array): TraceFile {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  let files: Record<string, Uint8Array>;
  try {
    files = unzipSync(bytes);
  } catch (err) {
    throw new Error(`not a .fscope file: ${(err as Error).message}`);
  }
  const manifest = parseManifest(files);
  const runs = Object.entries(manifest.runs).map(([name, info]) => buildRun(name, info, files));
  return { manifest, runs };
}

export async function fetchTrace(url: string, init?: RequestInit): Promise<TraceFile> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`could not load ${url}: HTTP ${res.status}`);
  return parseFscope(await res.arrayBuffer());
}

// Indexing helpers. All return views into the run's buffers, not copies.

export function stateAt(run: Run, k: number, b: number): FloatArray {
  const off = (k * run.batch + b) * run.sampleSize;
  return run.xs.subarray(off, off + run.sampleSize);
}

export function velocityAt(run: Run, k: number, b: number): FloatArray {
  const off = (k * run.batch + b) * run.sampleSize;
  return run.vs.subarray(off, off + run.sampleSize);
}

/** Predicted endpoint x1_hat[k] = xs[k] + (1 - ts[k]) * vs[k] for sample b. */
export function x1HatAt(run: Run, k: number, b: number): Float64Array {
  const x = stateAt(run, k, b);
  const out = new Float64Array(run.sampleSize);
  if (k >= run.steps) {
    out.set(x);
    return out;
  }
  const v = velocityAt(run, k, b);
  const h = 1 - run.ts[k];
  for (let i = 0; i < out.length; i++) out[i] = x[i] + h * v[i];
  return out;
}

/** Index of the step in run whose time is closest to t. */
export function nearestStep(run: Run, t: number): number {
  const ts = run.ts;
  let lo = 0;
  let hi = ts.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] <= t) lo = mid;
    else hi = mid;
  }
  return Math.abs(ts[hi] - t) < Math.abs(ts[lo] - t) ? hi : lo;
}
