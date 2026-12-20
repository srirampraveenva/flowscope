// Client for the live server (docs/server-api.md).

import { parseFscope, type TraceFile } from "./fscope";

export interface Health {
  ok: boolean;
  version?: string;
  live: boolean;
  models: string[];
  solvers: string[];
  schedules: string[];
  runs: string[];
}

export interface RecordRequest {
  model?: string;
  solver?: string;
  num_steps?: number;
  schedule?: string;
  schedule_kwargs?: Record<string, number>;
  seed?: number;
  batch_size?: number;
  name?: string;
}

export interface Edit {
  kind: "noise" | "scale" | "set";
  scale?: number;
  seed?: number;
  values?: number[];
  mask?: number[] | null;
  samples?: number[] | null;
}

export interface BranchRequest {
  run: string;
  step: number;
  edit: Edit;
  name?: string | null;
}

export interface SolverConfig {
  solver: string;
  num_steps: number;
}

export interface CompareRequest {
  run: string;
  configs: SolverConfig[];
  reference?: SolverConfig;
}

export interface SensitivityRequest {
  run: string;
  scale?: number;
  seed?: number;
  steps?: number[] | null;
}

/** Response of POST /api/sensitivity. Missing values (null on the wire) become NaN. */
export interface Sensitivity {
  run: string;
  t: number[];
  steps: number[];
  mean: number[];
  /** One row per step, one value per sample. */
  perSample: number[][];
}

export interface FieldRequest {
  model?: string;
  t: number;
  bounds: [number, number, number, number];
  grid?: number;
}

/** Response of POST /api/field. u and v are grid x grid, row i at y index i, NaN where missing. */
export interface VelocityField {
  t: number;
  bounds: [number, number, number, number];
  grid: number;
  u: Float64Array;
  v: Float64Array;
}

function fail(what: string): never {
  throw new ApiError(`unexpected ${what} in server response`, 200);
}

function numbers(value: unknown, what: string): number[] {
  if (!Array.isArray(value)) fail(what);
  return value.map((v) => {
    if (v === null) return NaN;
    if (typeof v !== "number") fail(what);
    return v;
  });
}

export function parseSensitivity(body: unknown): Sensitivity {
  const b = body as Record<string, unknown> | null;
  if (!b || typeof b !== "object" || typeof b.run !== "string") fail("sensitivity");
  const t = numbers(b.t, "t");
  const steps = numbers(b.steps, "steps");
  const mean = numbers(b.mean, "mean");
  if (!Array.isArray(b.per_sample)) fail("per_sample");
  const perSample = b.per_sample.map((row) => numbers(row, "per_sample"));
  const n = t.length;
  if (steps.length !== n || mean.length !== n || perSample.length !== n) fail("sensitivity lengths");
  if (!steps.every(Number.isInteger)) fail("steps");
  return { run: b.run, t, steps, mean, perSample };
}

export function parseField(body: unknown): VelocityField {
  const b = body as Record<string, unknown> | null;
  if (!b || typeof b !== "object" || typeof b.t !== "number" || typeof b.grid !== "number") fail("field");
  const grid = b.grid;
  const bounds = numbers(b.bounds, "bounds");
  if (bounds.length !== 4 || !Number.isInteger(grid) || grid < 1) fail("field");
  const flat = (rows: unknown, what: string) => {
    if (!Array.isArray(rows) || rows.length !== grid) fail(what);
    const out = new Float64Array(grid * grid);
    rows.forEach((row, i) => {
      const r = numbers(row, what);
      if (r.length !== grid) fail(what);
      out.set(r, i * grid);
    });
    return out;
  };
  return {
    t: b.t,
    bounds: bounds as [number, number, number, number],
    grid,
    u: flat(b.u, "u"),
    v: flat(b.v, "v"),
  };
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  let msg = `HTTP ${res.status}`;
  try {
    const body = (await res.json()) as { error?: string };
    if (body.error) msg = body.error;
  } catch {
    // Body was not JSON, keep the status text.
  }
  return new ApiError(msg, res.status);
}

export class Api {
  constructor(private readonly base = "") {}

  async health(signal?: AbortSignal): Promise<Health> {
    const res = await fetch(`${this.base}/api/health`, { signal, headers: { Accept: "application/json" } });
    if (!res.ok) throw await errorFrom(res);
    const ct = res.headers.get("content-type") ?? "";
    if (!ct.includes("json")) throw new ApiError("not a flowscope server", res.status);
    const h = (await res.json()) as Partial<Health>;
    if (!h.ok) throw new ApiError("server reported not ok", res.status);
    return {
      ok: true,
      version: h.version,
      live: Boolean(h.live),
      models: h.models ?? [],
      solvers: h.solvers ?? [],
      schedules: h.schedules ?? [],
      runs: h.runs ?? [],
    };
  }

  async getTrace(): Promise<TraceFile> {
    const res = await fetch(`${this.base}/api/trace`);
    if (!res.ok) throw await errorFrom(res);
    return parseFscope(await res.arrayBuffer());
  }

  private async post(path: string, body: unknown): Promise<TraceFile> {
    const res = await fetch(`${this.base}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw await errorFrom(res);
    return parseFscope(await res.arrayBuffer());
  }

  record(req: RecordRequest): Promise<TraceFile> {
    return this.post("/api/record", req);
  }

  branch(req: BranchRequest): Promise<TraceFile> {
    return this.post("/api/branch", req);
  }

  compare(req: CompareRequest): Promise<TraceFile> {
    return this.post("/api/compare", req);
  }

  private async postJson(path: string, body: unknown, signal?: AbortSignal): Promise<unknown> {
    const res = await fetch(`${this.base}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) throw await errorFrom(res);
    return res.json();
  }

  async sensitivity(req: SensitivityRequest): Promise<Sensitivity> {
    return parseSensitivity(await this.postJson("/api/sensitivity", req));
  }

  async field(req: FieldRequest, signal?: AbortSignal): Promise<VelocityField> {
    return parseField(await this.postJson("/api/field", req, signal));
  }
}

export const api = new Api();
