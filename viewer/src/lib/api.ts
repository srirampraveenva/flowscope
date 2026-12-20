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
}

export const api = new Api();
