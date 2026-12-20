import { useState, type FormEvent, type ReactNode } from "react";
import { useStore } from "../context";
import { api, type Edit } from "../lib/api";
import { dataKind, imageGeometry, type ImageGeometry } from "../lib/datakind";
import type { TraceFile } from "../lib/fscope";
import { activeRun } from "../store";
import { metaString } from "../format";
import { SensitivityChart } from "./SensitivityChart";

function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, run };
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}

function num(v: string, fallback: number): number {
  const n = Number(v);
  return v.trim() !== "" && Number.isFinite(n) ? n : fallback;
}

function parseList(text: string): number[] {
  return text
    .split(/[\s,]+/)
    .filter(Boolean)
    .map((s) => Number(s))
    .filter((n) => Number.isInteger(n) && n >= 0);
}

export function LivePanel() {
  const { state } = useStore();
  const run = activeRun(state);
  return (
    <section className="panel live">
      <h2>Live</h2>
      <RecordForm />
      {run && <EditForm />}
      {run && <CompareForm />}
      {run && <SensitivitySection />}
      {state.health && state.health.models.length === 0 && (
        <p className="muted small">The server reports no models.</p>
      )}
    </section>
  );
}

function RecordForm() {
  const { state, dispatch } = useStore();
  const h = state.health!;
  const current = activeRun(state);
  const [model, setModel] = useState(() => metaString(current?.meta ?? {}, "model") ?? h.models[0] ?? "");
  const [solver, setSolver] = useState(h.solvers.includes("heun") ? "heun" : h.solvers[0] ?? "euler");
  const [steps, setSteps] = useState("20");
  const [schedule, setSchedule] = useState(h.schedules[0] ?? "uniform");
  const [shift, setShift] = useState("3");
  const [seed, setSeed] = useState("0");
  const [batch, setBatch] = useState("16");
  const [name, setName] = useState("");
  const act = useAction();

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void act.run(async () => {
      const file: TraceFile = await api.record({
        model: model || undefined,
        solver,
        num_steps: num(steps, 20),
        schedule,
        schedule_kwargs: schedule === "shifted" ? { shift: num(shift, 3) } : {},
        seed: num(seed, 0),
        batch_size: num(batch, 16),
        name: name.trim() || undefined,
      });
      dispatch({ type: "addRuns", runs: file.runs, activate: file.runs[0]?.name, show: true });
    });
  };

  return (
    <details className="live-section" open={!current}>
      <summary>New run</summary>
      <form onSubmit={submit} className="form-grid">
        <Field label="Model">
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {h.models.map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
        </Field>
        <Field label="Solver">
          <select value={solver} onChange={(e) => setSolver(e.target.value)}>
            {h.solvers.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </Field>
        <Field label="Steps">
          <input type="number" min={1} max={2000} value={steps} onChange={(e) => setSteps(e.target.value)} />
        </Field>
        <Field label="Schedule">
          <select value={schedule} onChange={(e) => setSchedule(e.target.value)}>
            {h.schedules.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </Field>
        {schedule === "shifted" && (
          <Field label="Shift">
            <input type="number" step="any" min={0} value={shift} onChange={(e) => setShift(e.target.value)} />
          </Field>
        )}
        <Field label="Seed">
          <input type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
        </Field>
        <Field label="Batch size">
          <input type="number" min={1} max={4096} value={batch} onChange={(e) => setBatch(e.target.value)} />
        </Field>
        <Field label="Name">
          <input value={name} placeholder={`${solver}-${steps}`} onChange={(e) => setName(e.target.value)} />
        </Field>
        <div className="form-actions">
          <button className="btn primary" type="submit" disabled={act.busy}>
            {act.busy ? "Running..." : "Run"}
          </button>
        </div>
        {act.error && <p className="form-error">{act.error}</p>}
      </form>
    </details>
  );
}

/** Expand a pixel mask (height * width) to one value per element of a sample. */
export function expandMask(mask: Float32Array, g: ImageGeometry): number[] {
  const px = g.width * g.height;
  const out = new Array<number>(px * g.channels);
  for (let c = 0; c < g.channels; c++) {
    for (let p = 0; p < px; p++) {
      const i = g.layout === "HWC" ? p * g.channels + c : c * px + p;
      out[i] = mask[p];
    }
  }
  return out;
}

function EditForm() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const isImage = dataKind(run) === "image";
  const g = isImage ? imageGeometry(run) : null;
  const [kind, setKind] = useState<"noise" | "scale">("noise");
  const [scale, setScale] = useState("0.5");
  const [seed, setSeed] = useState("1");
  const [samples, setSamples] = useState("");
  const act = useAction();
  const { brush } = state;
  const mask = g && brush.mask && brush.width === g.width && brush.height === g.height ? brush.mask : null;
  let coverage = 0;
  if (mask) {
    for (const v of mask) coverage += v;
    coverage /= mask.length;
  }

  const setMask = (m: Float32Array | null) =>
    dispatch({ type: "brush", patch: { mask: m, width: g?.width ?? 0, height: g?.height ?? 0 } });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const list = parseList(samples).filter((b) => b < run.batch);
    const edit: Edit = {
      kind,
      scale: num(scale, kind === "noise" ? 0.5 : 1),
      seed: num(seed, 0),
      mask: mask && g && brush.enabled ? expandMask(mask, g) : null,
      samples: list.length ? list : null,
    };
    void act.run(async () => {
      const file = await api.branch({ run: run.name, step: state.step, edit, name: null });
      dispatch({ type: "addRuns", runs: file.runs, activate: file.runs[0]?.name, show: true });
    });
  };

  return (
    <details className="live-section" open>
      <summary>
        Edit at step {state.step} (t {run.ts[state.step].toFixed(3)})
      </summary>
      <form onSubmit={submit} className="form-grid">
        <Field label="Edit">
          <select value={kind} onChange={(e) => setKind(e.target.value as "noise" | "scale")}>
            <option value="noise">add noise</option>
            <option value="scale">scale state</option>
          </select>
        </Field>
        <Field label={kind === "noise" ? "Noise std" : "Factor"}>
          <input type="number" step="any" value={scale} onChange={(e) => setScale(e.target.value)} />
        </Field>
        {kind === "noise" && (
          <Field label="Seed">
            <input type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </Field>
        )}
        <Field label="Samples">
          <input value={samples} placeholder="all, or 0, 3, 5" onChange={(e) => setSamples(e.target.value)} />
        </Field>
        {state.selected !== null && state.selected < run.batch && (
          <div className="form-actions">
            <button type="button" className="btn small" onClick={() => setSamples(String(state.selected))}>
              Use selected sample {state.selected}
            </button>
          </div>
        )}
        {isImage && g && (
          <div className="brush-box">
            <label className="toggle">
              <input
                type="checkbox"
                checked={brush.enabled}
                onChange={(e) => dispatch({ type: "brush", patch: { enabled: e.target.checked } })}
              />
              Restrict to a painted mask
            </label>
            {brush.enabled && (
              <>
                <Field label={`Brush ${brush.size}px`}>
                  <input
                    type="range"
                    min={1}
                    max={Math.max(2, Math.ceil(Math.max(g.width, g.height) / 4))}
                    value={brush.size}
                    onChange={(e) => dispatch({ type: "brush", patch: { size: Number(e.target.value) } })}
                  />
                </Field>
                <div className="form-actions">
                  <button type="button" className="btn small" onClick={() => setMask(null)}>
                    Clear
                  </button>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => {
                      const m = new Float32Array(g.width * g.height);
                      for (let i = 0; i < m.length; i++) m[i] = 1 - (mask ? mask[i] : 0);
                      setMask(m);
                    }}
                  >
                    Invert
                  </button>
                  <span className="muted small">{Math.round(coverage * 100)}% painted</span>
                </div>
                {state.selected === null && (
                  <p className="muted small">Click a sample in the grid to focus it, then paint on x_t.</p>
                )}
                {!mask && <p className="muted small">With no paint the edit covers the whole sample.</p>}
              </>
            )}
          </div>
        )}
        <div className="form-actions">
          <button className="btn primary" type="submit" disabled={act.busy}>
            {act.busy ? "Branching..." : "Branch from here"}
          </button>
        </div>
        {act.error && <p className="form-error">{act.error}</p>}
      </form>
    </details>
  );
}

const COMPARE_SOLVERS = ["euler", "heun", "rk4"];

function CompareForm() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const available = COMPARE_SOLVERS.filter((s) => state.health!.solvers.includes(s));
  const [solvers, setSolvers] = useState<string[]>(available);
  const [steps, setSteps] = useState("4, 8, 16");
  const [refSteps, setRefSteps] = useState("100");
  const act = useAction();

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const counts = parseList(steps).filter((n) => n > 0);
    const configs = solvers.flatMap((solver) => counts.map((num_steps) => ({ solver, num_steps })));
    if (configs.length === 0) {
      return void act.run(async () => {
        throw new Error("Pick at least one solver and one step count.");
      });
    }
    void act.run(async () => {
      const file = await api.compare({
        run: run.name,
        configs,
        reference: { solver: "rk4", num_steps: num(refSteps, 100) },
      });
      dispatch({ type: "addRuns", runs: file.runs, show: true });
    });
  };

  return (
    <details className="live-section">
      <summary>Compare solvers</summary>
      <form onSubmit={submit} className="form-grid">
        <div className="field">
          <span>Solvers</span>
          <div className="checks">
            {available.map((s) => (
              <label key={s} className="toggle">
                <input
                  type="checkbox"
                  checked={solvers.includes(s)}
                  onChange={(e) =>
                    setSolvers((cur) => (e.target.checked ? [...cur, s] : cur.filter((x) => x !== s)))
                  }
                />
                {s}
              </label>
            ))}
          </div>
        </div>
        <Field label="Steps">
          <input value={steps} onChange={(e) => setSteps(e.target.value)} placeholder="4, 8, 16" />
        </Field>
        <Field label="rk4 reference steps">
          <input type="number" min={1} value={refSteps} onChange={(e) => setRefSteps(e.target.value)} />
        </Field>
        <div className="form-actions">
          <button className="btn primary" type="submit" disabled={act.busy}>
            {act.busy ? "Running..." : `Compare from ${run.name}`}
          </button>
        </div>
        {act.error && <p className="form-error">{act.error}</p>}
      </form>
    </details>
  );
}

function SensitivitySection() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const [scale, setScale] = useState("0.05");
  const [seed, setSeed] = useState("0");
  const act = useAction();
  const result = state.sensitivity[run.name];
  const model = metaString(run.meta, "model");
  const attached = model !== null && state.health!.models.includes(model);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void act.run(async () => {
      const res = await api.sensitivity({ run: run.name, scale: num(scale, 0.05), seed: num(seed, 0) });
      dispatch({ type: "sensitivity", result: res });
    });
  };

  return (
    <details className="live-section" open={Boolean(result)}>
      <summary>Sensitivity</summary>
      <form onSubmit={submit} className="form-grid">
        <Field label="Noise std">
          <input type="number" step="any" min={0} value={scale} onChange={(e) => setScale(e.target.value)} />
        </Field>
        <Field label="Seed">
          <input type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
        </Field>
        <div className="form-actions">
          <button className="btn primary" type="submit" disabled={act.busy || !attached}>
            {act.busy ? "Computing..." : result ? "Recompute" : "Sensitivity"}
          </button>
          {!attached && <span className="muted small">The model of {run.name} is not loaded.</span>}
        </div>
        {act.error && <p className="form-error">{act.error}</p>}
      </form>
      {result && (
        <>
          <SensitivityChart result={result} ts={run.ts} step={state.step} />
          <p className="muted small">
            Change in the final sample per unit of noise added at each step, batch mean. Above the dashed line at
            1, changes made at that step grow by the end.
          </p>
        </>
      )}
    </details>
  );
}
