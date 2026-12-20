import { useMemo } from "react";
import { useStore } from "../context";
import { stateAt, velocityAt, type Run } from "../lib/fscope";
import { activeRun } from "../store";
import { LineChart, type Series } from "./LineChart";

const MAX_SAMPLES = 24;

function sampleColor(b: number, n: number, selected: number | null): string {
  if (selected !== null) return b === selected ? "#f4f4f5" : "#52525b";
  const hue = Math.round((b / Math.max(n, 1)) * 300 + 190) % 360;
  return `hsl(${hue} 70% 62%)`;
}

function norms(run: Run, which: "x" | "v", b: number): Float64Array {
  const n = which === "x" ? run.steps + 1 : run.steps;
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const a = which === "x" ? stateAt(run, k, b) : velocityAt(run, k, b);
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * a[i];
    out[k] = Math.sqrt(s);
  }
  return out;
}

export function VectorView() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const n = Math.min(run.batch, MAX_SAMPLES);
  const sel = state.selected !== null && state.selected < n ? state.selected : null;
  const [xs, vs] = useMemo(() => {
    const mk = (which: "x" | "v"): Series[] =>
      Array.from({ length: n }, (_, b) => ({
        name: `sample ${b}`,
        color: sampleColor(b, n, sel),
        x: run.ts,
        y: norms(run, which, b),
        width: b === sel ? 2.4 : 1.2,
      }));
    const order = (s: Series[]) => (sel === null ? s : [...s.filter((_, b) => b !== sel), s[sel]]);
    return [order(mk("x")), order(mk("v"))];
  }, [run, n, sel]);
  const t = run.ts[state.step];
  return (
    <div className="vector-view">
      <div className="view-toolbar">
        <span className="view-title">
          Per-sample norms, sample shape [{run.sampleShape.join(", ")}]
        </span>
        {run.batch > n && <span className="muted">showing {n} of {run.batch} samples</span>}
        <label className="toggle">
          Highlight
          <select
            value={sel ?? ""}
            onChange={(e) => dispatch({ type: "select", sample: e.target.value === "" ? null : Number(e.target.value) })}
          >
            <option value="">none</option>
            {Array.from({ length: n }, (_, b) => (
              <option key={b} value={b}>
                sample {b}
              </option>
            ))}
          </select>
        </label>
      </div>
      <LineChart title="State norm |x_t|" series={xs} marker={t} height={180} include={[0]} />
      <LineChart title="Velocity norm |v|" series={vs} marker={t} height={180} include={[0]} />
    </div>
  );
}
