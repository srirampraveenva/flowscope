import { useMemo } from "react";
import { useStore } from "../context";
import { diagnosticsOf } from "../lib/cache";
import { currentT, comparableEntries } from "../store";
import { LineChart, type Series } from "./LineChart";

type Key = "velocityNorm" | "stepCosine" | "endpointDrift" | "endpointChange";

const CHARTS: { key: Key; title: string; help: string; include?: number[] }[] = [
  { key: "velocityNorm", title: "Velocity norm |v|", help: "Batch mean of the velocity norm at the start of each step.", include: [0] },
  {
    key: "stepCosine",
    title: "Step cosine cos(v_k, v_k+1)",
    help: "Batch mean cosine between consecutive velocities. 1 means the path is locally straight.",
    include: [1],
  },
  {
    key: "endpointDrift",
    title: "Endpoint drift (relative)",
    help: "Distance from the predicted endpoint x1_hat to the final state, over the distance travelled.",
    include: [0],
  },
  {
    key: "endpointChange",
    title: "Endpoint change |x1_hat_k+1 - x1_hat_k|",
    help: "How far the predicted endpoint moves between consecutive steps.",
    include: [0],
  },
];

export function MetricsPanel() {
  const { state } = useStore();
  const entries = useMemo(() => comparableEntries(state), [state.runs, state.active]); // only these fields matter
  const t = currentT(state);
  const series = useMemo(() => {
    const out: Record<Key, Series[]> = { velocityNorm: [], stepCosine: [], endpointDrift: [], endpointChange: [] };
    for (const e of entries) {
      const d = diagnosticsOf(e.run);
      const active = e.run.name === state.active;
      for (const c of CHARTS) {
        out[c.key].push({
          name: e.run.name,
          color: e.color,
          x: e.run.ts,
          y: d[c.key],
          width: active ? 2 : 1.4,
          opacity: active ? 1 : 0.75,
        });
      }
    }
    return out;
  }, [entries, state.active]);

  return (
    <section className="panel metrics">
      <h2>Diagnostics</h2>
      <div className="charts">
        {CHARTS.map((c) => (
          <LineChart key={c.key} title={c.title} help={c.help} series={series[c.key]} marker={t} include={c.include} />
        ))}
      </div>
    </section>
  );
}
