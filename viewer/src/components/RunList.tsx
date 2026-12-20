import { useStore } from "../context";
import { dataKind } from "../lib/datakind";
import { metaString } from "../format";

export function RunList() {
  const { state, dispatch } = useStore();
  return (
    <ul className="runlist" aria-label="Runs">
      {state.runs.map(({ run, color, visible }) => {
        const active = run.name === state.active;
        const solver = metaString(run.meta, "solver");
        const title = [
          run.name,
          solver && `solver ${solver}`,
          `${run.steps} steps`,
          `NFE ${run.totalNfe}`,
          `batch ${run.batch} x [${run.sampleShape.join(", ")}]`,
          dataKind(run),
        ]
          .filter(Boolean)
          .join(", ");
        return (
          <li key={run.name} className={active ? "run active" : "run"} title={title}>
            <input
              type="checkbox"
              aria-label={`Overlay ${run.name}`}
              checked={visible || active}
              disabled={active}
              onChange={() => dispatch({ type: "toggleVisible", name: run.name })}
            />
            <button className="run-name" onClick={() => dispatch({ type: "setActive", name: run.name })}>
              <span className="swatch" style={{ background: color }} />
              {run.name}
              <span className="run-sub">
                {solver ?? "?"} {run.steps}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
