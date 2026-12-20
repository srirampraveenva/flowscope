import { useMemo } from "react";
import { useStore } from "../context";
import { meanFinalError, referenceFor, straightnessOf } from "../lib/cache";
import { fmt, metaString } from "../format";
import { comparableEntries } from "../store";

export function ComparePanel() {
  const { state, dispatch } = useStore();
  const rows = useMemo(() => {
    const entries = comparableEntries(state);
    const all = entries.map((e) => e.run);
    return entries
      .map((e) => {
        const ref = referenceFor(e.run, all);
        return {
          entry: e,
          ref,
          straightness: straightnessOf(e.run),
          error: ref && ref !== e.run ? meanFinalError(e.run, ref) : null,
        };
      })
      .sort((a, b) => a.entry.run.totalNfe - b.entry.run.totalNfe);
  }, [state.runs, state.active]); // comparableEntries reads only these fields

  return (
    <section className="panel compare">
      <h2>Compare</h2>
      <table className="table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Solver</th>
            <th className="num">Steps</th>
            <th className="num">NFE</th>
            <th className="num" title="Chord length over path length, batch mean">
              Straight
            </th>
            <th className="num" title="RMS distance of the final state to the reference, batch mean">
              Final RMS
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ entry, ref, straightness, error }) => (
            <tr
              key={entry.run.name}
              className={entry.run.name === state.active ? "active" : undefined}
              onClick={() => dispatch({ type: "setActive", name: entry.run.name })}
            >
              <td>
                <span className="swatch" style={{ background: entry.color }} />
                {entry.run.name}
              </td>
              <td>{metaString(entry.run.meta, "solver") ?? "-"}</td>
              <td className="num">{entry.run.steps}</td>
              <td className="num">{entry.run.totalNfe}</td>
              <td className="num">{fmt(straightness, 4)}</td>
              <td className="num" title={ref ? `against ${ref.name}` : "no run with the same start"}>
                {ref === entry.run ? <span className="muted">reference</span> : fmt(error, 4)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length < 2 && <p className="muted small">Tick more runs in the run list to compare them.</p>}
    </section>
  );
}
