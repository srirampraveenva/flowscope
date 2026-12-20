import "./ExamplePicker.css";
import { useEffect, useState } from "react";
import { useStore } from "../context";
import { fetchExamples, loadExample, type Example } from "../examples";

/**
 * Buttons for the traces in examples/index.json, in static mode only.
 * Renders nothing when there is no index next to the page.
 */
export function ExamplePicker() {
  const { state, dispatch } = useStore();
  const [examples, setExamples] = useState<Example[]>([]);
  const [busy, setBusy] = useState<string | null>(null);

  const isStatic = state.source === "static";

  useEffect(() => {
    if (!isStatic) return;
    const ctl = new AbortController();
    void fetchExamples(ctl.signal).then(setExamples);
    return () => ctl.abort();
  }, [isStatic]);

  if (!isStatic || examples.length === 0) return null;
  const names = state.runs.map((e) => e.run.name);
  return (
    <div className="examples">
      <h2>Examples</h2>
      <ul>
        {examples.map((ex) => (
          <li key={ex.url}>
            <button
              className="btn"
              disabled={busy !== null}
              onClick={() => {
                setBusy(ex.url);
                void loadExample(dispatch, ex, names).finally(() => setBusy(null));
              }}
            >
              {busy === ex.url ? "Loading..." : ex.title}
            </button>
            {ex.description && <span className="example-desc">{ex.description}</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}
