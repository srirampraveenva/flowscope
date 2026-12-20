import { useStore } from "../context";
import { activeRun, comparableEntries } from "../store";
import { nearestStep } from "../lib/fscope";

export function Scrubber() {
  const { state, dispatch } = useStore();
  const run = activeRun(state);
  if (!run) return null;
  const k = state.step;
  const t = run.ts[k];
  const others = comparableEntries(state).filter((e) => e.run !== run);
  const togglePlay = () => {
    if (!state.playing && k >= run.steps) dispatch({ type: "setStep", step: 0 });
    dispatch({ type: "setPlaying", playing: !state.playing });
  };
  return (
    <div className="scrubber panel">
      <div className="scrub-controls">
        <button className="btn icon" onClick={() => dispatch({ type: "stepBy", delta: -1 })} aria-label="Previous step" title="Previous step (left arrow)">
          {"<"}
        </button>
        <button className="btn play" onClick={togglePlay} title="Play or pause (space)">
          {state.playing ? "Pause" : "Play"}
        </button>
        <button className="btn icon" onClick={() => dispatch({ type: "stepBy", delta: 1 })} aria-label="Next step" title="Next step (right arrow)">
          {">"}
        </button>
        <input
          className="slider"
          type="range"
          min={0}
          max={run.steps}
          step={1}
          value={k}
          aria-label="Step"
          onChange={(e) => {
            dispatch({ type: "setPlaying", playing: false });
            dispatch({ type: "setStep", step: Number(e.target.value) });
          }}
        />
        <div className="readout">
          <span>
            k <b>{k}</b>/{run.steps}
          </span>
          <span>
            t <b>{t.toFixed(3)}</b>
          </span>
        </div>
      </div>
      {others.length > 0 && (
        <div className="scrub-others">
          {others.map((e) => {
            const kk = nearestStep(e.run, t);
            return (
              <span key={e.run.name}>
                <span className="swatch" style={{ background: e.color }} />
                {e.run.name} k {kk} t {e.run.ts[kk].toFixed(3)}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}
