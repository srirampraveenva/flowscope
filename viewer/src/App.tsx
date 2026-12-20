import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { StoreContext } from "./context";
import { openFiles, startup } from "./loader";
import { activeRun, initialState, reducer } from "./store";
import { TopBar } from "./components/TopBar";
import { EmptyState } from "./components/EmptyState";
import { MainView } from "./components/MainView";
import { Scrubber } from "./components/Scrubber";
import { MetricsPanel } from "./components/MetricsPanel";
import { ComparePanel } from "./components/ComparePanel";
import { LivePanel } from "./components/LivePanel";

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
}

export function App() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const store = useMemo(() => ({ state, dispatch }), [state]);
  const run = activeRun(state);
  const [dragging, setDragging] = useState(false);
  const dragDepth = useRef(0);
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void startup(dispatch);
  }, []);

  useEffect(() => {
    if (!state.playing || !run) return;
    const interval = Math.max(30, Math.min(250, 2500 / run.steps));
    const id = window.setInterval(() => dispatch({ type: "tick" }), interval);
    return () => window.clearInterval(id);
  }, [state.playing, run]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "ArrowLeft") dispatch({ type: "stepBy", delta: e.shiftKey ? -5 : -1 });
      else if (e.key === "ArrowRight") dispatch({ type: "stepBy", delta: e.shiftKey ? 5 : 1 });
      else if (e.key === " ") {
        // Blur a focused button so the key does not also press it on keyup.
        if (e.target instanceof HTMLButtonElement) e.target.blur();
        dispatch({ type: "setPlaying", playing: !state.playing });
      } else if (e.key === "Escape") dispatch({ type: "select", sample: null });
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state.playing]);

  const names = state.runs.map((e) => e.run.name);
  const onFiles = (files: Iterable<File>) => void openFiles(dispatch, files, names);
  const live = state.source === "server" && Boolean(state.health?.live);

  return (
    <StoreContext.Provider value={store}>
      <div
        className="app"
        onDragEnter={(e) => {
          if (!e.dataTransfer.types.includes("Files")) return;
          dragDepth.current++;
          setDragging(true);
        }}
        onDragLeave={() => {
          dragDepth.current = Math.max(0, dragDepth.current - 1);
          if (dragDepth.current === 0) setDragging(false);
        }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          dragDepth.current = 0;
          setDragging(false);
          if (e.dataTransfer.files.length) onFiles(Array.from(e.dataTransfer.files));
        }}
      >
        <TopBar onFiles={onFiles} />
        {state.loadError && (
          <div className="banner error" role="alert">
            {state.loadError}
            <button className="link" onClick={() => dispatch({ type: "loadError", error: null })}>
              Dismiss
            </button>
          </div>
        )}
        {run ? (
          <main className="layout">
            <section className="main-col">
              <MainView />
              <Scrubber />
            </section>
            <aside className="side-col">
              <MetricsPanel />
              <ComparePanel />
              {live && <LivePanel />}
            </aside>
          </main>
        ) : (
          <main className={live ? "layout" : "layout single"}>
            <EmptyState loading={state.source === "loading"} />
            {live && (
              <aside className="side-col">
                <LivePanel />
              </aside>
            )}
          </main>
        )}
        {dragging && (
          <div className="drop-overlay">
            <div>Drop a .fscope file to open it</div>
          </div>
        )}
      </div>
    </StoreContext.Provider>
  );
}
