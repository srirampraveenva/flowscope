import { useRef } from "react";
import { useStore } from "../context";
import { RunList } from "./RunList";

export function TopBar({ onFiles }: { onFiles: (files: Iterable<File>) => void }) {
  const { state } = useStore();
  const input = useRef<HTMLInputElement>(null);
  return (
    <header className="topbar">
      <div className="topbar-row">
        <div className="brand">flowscope</div>
        <button className="btn" onClick={() => input.current?.click()}>
          Open file
        </button>
        <input
          ref={input}
          type="file"
          accept=".fscope,.npz"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files) onFiles(Array.from(e.target.files));
            e.target.value = "";
          }}
        />
        <div className="spacer" />
        <ServerStatus />
      </div>
      {state.runs.length > 0 && <RunList />}
    </header>
  );
}

function ServerStatus() {
  const { state } = useStore();
  if (state.source === "loading") return <span className="status">connecting</span>;
  if (state.source === "static") {
    return (
      <span className="status" title="Opened as static files, live editing is off">
        <span className="dot off" /> static
      </span>
    );
  }
  const h = state.health;
  const live = Boolean(h?.live);
  const title = live
    ? `Live server ${h?.version ?? ""}, models: ${h?.models.join(", ") || "none"}`
    : "Served by flowscope without a model, live editing is off";
  return (
    <span className="status" title={title}>
      <span className={live ? "dot on" : "dot idle"} /> {live ? "live" : "server"}
    </span>
  );
}
