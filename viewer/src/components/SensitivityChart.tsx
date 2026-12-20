import { useState } from "react";
import { useSize } from "../hooks";
import { fmt } from "../format";
import type { Sensitivity } from "../lib/api";

interface Props {
  result: Sensitivity;
  /** Run times ts, length S + 1, so each bar spans its step. */
  ts: ArrayLike<number>;
  step: number;
  height?: number;
}

const M = { left: 44, right: 10, top: 8, bottom: 20 };

/** Index of the chosen step that holds the current step: the last one at or before it. */
export function barForStep(steps: number[], step: number): number {
  let best = -1;
  for (let i = 0; i < steps.length; i++) if (steps[i] <= step) best = i;
  return best;
}

/** Bar chart of the batch-mean sensitivity per step over t in [0, 1]. */
export function SensitivityChart({ result, ts, step, height = 120 }: Props) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const width = Math.max(size.width, 120);
  const iw = width - M.left - M.right;
  const ih = height - M.top - M.bottom;

  let hi = 1;
  for (const v of result.mean) if (Number.isFinite(v) && v > hi) hi = v;
  hi *= 1.08;
  const sx = (t: number) => M.left + t * iw;
  const sy = (v: number) => M.top + (1 - v / hi) * ih;
  const current = barForStep(result.steps, step);
  const ticks = [0, hi / 2, hi].map((v) => Number(v.toPrecision(2)));
  const shown = hover ?? current;

  return (
    <div className="chart">
      <div className="chart-body" ref={wrap}>
        <svg width={width} height={height} onMouseLeave={() => setHover(null)}>
          {ticks.map((v) => (
            <g key={v}>
              <line className="grid" x1={M.left} x2={M.left + iw} y1={sy(v)} y2={sy(v)} />
              <text className="tick" x={M.left - 4} y={sy(v)} dy="0.32em" textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <text key={t} className="tick" x={sx(t)} y={height - 5} textAnchor="middle">
              {t}
            </text>
          ))}
          <line className="axis" x1={M.left} x2={M.left} y1={M.top} y2={M.top + ih} />
          {result.steps.map((k, i) => {
            const v = result.mean[i];
            const t0 = ts[k];
            const next = i + 1 < result.steps.length ? ts[result.steps[i + 1]] : ts[ts.length - 1];
            const x0 = sx(t0);
            const w = Math.max(1, sx(next) - x0 - 1);
            const ok = Number.isFinite(v);
            return (
              <rect
                key={k}
                className={i === current ? "sens-bar current" : "sens-bar"}
                x={x0}
                y={ok ? sy(v) : M.top}
                width={w}
                height={ok ? Math.max(0.5, M.top + ih - sy(v)) : ih}
                opacity={ok ? 1 : 0.15}
                onMouseEnter={() => setHover(i)}
              />
            );
          })}
          <line className="marker" x1={M.left} x2={M.left + iw} y1={sy(1)} y2={sy(1)} />
        </svg>
      </div>
      <div className="muted small sens-readout">
        {shown >= 0 ? (
          <>
            step {result.steps[shown]}, t {fmt(result.t[shown], 3)}: <b>{fmt(result.mean[shown])}</b>
            {hover === null && " (current step)"}
          </>
        ) : (
          "Hover a bar for its value."
        )}
      </div>
    </div>
  );
}
