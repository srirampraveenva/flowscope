import { useMemo } from "react";
import { useStore } from "../context";
import { useSize } from "../hooks";
import {
  heatmapRGBA,
  imageGeometry,
  previewOf,
  previewRGBA,
  pixelIndex,
  pixelMagnitude,
  toRGBA,
  valueRange,
  type ImageGeometry,
} from "../lib/datakind";
import { maxAbsVelocity } from "../lib/cache";
import { nearestStep, stateAt, velocityAt, x1HatAt, type Run } from "../lib/fscope";
import { activeRun, type State } from "../store";
import { ImageCell } from "./ImageCell";
import { BrushCanvas } from "./BrushCanvas";

const MAX_COLUMNS = 32;

interface Row {
  label: string;
  hint?: string;
  cells: Uint8ClampedArray[];
  /** Pixel size of the cells when it differs from the state's, as for decoded previews. */
  width?: number;
  height?: number;
}

/** Run to diff against: the parent of a branch, else the reference of a compare group. */
export function diffTarget(state: State, run: Run): Run | null {
  const others = state.runs.map((e) => e.run).filter((r) => r !== run);
  const ok = (r: Run | undefined) =>
    r && r.batch === run.batch && r.sampleShape.join(",") === run.sampleShape.join(",") ? r : null;
  const parent = run.meta.parent;
  if (typeof parent === "string") {
    const p = ok(others.find((r) => r.name === parent));
    if (p) return p;
  }
  if (typeof run.meta.compare_group === "string") {
    const ref = ok(others.find((r) => r.name === "reference"));
    if (ref) return ref;
    const group = ok(others.find((r) => r.name === run.meta.compare_group));
    if (group) return group;
  }
  return null;
}

function diffMagnitude(a: ArrayLike<number>, b: ArrayLike<number>, g: ImageGeometry): Float64Array {
  const out = new Float64Array(g.width * g.height);
  for (let y = 0; y < g.height; y++) {
    for (let x = 0; x < g.width; x++) {
      let s = 0;
      for (let c = 0; c < g.channels; c++) {
        const i = pixelIndex(g, c, y, x);
        const d = a[i] - b[i];
        s += d * d;
      }
      out[y * g.width + x] = Math.sqrt(s);
    }
  }
  return out;
}

function buildRows(run: Run, k: number, g: ImageGeometry, cols: number, diff: Run | null): Row[] {
  const range = valueRange(run);
  const vmax = maxAbsVelocity(run) * Math.sqrt(g.channels);
  const xt: Uint8ClampedArray[] = [];
  const x1: Uint8ClampedArray[] = [];
  const vh: Uint8ClampedArray[] = [];
  const dh: Uint8ClampedArray[] = [];
  const last = k >= run.steps;
  const dk = diff ? nearestStep(diff, run.ts[k]) : 0;
  const dmax = (range[1] - range[0]) / 2;
  for (let b = 0; b < cols; b++) {
    const x = stateAt(run, k, b);
    xt.push(toRGBA(x, g, range));
    x1.push(toRGBA(x1HatAt(run, k, b), g, range));
    if (!last) vh.push(heatmapRGBA(pixelMagnitude(velocityAt(run, k, b), g), g.width, g.height, vmax));
    if (diff) dh.push(heatmapRGBA(diffMagnitude(x, stateAt(diff, dk, b), g), g.width, g.height, dmax));
  }
  const rows: Row[] = [
    { label: "x_t", cells: xt },
    { label: "x1_hat", hint: "predicted final", cells: x1 },
  ];
  const preview = previewOf(run);
  if (preview) {
    const cells = [];
    for (let b = 0; b < cols; b++) cells.push(previewRGBA(preview, run.steps, run.batch, k, b));
    rows.push({
      label: "decoded",
      hint: last ? "x1_hat of the last step" : "x1_hat, decoded",
      cells,
      width: preview.width,
      height: preview.height,
    });
  }
  if (!last) rows.push({ label: "|v|", hint: `0 to ${vmax.toPrecision(3)}`, cells: vh });
  if (diff) rows.push({ label: "|x_t - " + diff.name + "|", hint: `0 to ${dmax}`, cells: dh });
  return rows;
}

export function ImageView() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const k = state.step;
  const g = useMemo(() => imageGeometry(run), [run]);
  const diff = useMemo(() => diffTarget(state, run), [state, run]);
  const cols = Math.min(run.batch, MAX_COLUMNS);
  const rows = useMemo(() => buildRows(run, k, g, cols, diff), [run, k, g, cols, diff]);
  const [wrap, size] = useSize<HTMLDivElement>();
  const labelW = 92;
  const gap = 4;
  const avail = Math.max(size.width - labelW - 8, 100);
  const cell = Math.max(32, Math.min(160, Math.floor(avail / cols - gap)));
  const focus = state.selected !== null && state.selected < run.batch ? state.selected : null;

  return (
    <div className="image-view">
      <div className="view-toolbar">
        <span className="view-title">
          Step {k}, {g.width}x{g.height}
          {g.channels > 1 ? `x${g.channels}` : ""} {g.layout}
        </span>
        {run.batch > cols && <span className="muted">showing {cols} of {run.batch} samples</span>}
        {focus !== null && (
          <button className="btn small" onClick={() => dispatch({ type: "select", sample: null })}>
            Back to grid
          </button>
        )}
      </div>
      <div ref={wrap} className="image-scroll">
        {focus === null ? (
          <table className="image-grid">
            <tbody>
              {rows.map((row) => (
                <tr key={row.label}>
                  <th style={{ width: labelW }}>
                    <div>{row.label}</div>
                    {row.hint && <div className="muted small">{row.hint}</div>}
                  </th>
                  {row.cells.map((rgba, b) => (
                    <td key={b}>
                      <ImageCell
                        rgba={rgba}
                        width={row.width ?? g.width}
                        height={row.height ?? g.height}
                        size={cell}
                        title={`sample ${b}`}
                        onClick={() => dispatch({ type: "select", sample: b })}
                      />
                    </td>
                  ))}
                </tr>
              ))}
              <tr>
                <th />
                {rows[0].cells.map((_, b) => (
                  <td key={b} className="muted small center">
                    {b}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
        ) : (
          <FocusView run={run} rows={rows} b={focus} g={g} width={size.width} />
        )}
      </div>
    </div>
  );
}

function FocusView({ run, rows, b, g, width }: { run: Run; rows: Row[]; b: number; g: ImageGeometry; width: number }) {
  const { state, dispatch } = useStore();
  const n = rows.length;
  const big = Math.max(96, Math.min(320, Math.floor((width - 16) / Math.min(n, 2)) - 16));
  const brushing = state.brush.enabled;
  return (
    <div className="focus-view">
      <div className="focus-head">
        <button className="btn small" disabled={b === 0} onClick={() => dispatch({ type: "select", sample: b - 1 })}>
          {"<"}
        </button>
        <span>
          sample <b>{b}</b> of {run.batch}
        </span>
        <button
          className="btn small"
          disabled={b >= run.batch - 1}
          onClick={() => dispatch({ type: "select", sample: b + 1 })}
        >
          {">"}
        </button>
        {brushing && <span className="muted">Paint on x_t to mark the edit region. Shift or right drag erases.</span>}
      </div>
      <div className="focus-grid">
        {rows.map((row, i) => (
          <figure key={row.label}>
            <div className="focus-cell" style={{ width: big }}>
              <ImageCell
                rgba={row.cells[b]}
                width={row.width ?? g.width}
                height={row.height ?? g.height}
                size={big}
              />
              {i === 0 && brushing && <BrushCanvas g={g} size={big} />}
            </div>
            <figcaption>
              {row.label}
              {row.hint && <span className="muted small"> {row.hint}</span>}
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
