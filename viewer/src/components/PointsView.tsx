import { useEffect, useMemo, useRef, type MouseEvent } from "react";
import { useStore } from "../context";
import { useDevicePixelRatio, useSize } from "../hooks";
import { dataKind } from "../lib/datakind";
import { nearestStep, type Run } from "../lib/fscope";
import { maxVelocityNorm } from "../lib/cache";
import { activeRun, drawnEntries, type RunEntry } from "../store";
import { fmt } from "../format";

interface Bounds {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

const boundsCache = new WeakMap<Run, Bounds>();

function runBounds(run: Run): Bounds {
  let b = boundsCache.get(run);
  if (b) return b;
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  const xs = run.xs;
  for (let i = 0; i + 1 < xs.length; i += 2) {
    const x = xs[i];
    const y = xs[i + 1];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  b = { x0, x1, y0, y1 };
  boundsCache.set(run, b);
  return b;
}

interface Transform {
  sx: (x: number) => number;
  sy: (y: number) => number;
  scale: number;
  span: number;
}

function makeTransform(b: Bounds, w: number, h: number): Transform {
  const pad = 0.06;
  const bw = Math.max(b.x1 - b.x0, 1e-9);
  const bh = Math.max(b.y1 - b.y0, 1e-9);
  const scale = Math.min((w * (1 - 2 * pad)) / bw, (h * (1 - 2 * pad)) / bh);
  const cx = (b.x0 + b.x1) / 2;
  const cy = (b.y0 + b.y1) / 2;
  return {
    sx: (x) => w / 2 + (x - cx) * scale,
    sy: (y) => h / 2 - (y - cy) * scale,
    scale,
    span: Math.max(bw, bh),
  };
}

// Caps that keep drawing fast for very large batches.
const MAX_TRAILS = 600;
const MAX_ARROWS = 1500;

function drawRun(
  ctx: CanvasRenderingContext2D,
  entry: RunEntry,
  k: number,
  active: boolean,
  tf: Transform,
  opts: { trails: boolean; arrows: boolean; x1hat: boolean },
) {
  const { run, color } = entry;
  const B = run.batch;
  const xs = run.xs;
  const vs = run.vs;
  const at = (step: number, b: number) => (step * B + b) * 2;
  ctx.globalAlpha = active ? 1 : 0.6;

  if (opts.trails && k > 0) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.globalAlpha = active ? 0.35 : 0.2;
    ctx.beginPath();
    const nb = Math.min(B, MAX_TRAILS);
    for (let b = 0; b < nb; b++) {
      let i = at(0, b);
      ctx.moveTo(tf.sx(xs[i]), tf.sy(xs[i + 1]));
      for (let s = 1; s <= k; s++) {
        i = at(s, b);
        ctx.lineTo(tf.sx(xs[i]), tf.sy(xs[i + 1]));
      }
    }
    ctx.stroke();
    ctx.globalAlpha = active ? 1 : 0.6;
  }

  if (k < run.steps && (opts.x1hat || opts.arrows)) {
    const h = 1 - run.ts[k];
    const nb = Math.min(B, MAX_ARROWS);
    if (opts.x1hat) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.globalAlpha = active ? 0.55 : 0.3;
      ctx.beginPath();
      for (let b = 0; b < nb; b++) {
        const i = at(k, b);
        const j = (k * B + b) * 2;
        ctx.moveTo(tf.sx(xs[i]), tf.sy(xs[i + 1]));
        ctx.lineTo(tf.sx(xs[i] + h * vs[j]), tf.sy(xs[i + 1] + h * vs[j + 1]));
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = active ? 0.9 : 0.5;
      ctx.beginPath();
      for (let b = 0; b < nb; b++) {
        const i = at(k, b);
        const j = (k * B + b) * 2;
        const px = tf.sx(xs[i] + h * vs[j]);
        const py = tf.sy(xs[i + 1] + h * vs[j + 1]);
        ctx.moveTo(px - 3, py - 3);
        ctx.lineTo(px + 3, py + 3);
        ctx.moveTo(px - 3, py + 3);
        ctx.lineTo(px + 3, py - 3);
      }
      ctx.stroke();
    }
    if (opts.arrows) {
      const vmax = maxVelocityNorm(run);
      const len = vmax > 0 ? (0.08 * tf.span) / vmax : 0;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.globalAlpha = active ? 0.85 : 0.45;
      ctx.beginPath();
      for (let b = 0; b < nb; b++) {
        const i = at(k, b);
        const j = (k * B + b) * 2;
        const ax = tf.sx(xs[i]);
        const ay = tf.sy(xs[i + 1]);
        const dx = vs[j] * len * tf.scale;
        const dy = -vs[j + 1] * len * tf.scale;
        const bx = ax + dx;
        const by = ay + dy;
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        const l = Math.hypot(dx, dy);
        if (l > 4) {
          const ux = dx / l;
          const uy = dy / l;
          ctx.moveTo(bx, by);
          ctx.lineTo(bx - 4 * ux + 2.5 * uy, by - 4 * uy - 2.5 * ux);
          ctx.moveTo(bx, by);
          ctx.lineTo(bx - 4 * ux - 2.5 * uy, by - 4 * uy + 2.5 * ux);
        }
      }
      ctx.stroke();
    }
  }

  const r = B > 2000 ? 1.2 : B > 300 ? 1.8 : 2.8;
  ctx.fillStyle = color;
  ctx.globalAlpha = active ? 0.95 : 0.6;
  ctx.beginPath();
  for (let b = 0; b < B; b++) {
    const i = at(k, b);
    const px = tf.sx(xs[i]);
    const py = tf.sy(xs[i + 1]);
    ctx.moveTo(px + r, py);
    ctx.arc(px, py, r, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.globalAlpha = 1;
}

function drawSelected(ctx: CanvasRenderingContext2D, run: Run, b: number, k: number, tf: Transform, color: string) {
  if (b >= run.batch) return;
  const B = run.batch;
  ctx.strokeStyle = "#f4f4f5";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let s = 0; s <= run.steps; s++) {
    const i = (s * B + b) * 2;
    const px = tf.sx(run.xs[i]);
    const py = tf.sy(run.xs[i + 1]);
    if (s === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  const i = (k * B + b) * 2;
  ctx.fillStyle = color;
  ctx.strokeStyle = "#f4f4f5";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(tf.sx(run.xs[i]), tf.sy(run.xs[i + 1]), 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawAxes(ctx: CanvasRenderingContext2D, tf: Transform, w: number, h: number) {
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  const ox = tf.sx(0);
  const oy = tf.sy(0);
  if (ox > 0 && ox < w) {
    ctx.moveTo(Math.round(ox) + 0.5, 0);
    ctx.lineTo(Math.round(ox) + 0.5, h);
  }
  if (oy > 0 && oy < h) {
    ctx.moveTo(0, Math.round(oy) + 0.5);
    ctx.lineTo(w, Math.round(oy) + 0.5);
  }
  ctx.stroke();
}

export function PointsView() {
  const { state, dispatch } = useStore();
  const run = activeRun(state)!;
  const [wrap, size] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const dpr = useDevicePixelRatio();
  const entries = useMemo(
    () => drawnEntries(state).filter((e) => dataKind(e.run) === "points" && e.run.sampleSize === 2),
    [state.runs, state.active], // drawnEntries reads only these fields
  );
  const t = run.ts[state.step];
  const bounds = useMemo(() => {
    const b: Bounds = { x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity };
    for (const e of entries) {
      const r = runBounds(e.run);
      b.x0 = Math.min(b.x0, r.x0);
      b.x1 = Math.max(b.x1, r.x1);
      b.y0 = Math.min(b.y0, r.y0);
      b.y1 = Math.max(b.y1, r.y1);
    }
    return b;
  }, [entries]);

  const { width, height } = size;
  const tf = useMemo(() => makeTransform(bounds, width, height), [bounds, width, height]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || width === 0 || height === 0) return;
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    drawAxes(ctx, tf, width, height);
    for (const e of entries) {
      const active = e.run === run;
      const k = active ? state.step : nearestStep(e.run, t);
      drawRun(ctx, e, k, active, tf, state.view);
    }
    if (state.selected !== null) {
      for (const e of entries) {
        if (e.run !== run && e.run.batch !== run.batch) continue;
        const k = e.run === run ? state.step : nearestStep(e.run, t);
        drawSelected(ctx, e.run, state.selected, k, tf, e.color);
      }
    }
  }, [entries, run, state.step, state.view, state.selected, tf, t, width, height, dpr]);

  const onClick = (ev: MouseEvent<HTMLCanvasElement>) => {
    const rect = ev.currentTarget.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = -1;
    let bestD = 12 * 12;
    const B = run.batch;
    for (let b = 0; b < B; b++) {
      const i = (state.step * B + b) * 2;
      const dx = tf.sx(run.xs[i]) - mx;
      const dy = tf.sy(run.xs[i + 1]) - my;
      const d = dx * dx + dy * dy;
      if (d < bestD) {
        bestD = d;
        best = b;
      }
    }
    dispatch({ type: "select", sample: best >= 0 && best !== state.selected ? best : null });
  };

  const sel = state.selected;
  const k = state.step;
  return (
    <div className="points-view">
      <div className="view-toolbar">
        <span className="view-title">Points at step {k}</span>
        {(["trails", "arrows", "x1hat"] as const).map((key) => (
          <label key={key} className="toggle">
            <input
              type="checkbox"
              checked={state.view[key]}
              onChange={(e) => dispatch({ type: "view", key, value: e.target.checked })}
            />
            {key === "trails" ? "Trails" : key === "arrows" ? "Velocity" : "Predicted endpoint"}
          </label>
        ))}
      </div>
      <div className="canvas-wrap" ref={wrap}>
        <canvas ref={canvas} style={{ width, height }} onClick={onClick} />
      </div>
      <div className="view-footer">
        {sel !== null && sel < run.batch ? (
          <SampleInfo run={run} b={sel} k={k} />
        ) : (
          <span className="muted">Click a point to follow its path. Arrow keys step, space plays.</span>
        )}
      </div>
    </div>
  );
}

function SampleInfo({ run, b, k }: { run: Run; b: number; k: number }) {
  const i = (k * run.batch + b) * 2;
  const x = [run.xs[i], run.xs[i + 1]];
  const v = k < run.steps ? [run.vs[i], run.vs[i + 1]] : null;
  const h = 1 - run.ts[k];
  return (
    <span>
      sample <b>{b}</b>: x ({fmt(x[0])}, {fmt(x[1])})
      {v && (
        <>
          {" "}
          |v| {fmt(Math.hypot(v[0], v[1]))}, x1_hat ({fmt(x[0] + h * v[0])}, {fmt(x[1] + h * v[1])})
        </>
      )}
    </span>
  );
}
