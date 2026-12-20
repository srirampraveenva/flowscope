// Data kind detection and image helpers.

import type { Run } from "./fscope";

export type DataKind = "points" | "image" | "vector";
export type Layout = "HW" | "CHW" | "HWC";

export function dataKind(run: Pick<Run, "meta" | "sampleShape">): DataKind {
  const declared = run.meta.data_kind;
  if (declared === "points" || declared === "image" || declared === "vector") return declared;
  const shape = run.sampleShape;
  if (shape.length === 1 && shape[0] === 2) return "points";
  if (shape.length === 2 || shape.length === 3) return "image";
  return "vector";
}

export interface ImageGeometry {
  layout: Layout;
  width: number;
  height: number;
  channels: number;
}

export function imageLayout(run: Pick<Run, "meta" | "sampleShape">): Layout {
  const declared = run.meta.layout;
  if (declared === "HW" || declared === "CHW" || declared === "HWC") return declared;
  return run.sampleShape.length === 2 ? "HW" : "CHW";
}

export function imageGeometry(run: Pick<Run, "meta" | "sampleShape">): ImageGeometry {
  const shape = run.sampleShape;
  const layout = imageLayout(run);
  if (layout === "HW" || shape.length === 2) {
    return { layout: "HW", height: shape[0], width: shape[1] ?? 1, channels: 1 };
  }
  if (layout === "HWC") return { layout, height: shape[0], width: shape[1], channels: shape[2] };
  return { layout: "CHW", channels: shape[0], height: shape[1], width: shape[2] };
}

/** Flat index of channel c at pixel (y, x) within one sample. */
export function pixelIndex(g: ImageGeometry, c: number, y: number, x: number): number {
  switch (g.layout) {
    case "HW":
      return y * g.width + x;
    case "HWC":
      return (y * g.width + x) * g.channels + c;
    case "CHW":
      return (c * g.height + y) * g.width + x;
  }
}

export function valueRange(run: Pick<Run, "meta">): [number, number] {
  const r = run.meta.value_range;
  if (Array.isArray(r) && r.length === 2 && typeof r[0] === "number" && typeof r[1] === "number" && r[1] > r[0]) {
    return [r[0], r[1]];
  }
  return [-1, 1];
}

/** RGBA pixels for one sample. One channel is grey, three or more use the first three as RGB. */
export function toRGBA(
  values: ArrayLike<number>,
  g: ImageGeometry,
  range: [number, number],
  out = new Uint8ClampedArray(g.width * g.height * 4),
): Uint8ClampedArray {
  const [lo, hi] = range;
  const scale = 255 / (hi - lo);
  const rgb = g.channels >= 3;
  for (let y = 0; y < g.height; y++) {
    for (let x = 0; x < g.width; x++) {
      const p = (y * g.width + x) * 4;
      if (rgb) {
        out[p] = (values[pixelIndex(g, 0, y, x)] - lo) * scale;
        out[p + 1] = (values[pixelIndex(g, 1, y, x)] - lo) * scale;
        out[p + 2] = (values[pixelIndex(g, 2, y, x)] - lo) * scale;
      } else {
        const v = (values[pixelIndex(g, 0, y, x)] - lo) * scale;
        out[p] = v;
        out[p + 1] = v;
        out[p + 2] = v;
      }
      out[p + 3] = 255;
    }
  }
  return out;
}

/** Per-pixel L2 magnitude across channels, length width * height. */
export function pixelMagnitude(values: ArrayLike<number>, g: ImageGeometry): Float64Array {
  const out = new Float64Array(g.width * g.height);
  for (let y = 0; y < g.height; y++) {
    for (let x = 0; x < g.width; x++) {
      let s = 0;
      for (let c = 0; c < g.channels; c++) {
        const v = values[pixelIndex(g, c, y, x)];
        s += v * v;
      }
      out[y * g.width + x] = Math.sqrt(s);
    }
  }
  return out;
}

// Perceptual dark-to-bright colormap (magma-like), sampled at 9 stops.
const STOPS: [number, number, number][] = [
  [0, 0, 4],
  [28, 16, 68],
  [79, 18, 123],
  [129, 37, 129],
  [181, 54, 122],
  [229, 80, 100],
  [251, 135, 97],
  [254, 194, 135],
  [252, 253, 191],
];

export function colormap(u: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, Number.isFinite(u) ? u : 0)) * (STOPS.length - 1);
  const i = Math.min(Math.floor(x), STOPS.length - 2);
  const f = x - i;
  const a = STOPS[i];
  const b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** RGBA heatmap of a scalar field scaled to [0, max]. */
export function heatmapRGBA(
  field: ArrayLike<number>,
  width: number,
  height: number,
  max: number,
  out = new Uint8ClampedArray(width * height * 4),
): Uint8ClampedArray {
  const inv = max > 0 ? 1 / max : 0;
  for (let i = 0; i < width * height; i++) {
    const [r, g, b] = colormap(field[i] * inv);
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
  }
  return out;
}

export function maxOf(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
  return m;
}

/** Decoded images stored by a probe as extras.preview, uint8 with shape (S, B, H, W, C), C 1 or 3. */
export interface Preview {
  width: number;
  height: number;
  channels: number;
  data: Uint8Array;
}

export function previewOf(run: Pick<Run, "extras" | "steps" | "batch">): Preview | null {
  const a = run.extras["preview"];
  if (!a || a.dtype !== "|u1" || !(a.data instanceof Uint8Array)) return null;
  const s = a.shape;
  if (s.length !== 5 || s[0] !== run.steps || s[1] !== run.batch) return null;
  if (s[4] !== 1 && s[4] !== 3) return null;
  return { height: s[2], width: s[3], channels: s[4], data: a.data };
}

/** RGBA pixels of the preview at step k for sample b. The last state shows the last step's preview. */
export function previewRGBA(p: Preview, steps: number, batch: number, k: number, b: number): Uint8ClampedArray {
  const step = Math.min(k, steps - 1);
  const n = p.width * p.height;
  const base = (step * batch + b) * n * p.channels;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const q = base + i * p.channels;
    out[i * 4] = p.data[q];
    out[i * 4 + 1] = p.data[q + (p.channels === 3 ? 1 : 0)];
    out[i * 4 + 2] = p.data[q + (p.channels === 3 ? 2 : 0)];
    out[i * 4 + 3] = 255;
  }
  return out;
}
