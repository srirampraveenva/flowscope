import { useEffect, useRef, type PointerEvent } from "react";
import { useStore } from "../context";
import type { ImageGeometry } from "../lib/datakind";

/** Transparent overlay that paints a pixel mask into the store. */
export function BrushCanvas({ g, size }: { g: ImageGeometry; size: number }) {
  const { state, dispatch } = useStore();
  const ref = useRef<HTMLCanvasElement>(null);
  const painting = useRef<null | 0 | 1>(null);
  const working = useRef<Float32Array | null>(null);
  const { brush } = state;
  const valid = brush.mask && brush.width === g.width && brush.height === g.height ? brush.mask : null;
  const height = Math.round((size * g.height) / g.width);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = g.width;
    c.height = g.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(g.width, g.height);
    if (valid) {
      for (let i = 0; i < valid.length; i++) {
        img.data[i * 4] = 56;
        img.data[i * 4 + 1] = 189;
        img.data[i * 4 + 2] = 248;
        img.data[i * 4 + 3] = Math.round(valid[i] * 140);
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [valid, g.width, g.height]);

  const paint = (ev: PointerEvent<HTMLCanvasElement>) => {
    const mask = working.current;
    if (painting.current === null || !mask) return;
    const rect = ev.currentTarget.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * g.width;
    const py = ((ev.clientY - rect.top) / rect.height) * g.height;
    const r = brush.size;
    const value = painting.current;
    for (let y = Math.floor(py - r); y <= Math.ceil(py + r); y++) {
      for (let x = Math.floor(px - r); x <= Math.ceil(px + r); x++) {
        if (x < 0 || y < 0 || x >= g.width || y >= g.height) continue;
        const dx = x + 0.5 - px;
        const dy = y + 0.5 - py;
        if (dx * dx + dy * dy <= r * r) mask[y * g.width + x] = value;
      }
    }
    dispatch({ type: "brush", patch: { mask: new Float32Array(mask), width: g.width, height: g.height } });
  };

  return (
    <canvas
      ref={ref}
      className="brush-layer"
      style={{ width: size, height }}
      onContextMenu={(e) => e.preventDefault()}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        painting.current = e.shiftKey || e.button === 2 ? 0 : 1;
        working.current = valid ? new Float32Array(valid) : new Float32Array(g.width * g.height);
        paint(e);
      }}
      onPointerMove={paint}
      onPointerUp={() => (painting.current = null)}
      onPointerCancel={() => (painting.current = null)}
    />
  );
}
