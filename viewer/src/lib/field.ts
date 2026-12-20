// Velocity fields fetched from the live server, cached by request.

import { api, type FieldRequest, type VelocityField } from "./api";

const MAX_ENTRIES = 256;
const cache = new Map<string, VelocityField>();

/** Cache key for a field request. Numbers are rounded so tiny float noise does not miss the cache. */
export function fieldKey(req: FieldRequest): string {
  const r = (x: number) => Number(x.toPrecision(6));
  return [req.model ?? "", r(req.t), ...req.bounds.map(r), req.grid ?? ""].join("|");
}

export function cachedField(req: FieldRequest): VelocityField | undefined {
  return cache.get(fieldKey(req));
}

export async function loadField(req: FieldRequest, signal?: AbortSignal): Promise<VelocityField> {
  const key = fieldKey(req);
  const hit = cache.get(key);
  if (hit) return hit;
  const field = await api.field(req, signal);
  if (cache.size >= MAX_ENTRIES) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  cache.set(key, field);
  return field;
}

/**
 * Square bounds, snapped to a coarse step, that cover a visible region. Snapping keeps
 * the request the same while the view only moves by a little, so the cache hits.
 */
export function fieldBounds(x0: number, x1: number, y0: number, y1: number): [number, number, number, number] {
  const span = Math.max(x1 - x0, y1 - y0, 1e-9);
  const unit = Math.pow(10, Math.floor(Math.log10(span))) / 4;
  const half = Math.ceil((span + unit) / 2 / unit) * unit;
  const cx = Math.round((x0 + x1) / 2 / unit) * unit;
  const cy = Math.round((y0 + y1) / 2 / unit) * unit;
  return [cx - half, cx + half, cy - half, cy + half];
}
