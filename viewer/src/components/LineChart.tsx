import { useMemo, useState } from "react";
import { useSize } from "../hooks";
import { fmt } from "../format";

export interface Series {
  name: string;
  color: string;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  width?: number;
  opacity?: number;
}

interface Props {
  title: string;
  series: Series[];
  marker?: number;
  height?: number;
  /** Force the y range to include these values. */
  include?: number[];
  help?: string;
}

const M = { left: 44, right: 10, top: 8, bottom: 20 };

function niceTicks(lo: number, hi: number, count = 4): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function tickLabel(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e4 || a < 1e-2) return v.toExponential(0);
  return String(Number(v.toPrecision(3)));
}

function nearestIndex(s: Series, t: number): number {
  const x = s.x;
  const n = Math.min(x.length, s.y.length);
  let best = -1;
  let bestD = Infinity;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(x[i] - t);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

/** Small SVG line chart over t in [0, 1] with a current-time marker and hover readout. */
export function LineChart({ title, series, marker, height = 120, include = [], help }: Props) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const width = Math.max(size.width, 120);
  const iw = width - M.left - M.right;
  const ih = height - M.top - M.bottom;

  const [y0, y1] = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of series) {
      for (let i = 0; i < s.y.length; i++) {
        const v = s.y[i];
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    for (const v of include) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (!Number.isFinite(lo)) return [0, 1];
    if (hi - lo < 1e-12) {
      const pad = Math.abs(hi) * 0.1 || 1;
      return [lo - pad, hi + pad];
    }
    const pad = (hi - lo) * 0.06;
    return [lo - pad, hi + pad];
  }, [series, include]);

  const sx = (t: number) => M.left + t * iw;
  const sy = (v: number) => M.top + (1 - (v - y0) / (y1 - y0)) * ih;

  const paths = useMemo(
    () =>
      series.map((s) => {
        let d = "";
        let pen = false;
        const n = Math.min(s.x.length, s.y.length);
        for (let i = 0; i < n; i++) {
          const v = s.y[i];
          if (!Number.isFinite(v)) {
            pen = false;
            continue;
          }
          d += `${pen ? "L" : "M"}${sx(s.x[i]).toFixed(1)},${sy(v).toFixed(1)}`;
          pen = true;
        }
        return d;
      }),
    // sx and sy depend only on these values.
    [series, iw, ih, y0, y1],
  );

  const yt = niceTicks(y0, y1, 3);
  const xt = [0, 0.25, 0.5, 0.75, 1];
  const ht = hover;

  return (
    <div className="chart">
      <div className="chart-title" title={help}>
        {title}
      </div>
      <div className="chart-body" ref={wrap}>
        <svg
          width={width}
          height={height}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const t = (e.clientX - r.left - M.left) / iw;
            setHover(t >= -0.02 && t <= 1.02 ? Math.min(1, Math.max(0, t)) : null);
          }}
          onMouseLeave={() => setHover(null)}
        >
          {yt.map((v) => (
            <g key={`y${v}`}>
              <line className="grid" x1={M.left} x2={M.left + iw} y1={sy(v)} y2={sy(v)} />
              <text className="tick" x={M.left - 4} y={sy(v)} dy="0.32em" textAnchor="end">
                {tickLabel(v)}
              </text>
            </g>
          ))}
          {xt.map((t) => (
            <text key={`x${t}`} className="tick" x={sx(t)} y={height - 5} textAnchor="middle">
              {t}
            </text>
          ))}
          <line className="axis" x1={M.left} x2={M.left} y1={M.top} y2={M.top + ih} />
          {paths.map((d, i) => (
            <path
              key={series[i].name}
              d={d}
              fill="none"
              stroke={series[i].color}
              strokeWidth={series[i].width ?? 1.6}
              strokeOpacity={series[i].opacity ?? 1}
              strokeLinejoin="round"
            />
          ))}
          {marker !== undefined && (
            <line className="marker" x1={sx(marker)} x2={sx(marker)} y1={M.top} y2={M.top + ih} />
          )}
          {ht !== null && (
            <>
              <line className="hover-line" x1={sx(ht)} x2={sx(ht)} y1={M.top} y2={M.top + ih} />
              {series.map((s) => {
                const i = nearestIndex(s, ht);
                if (i < 0 || !Number.isFinite(s.y[i])) return null;
                return <circle key={s.name} cx={sx(s.x[i])} cy={sy(s.y[i])} r={3} fill={s.color} />;
              })}
            </>
          )}
        </svg>
        {ht !== null && series.length > 0 && (
          <div className={sx(ht) > width / 2 ? "chart-tip left" : "chart-tip right"}>
            {series.slice(0, 10).map((s) => {
              const i = nearestIndex(s, ht);
              return (
                <div key={s.name}>
                  <span className="swatch" style={{ background: s.color }} />
                  {s.name} t={i >= 0 ? s.x[i].toFixed(3) : "-"}: <b>{i >= 0 ? fmt(s.y[i]) : "-"}</b>
                </div>
              );
            })}
            {series.length > 10 && <div className="muted">+{series.length - 10} more</div>}
          </div>
        )}
      </div>
    </div>
  );
}
