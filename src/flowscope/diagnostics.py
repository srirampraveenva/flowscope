"""Per-sample diagnostics computed from a recorded Trace.

Every function keeps the batch axis, so a diagnostic of shape (S, B) has one
value per solver step and per sample. Norms are L2 over all non-batch
dimensions and are computed in float64 whatever dtype the trace was stored in.

The functions answer questions such as: how straight is each sample's path,
at which step does the predicted endpoint stop moving, how far is a cheap
solver setting from a reference run, and which steps the final output is
most sensitive to.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .recorder import resume
from .solvers import VelocityFn
from .trace import Trace

__all__ = [
    "velocity_norm",
    "step_cosine",
    "path_length",
    "straightness",
    "endpoint_drift",
    "endpoint_change",
    "commit_time",
    "stage_spread",
    "final_error",
    "sensitivity",
    "pixel_delta",
    "summarize",
    "report",
]

_EPS = 1e-12


# Helpers -------------------------------------------------------------------


def _flat(a: np.ndarray, batch_axis: int) -> np.ndarray:
    """Reshape to (..., B, F) in float64, flattening the dims after the batch axis."""
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(a.shape[: batch_axis + 1] + (-1,))


def _norm(a: np.ndarray, batch_axis: int) -> np.ndarray:
    """L2 norm over every axis after batch_axis."""
    return np.linalg.norm(_flat(a, batch_axis), axis=-1)


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return num / np.maximum(den, _EPS)


# Velocity and path shape ---------------------------------------------------


def velocity_norm(trace: Trace) -> np.ndarray:
    """Norm of the velocity at the start of each step, shape (S, B)."""
    return _norm(trace.vs, 1)


def step_cosine(trace: Trace) -> np.ndarray:
    """Cosine similarity between vs[k] and vs[k + 1], shape (S - 1, B).

    Values near 1 mean the velocity kept its direction, so the path is
    locally straight there. A pair where both velocities are zero counts as
    1 and a pair where only one is zero counts as 0.
    """
    v = _flat(trace.vs, 1)
    a, b = v[:-1], v[1:]
    dot = np.sum(a * b, axis=-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    den = na * nb
    both_zero = (na <= _EPS) & (nb <= _EPS)
    cos = np.where(den > 0, dot / np.where(den > 0, den, 1.0), 0.0)
    cos = np.where(both_zero, 1.0, cos)
    return np.clip(cos, -1.0, 1.0)


def path_length(trace: Trace) -> np.ndarray:
    """Length of the polyline through the recorded states, shape (B,)."""
    return _norm(np.diff(np.asarray(trace.xs, dtype=np.float64), axis=0), 1).sum(axis=0)


def straightness(trace: Trace) -> np.ndarray:
    """Chord length over path length, shape (B,).

    A straight path gives 1.0 and a path that bends gives less. A sample
    that never moves also gets 1.0.
    """
    chord = _norm(np.asarray(trace.xs[-1], np.float64) - trace.xs[0], 0)
    length = path_length(trace)
    return np.where(length > _EPS, chord / np.maximum(length, _EPS), 1.0)


# Predicted endpoint --------------------------------------------------------


def endpoint_drift(trace: Trace, relative: bool = False) -> np.ndarray:
    """Distance from the predicted endpoint x1_hat[k] to the final state, shape (S, B).

    With relative=True the distance is divided by the distance the sample
    travelled overall, ||xs[-1] - xs[0]||.
    """
    final = np.asarray(trace.xs[-1], dtype=np.float64)
    drift = _norm(np.asarray(trace.x1_hat, dtype=np.float64) - final[None], 1)
    if relative:
        travel = _norm(final - trace.xs[0], 0)
        drift = _safe_div(drift, travel[None])
    return drift


def endpoint_change(trace: Trace) -> np.ndarray:
    """How far the predicted endpoint moves between steps k and k + 1, shape (S - 1, B)."""
    x1 = np.asarray(trace.x1_hat, dtype=np.float64)
    return _norm(np.diff(x1, axis=0), 1)


def commit_time(trace: Trace, tol: float = 0.05) -> np.ndarray:
    """Earliest time after which each sample's predicted endpoint stays put, shape (B,).

    Returns the smallest ts[k] such that the relative endpoint drift is
    below tol at step k and at every later step. A sample whose drift is
    still above tol at the last step gets 1.0.
    """
    drift = endpoint_drift(trace, relative=True)
    below = drift < tol
    # stays[k] is True when every step from k to the end is below tol.
    stays = np.flip(np.logical_and.accumulate(np.flip(below, axis=0), axis=0), axis=0)
    ts = trace.ts[:-1]
    out = np.ones(trace.batch_size, dtype=np.float64)
    any_commit = stays.any(axis=0)
    first = np.argmax(stays, axis=0)
    out[any_commit] = ts[first[any_commit]]
    return out


def stage_spread(trace: Trace) -> np.ndarray | None:
    """Largest gap between a stage velocity and the first stage of the same step.

    Shape (S, B), or None when the trace has no recorded stages. A large
    spread means the field changes a lot within one step, which is a rough
    sign of curvature that the solver has to resolve.
    """
    if trace.stage_vs is None:
        return None
    sv = np.asarray(trace.stage_vs, dtype=np.float64)
    diff = sv - sv[:, :1]
    return _norm(diff, 2).max(axis=1)


# Comparisons ---------------------------------------------------------------


def _check_same_shape(a: Trace, b: Trace) -> None:
    if a.xs.shape[1:] != b.xs.shape[1:]:
        raise ValueError(
            f"traces have different sample shapes {a.xs.shape[1:]} and {b.xs.shape[1:]}"
        )


def final_error(trace: Trace, reference: Trace, check_start: bool = True) -> np.ndarray:
    """RMS difference between the final states of trace and reference, shape (B,).

    The reference is usually the same starting noise integrated with many
    steps or a higher-order solver. With check_start=True a ValueError is
    raised unless both traces start from the same state.
    """
    _check_same_shape(trace, reference)
    if check_start and not np.allclose(trace.xs[0], reference.xs[0]):
        raise ValueError("traces start from different states, pass check_start=False")
    diff = np.asarray(trace.xs[-1], np.float64) - np.asarray(
        reference.xs[-1], np.float64
    )
    return np.sqrt(np.mean(_flat(diff, 0) ** 2, axis=-1))


def pixel_delta(a: Trace, b: Trace) -> np.ndarray:
    """Absolute difference of the final states of two traces, shape (B, *D)."""
    _check_same_shape(a, b)
    return np.abs(np.asarray(a.xs[-1]) - np.asarray(b.xs[-1]))


def sensitivity(
    velocity: VelocityFn,
    trace: Trace,
    scale: float = 0.05,
    seed: int = 0,
    steps: Sequence[int] | None = None,
) -> np.ndarray:
    """How much a small change at each step is amplified by the end, shape (len(steps), B).

    For every step k a Gaussian perturbation of standard deviation scale is
    added to xs[k], the tail is re-run with the trace's solver, and the
    ratio ||change in final state|| / ||perturbation|| is returned per
    sample. The same noise draw is used at every step so rows can be
    compared. Values above 1 mean the step amplifies changes and values
    below 1 mean it damps them. Costs one tail re-run per step.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    if steps is None:
        steps = range(trace.num_steps)
    steps = [int(k) for k in steps]
    for k in steps:
        if not 0 <= k < trace.num_steps:
            raise ValueError(f"step {k} is outside [0, {trace.num_steps - 1}]")
    rng = np.random.default_rng(seed)
    noise = scale * rng.standard_normal(trace.xs.shape[1:])
    final = np.asarray(trace.xs[-1], dtype=np.float64)
    out = np.empty((len(steps), trace.batch_size), dtype=np.float64)
    for row, k in enumerate(steps):
        start = np.asarray(trace.xs[k] + noise, dtype=trace.xs.dtype)
        delta_in = _norm(np.asarray(start, np.float64) - trace.xs[k], 0)
        rerun = resume(velocity, trace, k, start, record_stages=False)
        delta_out = _norm(np.asarray(rerun.xs[-1], np.float64) - final, 0)
        out[row] = _safe_div(delta_out, delta_in)
    return out


# Summaries -----------------------------------------------------------------


def _clean(x: float) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _series(a: np.ndarray) -> list[float | None]:
    return [_clean(v) for v in np.asarray(a, dtype=np.float64).mean(axis=1)]


def summarize(trace: Trace) -> dict[str, Any]:
    """Batch-averaged diagnostics as a JSON-able dict.

    Series of length S ("velocity_norm", "endpoint_drift" and, when stages
    were recorded, "stage_spread") line up with "t". Series of length S - 1
    ("step_cosine", "endpoint_change") describe the gap between step k and
    step k + 1. Non-finite values become None.
    """
    out: dict[str, Any] = {
        "t": [float(t) for t in trace.ts[:-1]],
        "velocity_norm": _series(velocity_norm(trace)),
        "step_cosine": _series(step_cosine(trace)),
        "endpoint_drift": _series(endpoint_drift(trace, relative=True)),
        "endpoint_change": _series(endpoint_change(trace)),
    }
    spread = stage_spread(trace)
    if spread is not None:
        out["stage_spread"] = _series(spread)
    out.update(
        {
            "straightness": _clean(straightness(trace).mean()),
            "path_length": _clean(path_length(trace).mean()),
            "commit_time": _clean(commit_time(trace).mean()),
            "total_nfe": int(trace.total_nfe),
            "num_steps": int(trace.num_steps),
            "batch_size": int(trace.batch_size),
        }
    )
    return out


def _rows(num_steps: int, max_rows: int) -> list[int]:
    if num_steps <= max_rows:
        return list(range(num_steps))
    idx = np.unique(np.linspace(0, num_steps - 1, max_rows).round().astype(int))
    return [int(i) for i in idx]


def report(trace: Trace, reference: Trace | None = None, max_rows: int = 12) -> str:
    """Short plain-text summary of a trace, as printed by `flowscope info`."""
    meta = trace.meta
    solver = meta.get("solver", "unknown")
    schedule = meta.get("schedule", "unknown")
    s = trace.num_steps
    st = straightness(trace)
    ct = commit_time(trace)
    pl = path_length(trace)
    lines = [
        f"{'solver':<14}{solver} ({schedule} schedule)",
        f"{'steps':<14}{s}  NFE {trace.total_nfe}",
        f"{'batch':<14}{trace.batch_size} x {list(trace.sample_shape)}  {trace.xs.dtype}",
        f"{'straightness':<14}mean {st.mean():.4f}  min {st.min():.4f}",
        f"{'path length':<14}mean {pl.mean():.4g}",
        f"{'commit time':<14}mean {ct.mean():.3f}  max {ct.max():.3f}  (drift < 5%)",
    ]
    if reference is not None:
        try:
            err = final_error(trace, reference)
            lines.append(
                f"{'final error':<14}mean {err.mean():.4g}  max {err.max():.4g}  (RMS vs reference)"
            )
        except ValueError as exc:
            lines.append(f"{'final error':<14}n/a ({exc})")

    vn = velocity_norm(trace).mean(axis=1)
    cos = step_cosine(trace).mean(axis=1)
    drift = endpoint_drift(trace, relative=True).mean(axis=1)
    change = endpoint_change(trace).mean(axis=1)
    lines.append("")
    header = f"{'step':>5} {'t':>7} {'|v|':>10} {'cos(v,next)':>12} {'drift':>9} {'d x1_hat':>10}"
    lines.append(header)
    for k in _rows(s, max_rows):
        c = f"{cos[k]:12.4f}" if k < s - 1 else f"{'-':>12}"
        d = f"{change[k]:10.4g}" if k < s - 1 else f"{'-':>10}"
        lines.append(f"{k:>5} {trace.ts[k]:7.4f} {vn[k]:10.4g} {c} {drift[k]:9.4f} {d}")
    if s > max_rows:
        lines.append(
            f"({len(_rows(s, max_rows))} of {s} steps shown, values are batch means)"
        )
    else:
        lines.append("(values are batch means)")
    return "\n".join(lines)
