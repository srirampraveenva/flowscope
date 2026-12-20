"""Run a sampler and record everything it does into a Trace.

    from flowscope import record
    trace = record(velocity, x0, solver="heun", num_steps=20)
    trace.save("run.fscope")

Probes let you store extra per-step arrays next to the trajectory, such as a
decoded preview of the predicted endpoint or an activation captured by a
forward hook. A probe gets a StepInfo and returns an array, and the arrays
for all steps are stacked into trace.extras[name].
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import __version__
from .schedules import get_schedule, validate_schedule
from .solvers import Solver, VelocityFn, get_solver
from .trace import Trace

__all__ = ["StepInfo", "Probe", "record", "resume", "branch"]


@dataclass(frozen=True)
class StepInfo:
    """What a probe sees at the start of solver step k."""

    k: int
    t: float
    t_next: float
    x: np.ndarray
    v: np.ndarray

    @property
    def x1_hat(self) -> np.ndarray:
        return self.x + (1.0 - self.t) * self.v


Probe = Callable[[StepInfo], np.ndarray]


def record(
    velocity: VelocityFn,
    x0: np.ndarray,
    *,
    solver: str | Solver = "euler",
    num_steps: int | None = None,
    schedule: str | np.ndarray = "uniform",
    schedule_kwargs: Mapping[str, float] | None = None,
    record_stages: bool = False,
    probes: Mapping[str, Probe] | None = None,
    dtype: Any = None,
    meta: Mapping[str, Any] | None = None,
) -> Trace:
    """Integrate dx/dt = velocity(x, t) from the first to the last schedule time.

    Args:
        velocity: model velocity function, velocity(x, t) -> same shape as x.
        x0: starting state of shape (batch, *dims), usually Gaussian noise.
        solver: solver name ("euler", "midpoint", "heun", "rk4") or object.
        num_steps: number of solver steps. Required when schedule is a name.
        schedule: schedule name or an explicit increasing array of times.
        schedule_kwargs: extra arguments for a named schedule, e.g. shift.
        record_stages: also store the velocity at every intermediate stage
            of multi-stage solvers.
        probes: name -> function(StepInfo) -> array, stored per step.
        dtype: dtype for stored arrays. Integration always runs in the
            dtype of x0; this only affects what is kept.
        meta: free-form metadata stored in the trace (must be JSON-able).
    """
    solver_obj = get_solver(solver) if isinstance(solver, str) else solver
    ts = _resolve_schedule(schedule, num_steps, schedule_kwargs)
    trace = _integrate(
        velocity,
        np.asarray(x0),
        ts,
        solver_obj,
        record_stages=record_stages,
        probes=probes or {},
        dtype=dtype,
    )
    trace.meta.update(
        {
            "solver": solver_obj.name,
            "solver_order": solver_obj.order,
            "schedule": schedule if isinstance(schedule, str) else "custom",
            "schedule_kwargs": dict(schedule_kwargs or {}),
            "num_steps": int(len(ts) - 1),
            "convention": "t=0 noise, t=1 data, x_t=(1-t)x0+t*x1",
            "flowscope_version": __version__,
            "created_unix": time.time(),
        }
    )
    if meta:
        trace.meta.update(meta)
    return trace


def resume(
    velocity: VelocityFn,
    trace: Trace,
    step: int,
    x: np.ndarray | None = None,
    *,
    solver: str | Solver | None = None,
    record_stages: bool | None = None,
    probes: Mapping[str, Probe] | None = None,
) -> Trace:
    """Re-run the tail of a trace from step k, optionally from a new state.

    Returns a full-length trace: steps before k are copied from the original,
    steps from k on are recomputed. Pass x to start the tail from an edited
    state instead of trace.xs[step].

    The tail is integrated in the dtype of the stored trajectory, so resuming
    a float32 trace from step 0 reproduces it exactly. Cast the trace to
    float64 first if you want a more accurate tail.

    Probe outputs from the original run would not match the new tail, so
    extras are dropped unless probes are given again. Then the tail is probed
    and joined to the original head for every probe name the original has.
    """
    if not 0 <= step <= trace.num_steps:
        raise ValueError(f"step must be in [0, {trace.num_steps}]")
    solver_name = solver or trace.meta.get("solver", "euler")
    solver_obj = (
        get_solver(solver_name) if isinstance(solver_name, str) else solver_name
    )
    if record_stages is None:
        record_stages = trace.stage_ts is not None
    start = trace.xs[step] if x is None else np.asarray(x, dtype=trace.xs.dtype)
    if start.shape != trace.xs.shape[1:]:
        raise ValueError(f"x must have shape {trace.xs.shape[1:]}, got {start.shape}")

    meta = dict(trace.meta)
    meta.update({"branched_from_step": int(step), "edited": x is not None})

    if step == trace.num_steps:
        xs = trace.xs.copy()
        xs[-1] = start
        return Trace(
            ts=trace.ts,
            xs=xs,
            vs=trace.vs,
            nfe=trace.nfe,
            meta=meta,
            stage_ts=trace.stage_ts,
            stage_vs=trace.stage_vs,
        )

    tail = _integrate(
        velocity,
        start,
        trace.ts[step:],
        solver_obj,
        record_stages=record_stages,
        probes=probes or {},
        dtype=trace.xs.dtype,
    )
    head = slice(0, step)
    stage_ts = stage_vs = None
    if record_stages and trace.stage_ts is not None and tail.stage_ts is not None:
        if trace.stage_ts.shape[1] == tail.stage_ts.shape[1]:
            stage_ts = np.concatenate([trace.stage_ts[head], tail.stage_ts])
            stage_vs = np.concatenate([trace.stage_vs[head], tail.stage_vs])
    elif record_stages and step == 0:
        stage_ts, stage_vs = tail.stage_ts, tail.stage_vs
    extras: dict[str, np.ndarray] = {}
    for name, arr in tail.extras.items():
        if step == 0:
            extras[name] = arr
        elif name in trace.extras and trace.extras[name].shape[1:] == arr.shape[1:]:
            extras[name] = np.concatenate([trace.extras[name][head], arr])
    meta["solver"] = solver_obj.name
    return Trace(
        ts=trace.ts,
        xs=np.concatenate([trace.xs[:step], tail.xs]),
        vs=np.concatenate([trace.vs[head], tail.vs]),
        nfe=np.concatenate([trace.nfe[head], tail.nfe]),
        meta=meta,
        stage_ts=stage_ts,
        stage_vs=stage_vs,
        extras=extras,
    )


def branch(
    velocity: VelocityFn,
    trace: Trace,
    step: int,
    delta: np.ndarray,
    **kwargs: Any,
) -> Trace:
    """Add delta to the state at step k and re-run from there."""
    return resume(velocity, trace, step, trace.xs[step] + delta, **kwargs)


def _resolve_schedule(
    schedule: str | np.ndarray,
    num_steps: int | None,
    schedule_kwargs: Mapping[str, float] | None,
) -> np.ndarray:
    if isinstance(schedule, str):
        if num_steps is None:
            raise ValueError("num_steps is required with a named schedule")
        return get_schedule(schedule, num_steps, **(schedule_kwargs or {}))
    ts = validate_schedule(schedule)
    if num_steps is not None and num_steps != len(ts) - 1:
        raise ValueError("num_steps does not match the given schedule")
    return ts


def _integrate(
    velocity: VelocityFn,
    x0: np.ndarray,
    ts: np.ndarray,
    solver: Solver,
    *,
    record_stages: bool,
    probes: Mapping[str, Probe],
    dtype: Any,
) -> Trace:
    if x0.ndim < 2:
        raise ValueError("x0 must have shape (batch, *dims)")
    store = (lambda a: np.asarray(a, dtype=dtype)) if dtype is not None else np.asarray
    xs = [store(x0)]
    vs, nfe, stage_ts, stage_vs = [], [], [], []
    probe_out: dict[str, list[np.ndarray]] = {name: [] for name in probes}
    x = x0
    for k in range(len(ts) - 1):
        t0, t1 = float(ts[k]), float(ts[k + 1])
        result = solver(velocity, x, t0, t1)
        first = result.evaluations[0]
        if first.t != t0:
            raise RuntimeError(f"solver {solver.name} did not evaluate at t0 first")
        vs.append(store(first.v))
        nfe.append(result.nfe)
        if record_stages:
            stage_ts.append([e.t for e in result.evaluations])
            stage_vs.append(np.stack([store(e.v) for e in result.evaluations]))
        if probes:
            info = StepInfo(k=k, t=t0, t_next=t1, x=x, v=first.v)
            for name, probe in probes.items():
                probe_out[name].append(np.asarray(probe(info)))
        x = result.x_next
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"non-finite state after step {k} (t={t1:.4f})")
        xs.append(store(x))
    return Trace(
        ts=ts,
        xs=np.stack(xs),
        vs=np.stack(vs),
        nfe=np.asarray(nfe),
        stage_ts=np.asarray(stage_ts) if record_stages else None,
        stage_vs=np.stack(stage_vs) if record_stages else None,
        extras={name: np.stack(arrs) for name, arrs in probe_out.items()},
    )
