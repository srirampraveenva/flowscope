"""ODE solvers for flow sampling, written so every velocity evaluation is visible.

A velocity function has the signature

    velocity(x: np.ndarray, t: float) -> np.ndarray

where x has shape (batch, *dims) and the result has the same shape. Each
solver step returns the next state together with the list of evaluations it
made, so the recorder can store the velocity the model actually produced at
every stage, including the intermediate stages of higher-order methods.

The first evaluation of every step is at (x, t0). The recorder relies on this
to read off the velocity at the start of each step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

__all__ = [
    "VelocityFn",
    "Evaluation",
    "StepResult",
    "Solver",
    "euler",
    "midpoint",
    "heun",
    "rk4",
    "SOLVERS",
    "get_solver",
]

VelocityFn = Callable[[np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class Evaluation:
    """One call to the velocity function inside a solver step."""

    t: float
    x: np.ndarray
    v: np.ndarray


@dataclass(frozen=True)
class StepResult:
    x_next: np.ndarray
    evaluations: list[Evaluation]

    @property
    def nfe(self) -> int:
        return len(self.evaluations)


class Solver(Protocol):
    name: str
    order: int
    nfe_per_step: int

    def __call__(
        self, velocity: VelocityFn, x: np.ndarray, t0: float, t1: float
    ) -> StepResult: ...


def _eval(velocity: VelocityFn, x: np.ndarray, t: float) -> Evaluation:
    v = np.asarray(velocity(x, float(t)))
    if v.shape != x.shape:
        raise ValueError(
            f"velocity returned shape {v.shape} for input of shape {x.shape}"
        )
    return Evaluation(float(t), x, v)


class _Euler:
    name = "euler"
    order = 1
    nfe_per_step = 1

    def __call__(self, velocity, x, t0, t1):
        h = t1 - t0
        e1 = _eval(velocity, x, t0)
        return StepResult(x + h * e1.v, [e1])


class _Midpoint:
    name = "midpoint"
    order = 2
    nfe_per_step = 2

    def __call__(self, velocity, x, t0, t1):
        h = t1 - t0
        e1 = _eval(velocity, x, t0)
        e2 = _eval(velocity, x + 0.5 * h * e1.v, t0 + 0.5 * h)
        return StepResult(x + h * e2.v, [e1, e2])


class _Heun:
    name = "heun"
    order = 2
    nfe_per_step = 2

    def __call__(self, velocity, x, t0, t1):
        h = t1 - t0
        e1 = _eval(velocity, x, t0)
        e2 = _eval(velocity, x + h * e1.v, t1)
        return StepResult(x + 0.5 * h * (e1.v + e2.v), [e1, e2])


class _RK4:
    name = "rk4"
    order = 4
    nfe_per_step = 4

    def __call__(self, velocity, x, t0, t1):
        h = t1 - t0
        e1 = _eval(velocity, x, t0)
        e2 = _eval(velocity, x + 0.5 * h * e1.v, t0 + 0.5 * h)
        e3 = _eval(velocity, x + 0.5 * h * e2.v, t0 + 0.5 * h)
        e4 = _eval(velocity, x + h * e3.v, t1)
        x_next = x + (h / 6.0) * (e1.v + 2.0 * e2.v + 2.0 * e3.v + e4.v)
        return StepResult(x_next, [e1, e2, e3, e4])


euler = _Euler()
midpoint = _Midpoint()
heun = _Heun()
rk4 = _RK4()

SOLVERS: dict[str, Solver] = {s.name: s for s in (euler, midpoint, heun, rk4)}


def get_solver(name: str) -> Solver:
    try:
        return SOLVERS[name]
    except KeyError:
        raise ValueError(
            f"unknown solver {name!r}, expected one of {sorted(SOLVERS)}"
        ) from None
