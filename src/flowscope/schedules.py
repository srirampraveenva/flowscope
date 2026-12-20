"""Timestep schedules for flow sampling.

flowscope uses one time convention everywhere: t runs from 0 (pure noise) to
1 (data), with the linear interpolation path

    x_t = (1 - t) * x0 + t * x1,    x0 ~ noise,  x1 ~ data,

so the target velocity is v = x1 - x0. Adapters for models that use the
reverse convention (t = 1 is noise, as in SD3 and FLUX) convert at the
boundary, so everything inside the library sees increasing t.

A schedule is a 1-D float64 array of length num_steps + 1 that starts at 0,
ends at 1 and is strictly increasing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "uniform",
    "shifted",
    "cosine",
    "get_schedule",
    "validate_schedule",
    "SCHEDULES",
]


def validate_schedule(ts: np.ndarray) -> np.ndarray:
    """Return ts as float64 after checking it is a valid schedule."""
    ts = np.asarray(ts, dtype=np.float64)
    if ts.ndim != 1 or ts.size < 2:
        raise ValueError("a schedule needs at least two time points")
    if not np.all(np.diff(ts) > 0):
        raise ValueError("schedule times must be strictly increasing")
    if ts[0] < 0.0 or ts[-1] > 1.0:
        raise ValueError("schedule times must lie in [0, 1]")
    return ts


def uniform(num_steps: int) -> np.ndarray:
    """Evenly spaced times from 0 to 1."""
    _check_steps(num_steps)
    return np.linspace(0.0, 1.0, num_steps + 1)


def shifted(num_steps: int, shift: float = 3.0) -> np.ndarray:
    """Resolution-shifted schedule used by SD3-style rectified flow models.

    In the noise-at-1 convention the shift maps s -> shift * s / (1 + (shift - 1) * s).
    Here we apply it to s = 1 - t, so shift > 1 spends more steps near the
    noise end (small t). shift = 1 gives the uniform schedule.
    """
    _check_steps(num_steps)
    if shift <= 0:
        raise ValueError("shift must be positive")
    s = np.linspace(1.0, 0.0, num_steps + 1)
    s = shift * s / (1.0 + (shift - 1.0) * s)
    ts = 1.0 - s
    ts[0], ts[-1] = 0.0, 1.0
    return ts


def cosine(num_steps: int) -> np.ndarray:
    """Cosine spacing: small steps at both ends, larger in the middle."""
    _check_steps(num_steps)
    u = np.linspace(0.0, 1.0, num_steps + 1)
    ts = 0.5 - 0.5 * np.cos(np.pi * u)
    ts[0], ts[-1] = 0.0, 1.0
    return ts


SCHEDULES: dict[str, Callable[..., np.ndarray]] = {
    "uniform": uniform,
    "shifted": shifted,
    "cosine": cosine,
}


def get_schedule(name: str, num_steps: int, **kwargs: float) -> np.ndarray:
    """Build a schedule by name, e.g. get_schedule("shifted", 20, shift=3.0)."""
    try:
        fn = SCHEDULES[name]
    except KeyError:
        raise ValueError(
            f"unknown schedule {name!r}, expected one of {sorted(SCHEDULES)}"
        ) from None
    return validate_schedule(fn(num_steps, **kwargs))


def _check_steps(num_steps: int) -> None:
    if int(num_steps) != num_steps or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
