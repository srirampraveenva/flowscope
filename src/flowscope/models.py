"""Models the live server can sample from, and loading them by name.

The server needs more than a velocity function: it draws fresh noise, so it
needs the sample shape, and it labels runs, so it needs a name. LiveModel
bundles those. `live_model` wraps a plain velocity function, and
`load_model` resolves a command line spec:

    gmm:glyphs                    a built-in toy model
    mypkg.models:make_model       an attribute of an importable module
    path/to/models.py:make_model  an attribute of a Python file

The attribute can be a LiveModel or a zero-argument factory that returns one.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .solvers import VelocityFn

__all__ = ["LiveModel", "SimpleModel", "live_model", "load_model", "ModelLoadError"]


class ModelLoadError(ValueError):
    """Raised when a model spec cannot be resolved."""


@runtime_checkable
class LiveModel(Protocol):
    """A model the server can sample from.

    velocity(x, t) takes x of shape (B, *sample_shape) and a float time and
    returns an array of the same shape. meta is merged into the metadata of
    every run recorded from the model, so it can carry data_kind, layout and
    value_range for the viewer.
    """

    name: str
    sample_shape: tuple[int, ...]
    meta: dict[str, Any]

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray: ...

    def sample_noise(self, batch_size: int, seed: int) -> np.ndarray: ...


@dataclass
class SimpleModel:
    """A LiveModel built from a velocity function and a sample shape.

    Noise is standard Gaussian in float32, drawn with numpy's default_rng so
    the same seed gives the same noise as the toy models.
    """

    name: str
    fn: VelocityFn
    sample_shape: tuple[int, ...]
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or "/" in self.name:
            raise ValueError(f"invalid model name {self.name!r}")
        self.sample_shape = tuple(int(d) for d in self.sample_shape)
        if not self.sample_shape or any(d < 1 for d in self.sample_shape):
            raise ValueError(f"invalid sample shape {self.sample_shape}")

    @property
    def meta(self) -> dict[str, Any]:
        return {**self.extra_meta, "model": self.name}

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        return self.fn(x, t)

    def sample_noise(self, batch_size: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch_size, *self.sample_shape), dtype=np.float32)


def live_model(
    velocity: VelocityFn,
    sample_shape: tuple[int, ...],
    name: str,
    meta: Mapping[str, Any] | None = None,
) -> SimpleModel:
    """Wrap a velocity function so the live server can sample from it.

    name must match the "model" entry in the metadata of any recorded runs
    you want to branch from in the viewer.
    """
    return SimpleModel(
        name=name, fn=velocity, sample_shape=sample_shape, extra_meta=dict(meta or {})
    )


def load_model(spec: str) -> LiveModel:
    """Resolve a toy model name or a "module:attribute" spec to a LiveModel."""
    toy = _toy_model(spec)
    if toy is not None:
        return toy
    module_part, sep, attr = spec.rpartition(":")
    if not sep or not module_part or not attr:
        raise ModelLoadError(
            f"unknown model {spec!r}: expected a toy model name "
            f"({', '.join(_toy_names()) or 'none installed'}) or module:attribute"
        )
    module = _import(module_part)
    obj: Any = module
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ModelLoadError(f"{module_part} has no attribute {attr!r}") from None
    if not isinstance(obj, LiveModel) and callable(obj):
        try:
            obj = obj()
        except TypeError as exc:
            raise ModelLoadError(
                f"{spec} must be a LiveModel or a factory that takes no arguments: {exc}"
            ) from None
    if not isinstance(obj, LiveModel):
        raise ModelLoadError(
            f"{spec} gave a {type(obj).__name__}, not a LiveModel. Wrap a velocity "
            "function with flowscope.live_model(velocity, sample_shape, name)"
        )
    return obj


def _import(module_part: str) -> Any:
    looks_like_file = (
        module_part.endswith(".py") or "/" in module_part or "\\" in module_part
    )
    if looks_like_file:
        path = Path(module_part).expanduser().resolve()
        if not path.is_file():
            raise ModelLoadError(f"no such file: {module_part}")
        name = f"_flowscope_user_{path.stem}_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ModelLoadError(f"cannot import {module_part}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
        return module
    try:
        return importlib.import_module(module_part)
    except ModuleNotFoundError as exc:
        raise ModelLoadError(f"cannot import {module_part}: {exc}") from None


def _toy_model(name: str) -> LiveModel | None:
    try:
        from . import toy
    except ImportError:
        return None
    if name not in toy.list_models():
        return None
    return toy.get_model(name)


def _toy_names() -> list[str]:
    try:
        from . import toy
    except ImportError:
        return []
    return list(toy.list_models())
