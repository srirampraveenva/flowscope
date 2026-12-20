"""Toy models with exact velocity fields, for trying flowscope without a network.

from flowscope.toy import get_model
model = get_model("gmm:eight_gaussians")
x0 = model.sample_noise(256, seed=0)
trace = flowscope.record(model.velocity, x0, solver="heun", num_steps=20,
                         meta=model.meta)
"""

from __future__ import annotations

from functools import cache

from .datasets import BUILDERS, ToyModel
from .gmm import GaussianMixtureFlow

__all__ = ["GaussianMixtureFlow", "ToyModel", "get_model", "list_models"]


def list_models() -> list[str]:
    """Names of every registered toy model."""
    return list(BUILDERS)


@cache
def get_model(name: str) -> ToyModel:
    """Build a registered toy model by name. Repeated calls return the same object."""
    try:
        builder = BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown toy model {name!r}, expected one of {list_models()}"
        ) from None
    return builder()
