"""Attach your own model to the live server.

    flowscope serve --model examples/live_model.py:make_model

The server imports this file and calls make_model() once. It must return a
LiveModel, which flowscope.live_model builds from a velocity function, a
sample shape and a name. The name has to match the "model" entry in the
metadata of recorded runs if you also want to branch from runs in a file.

For a PyTorch network, build the velocity with TorchVelocity:

    from flowscope.adapters.torch import TorchVelocity

    def make_model():
        net = load_my_network("checkpoint.pt")
        velocity = TorchVelocity(net, device="cuda")
        return flowscope.live_model(
            velocity, (4, 32, 32), "my-net",
            meta={"data_kind": "image", "layout": "CHW"},
        )
"""

from __future__ import annotations

import numpy as np

import flowscope

CENTERS = np.array([[2.0, 2.0], [-2.0, 2.0], [0.0, -2.5]])


def velocity(x: np.ndarray, t: float) -> np.ndarray:
    """Straight paths from each point to its nearest center."""
    d = ((x[:, None, :] - CENTERS[None]) ** 2).sum(-1)
    target = CENTERS[d.argmin(1)]
    return (target - x) / max(1.0 - t, 1e-3)


def make_model() -> flowscope.LiveModel:
    return flowscope.live_model(
        velocity, (2,), "nearest-center", meta={"data_kind": "points"}
    )
