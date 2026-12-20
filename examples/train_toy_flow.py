"""Train a small flow matching MLP on a 2-D toy dataset and record it.

    python examples/train_toy_flow.py [out.fscope]

Trains MLPVelocity on eight Gaussians arranged on a circle, then samples
from the same starting noise with the euler and heun solvers. Both runs go
into one .fscope file (default toy-mlp.fscope) that the viewer can open.
Each run also stores, per step, the norm of the last hidden layer's
activation for every sample, captured with an ActivationProbe.

Needs PyTorch: pip install "flowscope[torch]".
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from flowscope import record, save_traces
from flowscope.adapters.torch import (
    ActivationProbe,
    MLPVelocity,
    TorchVelocity,
    train_flow_matching,
)

MODEL_NAME = "torch-mlp:eight_gaussians"
SEED = 0


def eight_gaussians(n: int, rng: np.random.Generator) -> np.ndarray:
    """Eight Gaussian blobs of std 0.1 on a circle of radius 2."""
    angles = rng.integers(0, 8, size=n) * (2.0 * np.pi / 8.0)
    centers = 2.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return (centers + 0.1 * rng.standard_normal((n, 2))).astype(np.float32)


def main(out_path: str = "toy-mlp.fscope") -> None:
    torch.manual_seed(SEED)
    model = MLPVelocity(dim=2, hidden=128, layers=3)

    start = time.perf_counter()
    losses = train_flow_matching(
        model, eight_gaussians, steps=3000, batch_size=512, lr=2e-3, seed=SEED
    )
    print(
        f"trained {len(losses)} steps in {time.perf_counter() - start:.1f} s, "
        f"loss {np.mean(losses[:100]):.3f} -> {np.mean(losses[-100:]):.3f}"
    )

    velocity = TorchVelocity(model)
    # model.net[5] is the SiLU after the third hidden layer.
    hidden = velocity.attach(
        ActivationProbe(model.net[5], reduce=lambda h: h.norm(dim=1))
    )

    x0 = np.random.default_rng(SEED).standard_normal((512, 2)).astype(np.float32)
    meta = {"data_kind": "points", "model": MODEL_NAME, "seed": SEED}
    runs = {}
    for solver in ("euler", "heun"):
        runs[solver] = record(
            velocity,
            x0,
            solver=solver,
            num_steps=20,
            probes={"hidden_norm": hidden},
            meta=meta,
        )
    velocity.close()

    path = save_traces(out_path, runs)
    for name, trace in runs.items():
        radius = np.linalg.norm(trace.final, axis=1)
        print(
            f"{name}: {trace.num_steps} steps, {trace.total_nfe} NFE, "
            f"median final radius {np.median(radius):.3f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
