"""Template: record your own torch velocity network on a cluster job.

    python examples/record_torch_model.py runs.fscope

Replace load_model() with your own network. As written it uses an untrained
MLP so the script runs end to end. Copy the .fscope file back and open it in
the viewer, or load it with flowscope.load_traces.

Needs PyTorch: pip install "flowscope[torch]".
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from flowscope import record, save_traces
from flowscope.adapters.torch import ActivationProbe, MLPVelocity, TorchVelocity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model() -> torch.nn.Module:
    # Your network must accept (x, t) where x has shape (B, *D) and t is a
    # 1-D tensor of shape (B,). If it takes other inputs, pass them through
    # TorchVelocity(cond=...) or model_kwargs={...}, or wrap it in a small
    # nn.Module that adapts the call.
    #
    #   model = MyUNet(...)
    #   model.load_state_dict(torch.load("ckpt.pt", map_location=DEVICE))
    return MLPVelocity(dim=2)


def main(out_path: str = "runs.fscope") -> None:
    model = load_model().to(DEVICE).eval()

    # Pick the line that matches how your model was trained.
    #
    # flowscope convention (t = 0 noise, t = 1 data, predicts data - noise):
    velocity = TorchVelocity(model, device=DEVICE)
    #
    # Reverse convention (t = 1 noise, predicts noise - data, as in SD3 and
    # FLUX), with timesteps in [0, 1000]:
    #   velocity = TorchVelocity(model, device=DEVICE, flip_time=True,
    #                            time_scale=1000.0)
    #
    # Half precision models: dtype=torch.bfloat16. Outputs come back in the
    # numpy dtype of the starting noise.

    # Optional: store a reduced activation of any submodule at every step.
    # "mean" keeps one number per sample, None keeps the full tensor.
    probe = velocity.attach(ActivationProbe(model.net[1], reduce="mean"))

    # Draw the starting noise once and reuse it, so runs are comparable.
    seed = 0
    x0 = np.random.default_rng(seed).standard_normal((64, 2)).astype(np.float32)

    runs = {}
    for solver, steps in [("euler", 50), ("heun", 25), ("rk4", 12)]:
        runs[f"{solver}-{steps}"] = record(
            velocity,
            x0,
            solver=solver,
            num_steps=steps,
            schedule="uniform",
            probes={"act_mean": probe},
            meta={"model": "my-model", "seed": seed, "data_kind": "points"},
        )
        print(f"recorded {solver} with {steps} steps")
    velocity.close()

    save_traces(out_path, runs)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
