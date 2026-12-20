# flowscope

flowscope is a step-through debugger for flow matching and rectified flow samplers. It records every solver step of a sampling run to a file, and a web viewer lets you scrub through the trajectory, look at the velocity field and the predicted final sample at each step, compare solvers and step counts against a reference, and edit the state at any step to see how the output changes.

![Glyph images at step 3 of 8, with the predicted final sample already settled](docs/images/glyphs.png)

Sampling a flow model is an ODE solve from noise at t = 0 to data at t = 1, so a run is a trajectory you can inspect step by step. flowscope records it in a form you can replay. A cluster job writes a `.fscope` file, and you open it on your laptop. When the model is small enough to run locally, the viewer can also re-run it live from an edited step.

## Install

```
git clone https://github.com/srirampraveenva/flowscope
cd flowscope
pip install -e ".[dev]"
cd viewer && npm install && npm run build && cd ..
```

The Python package needs only numpy. The torch adapter needs `pip install -e ".[torch]"`. The viewer build step writes the web app into the package so `flowscope serve` can host it.

## Quick start

```
flowscope demo --model gmm:glyphs
flowscope info flowscope-demo.fscope
flowscope serve flowscope-demo.fscope
```

`demo` samples the same starting noise with euler at 8 and 32 steps, heun at 8, rk4 at 8 and an rk4 reference at 200 steps, and writes all five runs to one file. `info` prints a per-step report. `serve` opens the viewer, and because the demo runs come from a built-in model, live editing works straight away.

The built-in models are Gaussian mixtures, so their velocity field is exact and needs no training or GPU. `flowscope models` lists them: four 2-D point sets (`eight_gaussians`, `two_moons`, `checkerboard`, `spiral`) and 16x16 glyph images in grayscale and RGB.

![Eight Gaussians at t = 0.5 with trails, velocity arrows and predicted endpoints](docs/images/points.png)

## Recording your own model

A velocity function takes a batch `x` of shape `(B, *D)` and a time `t`, and returns an array of the same shape.

```python
import numpy as np
import flowscope

def velocity(x, t):
    ...  # your model

x0 = np.random.default_rng(0).standard_normal((8, 4, 32, 32)).astype(np.float32)
trace = flowscope.record(
    velocity, x0,
    solver="heun", num_steps=20, schedule="shifted", schedule_kwargs={"shift": 3.0},
    meta={"data_kind": "image", "layout": "CHW"},
)
trace.save("run.fscope")
```

For a PyTorch network, wrap it with `TorchVelocity`. Models trained with t = 1 as noise (SD3 and FLUX use this convention) need `flip_time=True`. `ActivationProbe` records a hidden layer's output at every step next to the trajectory.

```python
from flowscope.adapters.torch import TorchVelocity, ActivationProbe

velocity = TorchVelocity(net, device="cuda", flip_time=True)
probe = velocity.attach(ActivationProbe(net.blocks[6], reduce="mean"))
trace = flowscope.record(velocity, x0, solver="euler", num_steps=28, probes={"block6": probe})
velocity.close()
```

`flowscope.adapters.diffusers.DiffusersFlowRecorder` records a diffusers flow matching pipeline through its step callback. It is experimental and I have only tested it against a mocked pipeline so far.

To keep several runs in one file, use `flowscope.save_traces("runs.fscope", {"euler-20": a, "heun-10": b})`. `examples/train_toy_flow.py` trains a small MLP flow with torch and records it.

## What the viewer shows

- The state at each step, as a scatter plot for 2-D data or an image grid otherwise, with trails, velocity arrows and the predicted endpoint `x1_hat = x_t + (1 - t) v`.
- Per-step charts of velocity norm, cosine between consecutive velocities, how far the predicted endpoint still is from the final sample, and how much it moves per step.
- A compare table with NFE, straightness and RMS error of each run against the reference run.
- Live editing through the server: add noise to the state at the current step or scale it, optionally only inside a brush mask on an image, re-run the rest of the trajectory and compare the branch with its parent.

The same metrics are available in Python from `flowscope.diagnostics`, together with `sensitivity`, which perturbs the state at each step and measures how much the final sample changes.

## Conventions

t runs from 0 (noise) to 1 (data) along `x_t = (1 - t) x0 + t x1`, so the target velocity is `x1 - x0`. Adapters convert models that use the reverse direction. The file format is described in [docs/trace-format.md](docs/trace-format.md) and the live server in [docs/server-api.md](docs/server-api.md).

## Layout

```
src/flowscope/    recorder, solvers, schedules, trace format, diagnostics, server, CLI
  toy/            exact Gaussian mixture models
  adapters/       torch and diffusers
viewer/           React and TypeScript web app
tests/            pytest suite
examples/         training and recording examples
docs/             file format and server API
```

Run the tests with `pytest` in the repository root and `npm test` in `viewer/`.

## Next

- Record and decode previews for latent models such as SD3 and FLUX on real weights
- Probes for attention maps in transformer velocity networks
- A static build of the viewer on GitHub Pages with example traces
- Other model families that sample by solving an ODE or SDE, starting with diffusion samplers

## License

MIT
