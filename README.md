# flowscope

Debugger and visualizer for flow matching / rectified flow samplers.

Records every solver step of a sampling run to a `.fscope` file. The viewer steps through the trajectory and shows the state, velocity and predicted final sample at each step, compares solvers and step counts against a reference run, and can re-run sampling from an edited state.

Recording and viewing are separate, so a run can be recorded once and opened later.

Demo with example traces, no install needed: https://srirampraveenva.github.io/flowscope/

![Glyph images at step 3 of 8](docs/images/glyphs.png)

## Install

```
git clone https://github.com/srirampraveenva/flowscope
cd flowscope
pip install -e ".[dev]"
cd viewer && npm install && npm run build && cd ..
```

The core package depends only on numpy. Use `".[torch]"` for the torch adapter. `npm run build` puts the viewer inside the Python package so `flowscope serve` can host it.

## Quick start

```
flowscope demo --model gmm:glyphs
flowscope info flowscope-demo.fscope
flowscope serve flowscope-demo.fscope
```

`demo` samples the same noise with euler (8 and 32 steps), heun (8), rk4 (8) and an rk4 reference (200), and writes all five runs to one file. `info` prints a per-step report. `serve` opens the viewer with live editing enabled.

Built-in models (`flowscope models`) are Gaussian mixtures with closed-form velocity fields, so no training or GPU is needed:

- 2-D: `eight_gaussians`, `two_moons`, `checkerboard`, `spiral`
- 16x16 images: `glyphs` (grayscale), `glyphs_rgb`

![Eight Gaussians at t = 0.5 with trails, velocities and predicted endpoints](docs/images/points.png)

## Recording a model

Any function `velocity(x, t)` that maps a batch of shape `(B, *D)` to the same shape works.

```python
import numpy as np
import flowscope

def velocity(x, t):
    ...

x0 = np.random.default_rng(0).standard_normal((8, 4, 32, 32)).astype(np.float32)
trace = flowscope.record(
    velocity, x0,
    solver="heun", num_steps=20, schedule="shifted", schedule_kwargs={"shift": 3.0},
    meta={"data_kind": "image", "layout": "CHW"},
)
trace.save("run.fscope")
```

Solvers: `euler`, `midpoint`, `heun`, `rk4`. Schedules: `uniform`, `shifted`, `cosine`. Multiple runs go in one file with `flowscope.save_traces(path, {"euler-20": a, "heun-10": b})`.

### PyTorch

```python
from flowscope.adapters.torch import TorchVelocity, ActivationProbe

velocity = TorchVelocity(net, device="cuda", flip_time=True)
probe = velocity.attach(ActivationProbe(net.blocks[6], reduce="mean"))
trace = flowscope.record(velocity, x0, solver="euler", num_steps=28, probes={"block6": probe})
velocity.close()
```

`flip_time=True` is for models trained with t = 1 as noise (SD3, FLUX). `ActivationProbe` stores a layer's output at every step. See `examples/train_toy_flow.py` for a full example that trains a small MLP flow and records it.

### Live editing on your own model

```
flowscope serve runs.fscope --model mypkg.models:make_model
flowscope serve --model path/to/models.py:make_model
```

`--model` takes a toy model name or `module:attribute`, where the attribute is a `LiveModel` or a zero-argument factory that returns one. `flowscope.live_model(velocity, sample_shape, name, meta)` builds one from a velocity function. To branch from runs in a file, the model name must match the `model` entry in their metadata. See `examples/live_model.py`.

### Real model example

```
pip install -e ".[torch]" diffusers transformers accelerate
python examples/record_rectified_flow.py --prompt "a red fox in the snow" --out rf.fscope
flowscope serve rf.fscope
```

Records 2-Rectified Flow distilled from Stable Diffusion 1.5 (`XCLiu/2_rectified_flow_from_sd_1_5`, CC BY-NC 4.0) with euler at 25 and 4 steps, heun at 12 and an rk4 reference, all from the same latent noise. Every step stores `x1_hat` decoded through the VAE, which the viewer shows as a "decoded" row. Needs a CUDA GPU for 512px. The weights download on the first run.

### diffusers

`flowscope.adapters.diffusers.DiffusersFlowRecorder` records a diffusers flow matching pipeline through `callback_on_step_end`. Experimental, only tested against a mocked pipeline so far.

## Viewer

- Main view: scatter plot for 2-D data (trails, velocity arrows, predicted endpoint `x1_hat = x_t + (1 - t) v`), image grid otherwise (`x_t`, `x1_hat`, `|v|`)
- Plots over t: velocity norm, cosine between consecutive velocities, distance from `x1_hat` to the final sample, change in `x1_hat` per step
- Compare table: NFE, straightness and RMS error against the reference run
- Live mode (`flowscope serve` with a model): add noise to or scale the state at the current step, optionally inside a painted mask, and re-run from there. The branch is added as a new run with a diff against its parent.
- Also in live mode: per-step sensitivity bars (change in the final sample per unit of noise added at that step), the model's velocity field behind 2-D runs, and solver comparisons from the same noise, kept as runs.

The same metrics, plus `sensitivity`, are available in `flowscope.diagnostics`.

## Conventions

t goes from 0 (noise) to 1 (data), `x_t = (1 - t) x0 + t x1`, target velocity `x1 - x0`. Models trained in the other direction are converted in the adapters.

- File format: [docs/trace-format.md](docs/trace-format.md)
- Server API: [docs/server-api.md](docs/server-api.md)

## Layout

```
src/flowscope/    recorder, solvers, schedules, trace format, diagnostics, server, CLI
  toy/            Gaussian mixture models with exact velocities
  adapters/       torch and diffusers
viewer/           React + TypeScript web app
tests/            pytest suite
examples/         training and recording examples
docs/             file format and server API
```

Tests: `pytest` in the root, `npm test` in `viewer/`.

## Roadmap

- SD3 / FLUX on real weights with decoded `x1_hat` previews
- Attention map probes for transformer velocity networks
- Diffusion samplers and other ODE/SDE-based models

## License

MIT
