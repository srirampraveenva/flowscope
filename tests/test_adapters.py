"""Tests for flowscope.adapters (torch and diffusers)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from flowscope import record
from flowscope.adapters.diffusers import DiffusersFlowRecorder


def test_import_does_not_pull_in_torch():
    code = (
        "import sys, flowscope, flowscope.adapters, flowscope.adapters.diffusers\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'diffusers' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Diffusers mock -------------------------------------------------------------


class MockFlowScheduler:
    """Mimics FlowMatchEulerDiscreteScheduler in numpy."""

    def __init__(self, num_steps: int, shift: float = 3.0, track_index: bool = True):
        s = np.linspace(1.0, 1.0 / num_steps, num_steps)
        s = shift * s / (1.0 + (shift - 1.0) * s)
        self.sigmas = np.append(s, 0.0).astype(np.float32)
        self.timesteps = self.sigmas[:-1] * 1000.0
        self.track_index = track_index
        self._step_index = 0

    @property
    def step_index(self):
        return self._step_index if self.track_index else None

    def step(self, model_output, timestep, sample):
        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]
        self._step_index += 1
        return sample + (sigma_next - sigma) * model_output


class MockPipeline:
    """Runs the denoising loop and the step callback like diffusers does."""

    def __init__(self, scheduler, data):
        self.scheduler = scheduler
        self.data = data

    def transformer(self, x, sigma):
        # Reverse-convention velocity (noise - data) for the straight path to
        # a fixed data point: x = (1 - sigma) * data + sigma * noise.
        return (x - self.data) / sigma

    def __call__(
        self,
        latents,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=("latents",),
    ):
        for i, t in enumerate(self.scheduler.timesteps):
            sigma = self.scheduler.sigmas[i]
            out = self.transformer(latents, sigma)
            latents = self.scheduler.step(out, t, latents)
            if callback_on_step_end is not None:
                kwargs = {k: latents for k in callback_on_step_end_tensor_inputs}
                kwargs = callback_on_step_end(self, i, t, kwargs)
                latents = kwargs["latents"]
        return latents


def _run_mock(track_index=True, use_attach=False, num_steps=8):
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((2, 4, 3, 3))
    data = rng.standard_normal((2, 4, 3, 3))
    pipe = MockPipeline(MockFlowScheduler(num_steps, track_index=track_index), data)
    rec = DiffusersFlowRecorder()
    if use_attach:
        rec.attach(pipe)
    else:
        noise = rec.capture_initial(noise)
    out = pipe(
        noise, callback_on_step_end=rec, callback_on_step_end_tensor_inputs=["latents"]
    )
    rec.detach()
    return rec, pipe, noise, data, out


@pytest.mark.parametrize("track_index", [True, False])
@pytest.mark.parametrize("use_attach", [True, False])
def test_diffusers_recorder_recovers_exact_trace(track_index, use_attach):
    rec, pipe, noise, data, out = _run_mock(track_index, use_attach)
    trace = rec.to_trace(meta={"model": "mock"})
    s = len(pipe.scheduler.timesteps)
    assert trace.num_steps == s
    assert trace.ts[0] == 0.0 and trace.ts[-1] == 1.0
    assert np.all(np.diff(trace.ts) > 0)
    np.testing.assert_allclose(trace.ts, 1.0 - pipe.scheduler.sigmas.astype(np.float64))
    np.testing.assert_allclose(trace.xs[0], noise, atol=1e-6)
    np.testing.assert_allclose(trace.xs[-1], out, atol=1e-6)
    # The straight-path field has constant velocity data - noise, so the
    # predicted endpoint is the data point at every step.
    target_v = np.broadcast_to(data - noise, trace.vs.shape)
    np.testing.assert_allclose(trace.vs, target_v, atol=1e-4)
    np.testing.assert_allclose(
        trace.x1_hat, np.broadcast_to(data, trace.vs.shape), atol=1e-4
    )
    assert trace.nfe.tolist() == [1] * s
    assert trace.meta["source"] == "diffusers"
    assert trace.meta["data_kind"] == "vector"
    assert trace.meta["model"] == "mock"
    assert "convention_note" in trace.meta


def test_diffusers_attach_restores_scheduler():
    rec, pipe, *_ = _run_mock(use_attach=True)
    assert "step" not in pipe.scheduler.__dict__


def test_diffusers_decode_every_repeats_previews(tmp_path):
    rec, pipe, noise, data, _ = _run_mock(num_steps=8)
    calls = []

    def decode(lat):
        calls.append(lat.copy())
        return np.tanh(lat[:, :3])

    trace = rec.to_trace(decode=decode, decode_every=3)
    prev = trace.extras["preview"]
    assert prev.shape == (8, 2, 3, 3, 3)
    assert len(calls) == 4  # steps 0, 3, 6 and the last step 7
    np.testing.assert_allclose(calls[-1], trace.x1_hat[7], atol=1e-6)
    np.testing.assert_array_equal(prev[1], prev[0])
    np.testing.assert_array_equal(prev[2], prev[0])
    np.testing.assert_array_equal(prev[4], prev[3])
    assert not np.array_equal(prev[7], prev[6])
    assert trace.meta["preview_kind"] == "image"
    assert trace.meta["preview_every"] == 3
    trace.save(tmp_path / "d.fscope")


def test_diffusers_errors():
    rec = DiffusersFlowRecorder()
    with pytest.raises(RuntimeError):
        rec.to_trace()
    pipe = MockPipeline(MockFlowScheduler(3), np.zeros((1, 2)))
    with pytest.raises(KeyError):
        rec(pipe, 0, 1000.0, {"prompt_embeds": None})


# Torch ------------------------------------------------------------------------


def _torch():
    return pytest.importorskip("torch")


def _linear_target(x, t):
    return 2.0 * x + t


@pytest.mark.parametrize("np_dtype", [np.float32, np.float64])
def test_torch_velocity_shapes_and_dtype(np_dtype):
    torch = _torch()
    from flowscope.adapters.torch import TorchVelocity

    class Model(torch.nn.Module):
        def forward(self, x, t):
            assert t.shape == (x.shape[0],)
            assert x.dtype == torch.float32
            return 2.0 * x + t.reshape(-1, *([1] * (x.ndim - 1)))

    vel = TorchVelocity(Model())
    x = np.random.default_rng(0).standard_normal((3, 2, 4)).astype(np_dtype)
    v = vel(x, 0.25)
    assert v.shape == x.shape and v.dtype == np_dtype
    np.testing.assert_allclose(v, _linear_target(x, 0.25), rtol=1e-5, atol=1e-6)


def test_torch_velocity_flip_time_matches_analytic_field():
    torch = _torch()
    from flowscope.adapters.torch import TorchVelocity

    data = np.array([[1.5, -0.5]])

    class ReverseModel(torch.nn.Module):
        # Predicts noise - data for x_s = (1 - s) * data + s * noise.
        def forward(self, x, s):
            return (x - torch.as_tensor(data, dtype=x.dtype)) / s[:, None]

    vel = TorchVelocity(ReverseModel(), dtype=torch.float64, flip_time=True)
    x0 = np.random.default_rng(1).standard_normal((4, 2))
    trace = record(vel, x0, solver="euler", num_steps=10)
    np.testing.assert_allclose(
        trace.vs, np.broadcast_to(data - x0, trace.vs.shape), atol=1e-10
    )
    np.testing.assert_allclose(trace.final, np.broadcast_to(data, x0.shape), atol=1e-10)


def test_torch_velocity_time_scale_and_cond():
    torch = _torch()
    from flowscope.adapters.torch import TorchVelocity

    seen = {}

    def model(x, t, cond=None, scale=1.0):
        seen["t"] = t.clone()
        seen["cond"] = cond
        return torch.zeros_like(x) + scale

    cond = np.arange(3, dtype=np.float32)
    vel = TorchVelocity(
        model, time_scale=1000.0, cond=cond, model_kwargs={"scale": 2.0}
    )
    v = vel(np.zeros((3, 2), dtype=np.float32), 0.3)
    np.testing.assert_allclose(seen["t"].numpy(), [300.0] * 3, rtol=1e-6)
    assert isinstance(seen["cond"], torch.Tensor)
    np.testing.assert_array_equal(seen["cond"].numpy(), cond)
    np.testing.assert_array_equal(v, 2.0)

    flipped = TorchVelocity(model, time_scale=1000.0, flip_time=True)
    flipped(np.zeros((2, 2), dtype=np.float32), 0.3)
    np.testing.assert_allclose(seen["t"].numpy(), [700.0] * 2, rtol=1e-5)


@pytest.mark.parametrize("solver", ["heun", "midpoint", "rk4"])
@pytest.mark.parametrize("reduce", [None, "mean"])
def test_activation_probe_returns_first_stage(solver, reduce):
    torch = _torch()
    from flowscope.adapters.torch import ActivationProbe, MLPVelocity, TorchVelocity

    torch.manual_seed(0)
    model = MLPVelocity(2, hidden=16, layers=2).eval()
    vel = TorchVelocity(model)
    probe = vel.attach(ActivationProbe(model.net[1], reduce=reduce))
    x0 = np.random.default_rng(2).standard_normal((5, 2)).astype(np.float32)
    trace = record(vel, x0, solver=solver, num_steps=4, probes={"h": probe})
    vel.close()

    acts = trace.extras["h"]
    for k in range(trace.num_steps):
        captured: dict[str, object] = {}

        def hook(module, args, output, store=captured):
            store.setdefault("h", output.detach())

        handle = model.net[1].register_forward_hook(hook)
        with torch.no_grad():
            model(torch.from_numpy(trace.xs[k]), torch.full((5,), float(trace.ts[k])))
        handle.remove()
        expected = captured["h"].numpy()
        if reduce == "mean":
            expected = expected.mean(axis=1)
        np.testing.assert_allclose(acts[k], expected, rtol=1e-5, atol=1e-6)
    assert acts.shape == ((4, 5, 16) if reduce is None else (4, 5))
    assert not model.net[1]._forward_hooks


def test_activation_probe_without_attach_raises():
    torch = _torch()
    from flowscope.adapters.torch import ActivationProbe, MLPVelocity, TorchVelocity

    model = MLPVelocity(2, hidden=8, layers=1)
    probe = ActivationProbe(model.net[1])
    vel = TorchVelocity(model)
    with pytest.raises(RuntimeError):
        record(vel, np.zeros((2, 2), np.float32), num_steps=2, probes={"h": probe})
    probe.close()
    assert torch is not None


def _mixture(n, rng):
    centers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    idx = rng.integers(0, len(centers), size=n)
    return (centers[idx] + 0.1 * rng.standard_normal((n, 2))).astype(np.float32)


def test_train_flow_matching_reduces_loss_and_records():
    torch = _torch()
    from flowscope.adapters.torch import MLPVelocity, TorchVelocity, train_flow_matching

    torch.manual_seed(0)
    model = MLPVelocity(2, hidden=64, layers=3)
    losses = train_flow_matching(
        model, _mixture, steps=400, batch_size=256, lr=2e-3, seed=0
    )
    assert len(losses) == 400
    assert np.mean(losses[-50:]) < 0.8 * np.mean(losses[:50])

    data = _mixture(512, np.random.default_rng(1))
    more = train_flow_matching(MLPVelocity(2, hidden=16, layers=1), data, steps=5)
    assert len(more) == 5

    x0 = np.random.default_rng(3).standard_normal((256, 2)).astype(np.float32)
    trace = record(TorchVelocity(model), x0, solver="heun", num_steps=20)
    assert np.all(np.isfinite(trace.final))
    # Samples should land near the mixture centres, radius 2.
    radius = np.linalg.norm(trace.final, axis=1)
    assert abs(np.median(radius) - 2.0) < 0.5
