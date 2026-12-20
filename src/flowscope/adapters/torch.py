"""PyTorch adapter: wrap a torch velocity network for flowscope.record.

    import torch
    from flowscope import record
    from flowscope.adapters.torch import TorchVelocity, ActivationProbe

    velocity = TorchVelocity(model, device="cuda")
    hidden = velocity.attach(ActivationProbe(model.net[3], reduce="mean"))
    trace = record(velocity, x0, solver="heun", num_steps=20,
                   probes={"hidden": hidden})
    velocity.close()

The network is called as model(x, t_batch, **kwargs), where x is a tensor of
shape (B, *D) and t_batch a 1-D tensor of shape (B,). Models trained in the
reverse time convention (t = 1 is noise, as in SD3 and FLUX) are handled with
flip_time=True, and models that expect t in [0, 1000] with time_scale=1000.

This module also holds a minimal conditional flow matching trainer and a small
MLP, which are enough to train a 2-D toy model in a few seconds on a CPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from ..recorder import StepInfo

__all__ = [
    "TorchVelocity",
    "ActivationProbe",
    "MLPVelocity",
    "train_flow_matching",
]

Reduce = Literal["mean"] | Callable[[torch.Tensor], Any] | None


class ActivationProbe:
    """Capture the output of a submodule as a flowscope probe.

    The probe registers a forward hook on module. flowscope calls probes once
    per solver step, after the whole step has run, so a multi-stage solver
    such as heun or rk4 has already called the network several times by
    then. The probe returns the activation from the first evaluation of the
    step, the one at (xs[k], ts[k]), which is the evaluation trace.vs[k]
    comes from.

    To know which evaluation is which, the probe must be attached to the
    TorchVelocity that runs the model (TorchVelocity.attach). Before each
    forward pass TorchVelocity tells the probe the current t. The hook keeps
    the first output seen for each t, and calling the probe with a StepInfo
    returns the output stored for info.t and clears the store for the next
    step.

    Args:
        module: the torch submodule to watch.
        reduce: None keeps the full activation, "mean" averages over every
            dimension but the batch, and a callable maps the activation
            tensor to an array or tensor of your choice.

    If the module returns a tuple or list, its first element is used.
    """

    def __init__(self, module: nn.Module, *, reduce: Reduce = None) -> None:
        if reduce is not None and reduce != "mean" and not callable(reduce):
            raise ValueError("reduce must be None, 'mean' or a callable")
        self.module = module
        self.reduce = reduce
        self._t: float | None = None
        self._store: dict[float, np.ndarray] = {}
        self._handle = module.register_forward_hook(self._hook)

    def set_time(self, t: float | None) -> None:
        """Tell the probe the flowscope time of the next forward pass."""
        self._t = None if t is None else float(t)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        if self._t is None or self._t in self._store:
            return
        if isinstance(output, (tuple, list)):
            output = output[0]
        self._store[self._t] = self._reduce(output.detach())

    def _reduce(self, out: torch.Tensor) -> np.ndarray:
        if self.reduce is None:
            value: Any = out
        elif self.reduce == "mean":
            dims = tuple(range(1, out.ndim))
            value = out.float().mean(dim=dims) if dims else out
        else:
            value = self.reduce(out)
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.dtype in (torch.bfloat16, torch.float16):
                value = value.float()
            value = value.cpu().numpy()
        return np.array(value, copy=True)

    def __call__(self, info: StepInfo) -> np.ndarray:
        try:
            out = self._store[float(info.t)]
        except KeyError:
            raise RuntimeError(
                f"ActivationProbe has no activation for t={info.t}. Attach it "
                "with TorchVelocity.attach(probe) and check that the module "
                "runs in the forward pass."
            ) from None
        self._store.clear()
        return out

    def close(self) -> None:
        """Remove the forward hook."""
        self._handle.remove()
        self._store.clear()


class TorchVelocity:
    """Numpy-in, numpy-out velocity function backed by a torch model.

    Args:
        model: a module or callable taking (x, t_batch, **kwargs).
        device: device the inputs are moved to.
        dtype: torch dtype for the inputs. The output is cast back to the
            numpy dtype of x.
        flip_time: set for models in the reverse convention, where t = 1 is
            noise and the network predicts noise - data (SD3, FLUX). The
            model then gets 1 - t and the returned velocity is the negated
            output.
        time_scale: the model receives t * time_scale, so 1000 suits models
            that take timesteps in [0, 1000]. Applied after flip_time.
        cond: optional conditioning passed to the model as the keyword cond.
            Numpy arrays are converted to tensors on device.
        model_kwargs: other keyword arguments passed on every call.
    """

    def __init__(
        self,
        model: Callable[..., torch.Tensor],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        flip_time: bool = False,
        time_scale: float = 1.0,
        cond: Any = None,
        model_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.flip_time = flip_time
        self.time_scale = float(time_scale)
        self.kwargs: dict[str, Any] = dict(model_kwargs or {})
        if cond is not None:
            self.kwargs["cond"] = self._to_tensor(cond)
        self.probes: list[ActivationProbe] = []

    def _to_tensor(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(np.ascontiguousarray(value))
            if value.is_floating_point():
                value = value.to(self.dtype)
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        return value

    def attach(self, probe: ActivationProbe) -> ActivationProbe:
        """Register a probe so it learns the time of every forward pass."""
        self.probes.append(probe)
        return probe

    def close(self) -> None:
        """Remove the hooks of every attached probe."""
        for probe in self.probes:
            probe.close()
        self.probes.clear()

    def __enter__(self) -> TorchVelocity:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x)
        t = float(t)
        t_model = (1.0 - t) if self.flip_time else t
        for probe in self.probes:
            probe.set_time(t)
        try:
            with torch.inference_mode():
                xt = torch.from_numpy(np.ascontiguousarray(x))
                xt = xt.to(self.device, self.dtype)
                tb = torch.full(
                    (x.shape[0],),
                    t_model * self.time_scale,
                    device=self.device,
                    dtype=self.dtype,
                )
                out = self.model(xt, tb, **self.kwargs)
                if self.flip_time:
                    out = -out
                out = out.detach()
                if out.dtype in (torch.bfloat16, torch.float16):
                    out = out.float()
                v = out.cpu().numpy()
        finally:
            for probe in self.probes:
                probe.set_time(None)
        return v.astype(x.dtype, copy=False)


def _time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
    )
    angles = 2.0 * math.pi * t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class MLPVelocity(nn.Module):
    """Small time-conditioned MLP for low-dimensional toy data.

    The input is x concatenated with a sinusoidal embedding of t, and the
    hidden layers live in self.net, an nn.Sequential of Linear and SiLU
    modules. self.net[2 * i + 1] is the activation of hidden layer i, which
    is a convenient place for an ActivationProbe.

    Args:
        dim: data dimension.
        hidden: width of every hidden layer.
        layers: number of hidden layers.
        time_dim: size of the time embedding (even).
    """

    def __init__(
        self, dim: int, hidden: int = 128, layers: int = 3, time_dim: int = 32
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be at least 1")
        if time_dim % 2:
            raise ValueError("time_dim must be even")
        self.dim = dim
        self.time_dim = time_dim
        mods: list[nn.Module] = []
        width = dim + time_dim
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        mods.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        emb = _time_embedding(t.to(x.dtype), self.time_dim)
        return self.net(torch.cat([x, emb], dim=1))


def train_flow_matching(
    model: nn.Module,
    sample_data: np.ndarray | Callable[[int, np.random.Generator], np.ndarray],
    *,
    steps: int = 2000,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> list[float]:
    """Train model with conditional flow matching and return the loss history.

    Each step draws x0 from a standard normal, x1 from the data, t uniformly
    in [0, 1], forms x_t = (1 - t) x0 + t x1, and regresses model(x_t, t)
    onto x1 - x0 with a mean squared error. The time convention is flowscope's
    own, so the trained model goes straight into TorchVelocity with the
    default settings.

    Args:
        model: a module taking (x, t) with t of shape (B,).
        sample_data: either an array of shape (N, *D) to draw rows from, or a
            function (n, rng) -> array of shape (n, *D).
        steps: optimizer steps.
        batch_size: samples per step.
        lr: Adam learning rate.
        seed: seeds both numpy and torch.
        device: device to train on.
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = torch.device(device)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    if isinstance(sample_data, np.ndarray):
        data = sample_data

        def draw(n: int) -> np.ndarray:
            return data[rng.integers(0, len(data), size=n)]
    else:
        fn = sample_data

        def draw(n: int) -> np.ndarray:
            return fn(n, rng)

    losses: list[float] = []
    for _ in range(steps):
        x1 = torch.as_tensor(np.asarray(draw(batch_size)), dtype=torch.float32)
        x0 = torch.randn(x1.shape, generator=gen)
        t = torch.rand(x1.shape[0], generator=gen)
        tc = t.reshape((-1,) + (1,) * (x1.ndim - 1))
        xt = (1.0 - tc) * x0 + tc * x1
        x1, x0, t, xt = (a.to(device) for a in (x1, x0, t, xt))
        loss = torch.mean((model(xt, t) - (x1 - x0)) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses
