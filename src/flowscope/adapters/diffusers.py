"""Experimental adapter for diffusers flow matching pipelines.

This module records a sampling run of a diffusers pipeline that uses a flow
matching Euler scheduler (FlowMatchEulerDiscreteScheduler, as in SD3 and
FLUX) and turns it into a flowscope Trace. It never imports diffusers or
torch. It only touches the objects the pipeline passes to its step callback,
so any pipeline that follows the same callback protocol works.

It has only been tested against a mocked pipeline that reproduces the
callback protocol and the Euler scheduler update, not against a real
diffusers install. Treat it as experimental.

    from flowscope.adapters.diffusers import DiffusersFlowRecorder

    recorder = DiffusersFlowRecorder()
    latents = recorder.capture_initial(latents)   # the noise you pass in
    image = pipe(prompt, latents=latents,
                 callback_on_step_end=recorder,
                 callback_on_step_end_tensor_inputs=["latents"]).images[0]
    trace = recorder.to_trace(meta={"model": "sd3-medium"})
    trace.save("sd3.fscope")

Instead of capture_initial you can call recorder.attach(pipe) before the
run. That wraps pipe.scheduler.step so the recorder sees the latents that go
into the first step, which also works when the pipeline draws the noise
itself.

Time convention. diffusers flow schedulers use sigma, with sigma = 1 at noise
and sigma = 0 at data. flowscope uses t = 1 - sigma, so the recorded times
increase from noise to data, and the scheduler's last sigma of 0 becomes
t = 1. The Euler update x_{k+1} = x_k + (sigma_{k+1} - sigma_k) * u_k is
the same as x_{k+1} = x_k + (t_{k+1} - t_k) * v_k with v_k = -u_k, so the
velocity is recovered exactly from consecutive latents as
v_k = (x_{k+1} - x_k) / (t_{k+1} - t_k). With classifier-free guidance the
recovered velocity is the guided one, since that is what the scheduler used.
Precision is limited by the dtype of the latents, so bf16 or fp16 pipelines
give velocities with matching rounding error.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..trace import Trace

__all__ = ["DiffusersFlowRecorder"]

CONVENTION_NOTE = (
    "Recorded from a diffusers flow matching pipeline. t = 1 - sigma, so t = 0 "
    "is noise and t = 1 is data. Velocities are recovered from consecutive "
    "latents as (x[k+1] - x[k]) / (t[k+1] - t[k]), which is exact for Euler "
    "schedulers and is the guided velocity when guidance is on."
)


def _to_numpy(value: Any) -> np.ndarray:
    """Copy a numpy array or torch tensor to a float32 numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
        if hasattr(value, "float"):
            value = value.float()
        value = value.cpu().numpy()
    return np.array(value, dtype=np.float32, copy=True)


class DiffusersFlowRecorder:
    """Step callback that records the latents of a flow matching pipeline.

    Pass the recorder itself as callback_on_step_end, together with
    callback_on_step_end_tensor_inputs=["latents"]. diffusers calls
    recorder(pipe, step_index, timestep, callback_kwargs) after every
    scheduler step, and the recorder stores the new latents and the sigma
    interval of that step before handing callback_kwargs back unchanged.

    The starting latents are not part of the callback, so give them with
    capture_initial(latents) or call attach(pipe) before the run.

    A recorder holds one run. Call reset() to reuse it.
    """

    def __init__(self, latents_key: str = "latents") -> None:
        self.latents_key = latents_key
        self.reset()

    def reset(self) -> None:
        """Forget everything recorded so far."""
        self.initial: np.ndarray | None = None
        self.latents: list[np.ndarray] = []
        self.sigma_pairs: list[tuple[float, float]] = []
        self.timesteps: list[float] = []
        self._restore: Callable[[], None] | None = None

    # Capturing the start --------------------------------------------------

    def capture_initial(self, latents: Any) -> Any:
        """Store the starting latents and return them unchanged.

        Use it on the noise you pass to the pipeline as latents=. Pipelines
        that pack or scale user latents before the loop (FLUX packs them into
        tokens) expect latents already in that form, and what you pass here
        must be exactly what the first scheduler step receives.
        """
        self.initial = _to_numpy(latents)
        return latents

    def attach(self, pipe: Any) -> DiffusersFlowRecorder:
        """Wrap pipe.scheduler.step to capture the latents entering step 0.

        Only the first call is used, and the scheduler's behaviour is
        unchanged. Call detach() afterwards to put the original step back.
        """
        scheduler = pipe.scheduler
        original = scheduler.step

        def step(
            model_output: Any, timestep: Any, sample: Any, *args: Any, **kwargs: Any
        ) -> Any:
            if self.initial is None:
                self.initial = _to_numpy(sample)
            return original(model_output, timestep, sample, *args, **kwargs)

        scheduler.step = step

        def restore() -> None:
            if scheduler.__dict__.get("step") is step:
                del scheduler.step
            else:
                scheduler.step = original

        self._restore = restore
        return self

    def detach(self) -> None:
        """Undo attach()."""
        if self._restore is not None:
            self._restore()
            self._restore = None

    # Callback ---------------------------------------------------------------

    def __call__(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        if self.latents_key not in callback_kwargs:
            raise KeyError(
                f"callback_kwargs has no {self.latents_key!r}. Pass "
                f"callback_on_step_end_tensor_inputs=[{self.latents_key!r}]."
            )
        scheduler = pipe.scheduler
        sigmas = _to_numpy(scheduler.sigmas).astype(np.float64).reshape(-1)
        # After a step, FlowMatchEulerDiscreteScheduler.step_index points at
        # the sigma the step ended on. Without it, assume the run started at
        # the first sigma.
        idx = getattr(scheduler, "step_index", None)
        end = int(idx) if idx is not None else int(step_index) + 1
        if not 1 <= end < len(sigmas):
            raise IndexError(f"step ended at sigma index {end}, outside the schedule")
        self.sigma_pairs.append((float(sigmas[end - 1]), float(sigmas[end])))
        self.latents.append(_to_numpy(callback_kwargs[self.latents_key]))
        self.timesteps.append(float(_to_numpy(timestep).reshape(-1)[0]))
        return callback_kwargs

    # Conversion -------------------------------------------------------------

    @property
    def num_steps(self) -> int:
        return len(self.latents)

    def to_trace(
        self,
        meta: Mapping[str, Any] | None = None,
        decode: Callable[[np.ndarray], Any] | None = None,
        decode_every: int = 1,
    ) -> Trace:
        """Build a flowscope Trace from the recorded run.

        Args:
            meta: extra metadata merged over the defaults.
            decode: optional function mapping latents of shape (B, *D) as a
                float32 numpy array to images of shape (B, C, H, W) with
                values in [-1, 1], for example a VAE decode wrapped to take
                and return numpy. It is applied to the predicted endpoint
                x1_hat of each step and the results go to
                trace.extras["preview"].
            decode_every: decode only every n-th step. Steps in between
                repeat the most recent decoded preview, so the array still
                has one entry per step. The last step is always decoded.

        The stored states stay latents, so meta["data_kind"] is "vector".
        When decode is given, meta["preview_kind"] is "image" and
        meta["preview_every"] records decode_every.
        """
        if self.initial is None:
            raise RuntimeError(
                "initial latents unknown, call capture_initial(latents) or "
                "attach(pipe) before running the pipeline"
            )
        if not self.latents:
            raise RuntimeError(
                "no steps recorded, was the recorder passed as callback_on_step_end?"
            )
        if decode_every < 1:
            raise ValueError("decode_every must be at least 1")
        pairs = self.sigma_pairs
        for (_, a), (b, _) in zip(pairs[:-1], pairs[1:], strict=True):
            if a != b:
                raise RuntimeError(
                    "recorded steps are not consecutive, call reset() between runs"
                )

        sigmas = [self.sigma_pairs[0][0]] + [b for _, b in self.sigma_pairs]
        ts = np.clip(1.0 - np.asarray(sigmas, dtype=np.float64), 0.0, 1.0)
        if not np.all(np.diff(ts) > 0):
            raise ValueError("sigmas must be strictly decreasing over the run")

        shape = self.initial.shape
        if len(shape) < 2 or any(x.shape != shape for x in self.latents):
            raise ValueError(
                f"latents must keep the shape (batch, ...) of the initial "
                f"latents {shape} at every step"
            )
        xs = np.stack([self.initial, *self.latents])
        dt = np.diff(ts).reshape((-1,) + (1,) * (xs.ndim - 1))
        vs = ((xs[1:].astype(np.float64) - xs[:-1]) / dt).astype(xs.dtype)
        s = len(self.latents)

        info: dict[str, Any] = {
            "source": "diffusers",
            "data_kind": "vector",
            "convention_note": CONVENTION_NOTE,
            "solver": "euler",
            "solver_order": 1,
            "schedule": "custom",
            "num_steps": s,
            "sigmas": [float(x) for x in sigmas],
            "timesteps": list(self.timesteps),
        }
        extras: dict[str, np.ndarray] = {}
        if decode is not None:
            t_col = ts[:-1].reshape((-1,) + (1,) * (xs.ndim - 1))
            x1_hat = xs[:-1] + (1.0 - t_col) * vs
            previews: list[np.ndarray] = []
            last: np.ndarray | None = None
            for k in range(s):
                if last is None or k % decode_every == 0 or k == s - 1:
                    last = np.asarray(decode(x1_hat[k].astype(np.float32)))
                previews.append(last)
            extras["preview"] = np.stack(previews)
            info.update(
                {
                    "preview_kind": "image",
                    "preview_every": int(decode_every),
                    "preview_note": "extras['preview'] holds decoded x1_hat images, "
                    "CHW with values in [-1, 1]",
                }
            )
        if meta:
            info.update(meta)
        return Trace(
            ts=ts,
            xs=xs,
            vs=vs,
            nfe=np.ones(s, dtype=np.int64),
            meta=info,
            extras=extras,
        )
