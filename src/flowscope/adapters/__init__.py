"""Adapters that connect real models and pipelines to flowscope.

Each adapter lives in its own submodule and is imported explicitly, so that
importing flowscope never pulls in an optional framework:

    from flowscope.adapters.torch import TorchVelocity, ActivationProbe
    from flowscope.adapters.diffusers import DiffusersFlowRecorder

flowscope.adapters.torch needs PyTorch (pip install "flowscope[torch]").
flowscope.adapters.diffusers needs nothing at import time and works on the
objects a diffusers pipeline hands to its step callback.
"""

from __future__ import annotations

__all__: list[str] = []
