"""Record a real text-to-image rectified flow model with decoded previews.

    python examples/record_rectified_flow.py --prompt "a red fox in the snow" --out rf.fscope
    flowscope serve rf.fscope

The model is 2-Rectified Flow distilled from Stable Diffusion 1.5
(XCLiu/2_rectified_flow_from_sd_1_5 on Hugging Face, CC BY-NC 4.0 license).
The weights download on the first run. A CUDA GPU is strongly recommended,
on CPU use a small --size and few steps.

Needs: pip install "flowscope[torch]" diffusers transformers accelerate

Every run starts from the same latent noise, so the viewer can compare the
solvers against the reference run. Each step also stores the predicted
endpoint x1_hat decoded through the VAE, shown in the viewer as the
"decoded" row.

Conventions of this model, from its reference pipeline: the UNet takes
t_model = (1 - t) * 1000, where flowscope's t runs from 0 (noise) to 1
(data), and its output is the velocity in flowscope's direction, so latents
move as x + dt * v. Classifier-free guidance here is v_u + g * (v_c - v_u).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import flowscope
from flowscope import StepInfo

MODEL_ID = "XCLiu/2_rectified_flow_from_sd_1_5"
MODEL_NAME = "2-rectified-flow-sd15"


class RectifiedFlowVelocity:
    """flowscope velocity for a rectified flow UNet with classifier-free guidance."""

    def __init__(
        self,
        unet: Any,
        cond: torch.Tensor,
        uncond: torch.Tensor | None,
        guidance: float,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self.unet = unet
        self.cond = cond
        self.uncond = uncond
        self.guidance = guidance
        self.device = device
        self.dtype = dtype

    @property
    def guided(self) -> bool:
        return self.uncond is not None and self.guidance != 1.0

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        latents = torch.from_numpy(np.ascontiguousarray(x)).to(self.device, self.dtype)
        b = latents.shape[0]
        if self.cond.shape[0] != b:
            raise ValueError(
                f"prompt embeddings are for batch {self.cond.shape[0]}, got {b}"
            )
        if self.guided:
            inp = torch.cat([latents, latents])
            emb = torch.cat([self.uncond, self.cond])
        else:
            inp, emb = latents, self.cond
        t_model = torch.full((inp.shape[0],), (1.0 - t) * 1000.0, device=self.device)
        v = self.unet(inp, t_model, encoder_hidden_states=emb).sample
        if self.guided:
            v_u, v_c = v.chunk(2)
            v = v_u + self.guidance * (v_c - v_u)
        return v.float().cpu().numpy().astype(x.dtype, copy=False)


class DecodedPreview:
    """Probe that decodes x1_hat through the VAE into uint8 images (B, H, W, 3)."""

    def __init__(self, vae: Any, size: int, device: str, dtype: torch.dtype) -> None:
        self.vae = vae
        self.size = size
        self.device = device
        self.dtype = dtype

    @torch.inference_mode()
    def __call__(self, info: StepInfo) -> np.ndarray:
        z = torch.from_numpy(np.ascontiguousarray(info.x1_hat)).to(
            self.device, self.dtype
        )
        img = self.vae.decode(z / self.vae.config.scaling_factor).sample
        img = (img.float() / 2 + 0.5).clamp(0, 1)
        if img.shape[-1] != self.size:
            img = F.interpolate(img, size=(self.size, self.size), mode="area")
        return (img.permute(0, 2, 3, 1) * 255).round().to(torch.uint8).cpu().numpy()


def parse_runs(text: str) -> list[tuple[str, int]]:
    """Parse "euler:25,heun:12" into [("euler", 25), ("heun", 12)]."""
    out = []
    for item in text.split(","):
        solver, _, steps = item.strip().partition(":")
        if solver not in flowscope.SOLVERS or not steps.isdigit() or int(steps) < 1:
            raise ValueError(f"bad run spec {item!r}, expected solver:steps")
        out.append((solver, int(steps)))
    return out


def record_runs(
    velocity: RectifiedFlowVelocity,
    preview: DecodedPreview | None,
    x0: np.ndarray,
    runs: Sequence[tuple[str, int]],
    reference: tuple[str, int] | None,
    meta: dict[str, Any],
    log=print,
) -> dict[str, flowscope.Trace]:
    """Record every run from the same starting latents x0."""
    probes = {"preview": preview} if preview is not None else None
    plan = [(f"{s}-{n}", s, n) for s, n in runs]
    if reference is not None:
        plan.append(("reference", *reference))
    traces = {}
    for name, solver, steps in plan:
        log(f"recording {name}")
        traces[name] = flowscope.record(
            velocity,
            x0,
            solver=solver,
            num_steps=steps,
            probes=probes,
            dtype=np.float32,
            meta=dict(meta),
        )
    return traces


def load_pipeline(device: str, dtype: torch.dtype) -> Any:
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    return pipe.to(device)


@torch.inference_mode()
def encode_prompts(pipe: Any, prompt: str, negative: str, batch: int, device: str):
    def enc(text: str) -> torch.Tensor:
        ids = pipe.tokenizer(
            [text] * batch,
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        return pipe.text_encoder(ids)[0]

    return enc(prompt), enc(negative)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompt", default="a photo of a red fox sitting in the snow")
    p.add_argument("--negative", default="", help="negative prompt for guidance")
    p.add_argument("--guidance", type=float, default=1.5, help="1 turns guidance off")
    p.add_argument(
        "--runs", default="euler:25,euler:4,heun:12", help="solver:steps,..."
    )
    p.add_argument("--reference", default="rk4:25", help='solver:steps, or "none"')
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--size", type=int, default=512, help="image size in pixels")
    p.add_argument("--preview-size", type=int, default=256, help="0 disables previews")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="rectified-flow.fscope")
    args = p.parse_args(argv)

    if args.size % 8:
        p.error("--size must be a multiple of 8")
    runs = parse_runs(args.runs)
    reference = None if args.reference == "none" else parse_runs(args.reference)[0]
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32

    pipe = load_pipeline(args.device, dtype)
    cond, uncond = encode_prompts(
        pipe, args.prompt, args.negative, args.batch_size, args.device
    )
    velocity = RectifiedFlowVelocity(
        pipe.unet,
        cond,
        uncond if args.guidance != 1.0 else None,
        args.guidance,
        args.device,
        dtype,
    )
    preview = (
        DecodedPreview(pipe.vae, args.preview_size, args.device, dtype)
        if args.preview_size > 0
        else None
    )
    channels = pipe.unet.config.in_channels
    side = args.size // 8
    x0 = np.random.default_rng(args.seed).standard_normal(
        (args.batch_size, channels, side, side), dtype=np.float32
    )
    meta = {
        "model": MODEL_NAME,
        "model_id": MODEL_ID,
        "prompt": args.prompt,
        "guidance": args.guidance,
        "seed": args.seed,
        "data_kind": "image",
        "layout": "CHW",
        "value_range": [-3.0, 3.0],
    }
    traces = record_runs(velocity, preview, x0, runs, reference, meta)
    flowscope.save_traces(args.out, traces)
    print(
        f"wrote {len(traces)} runs to {args.out}, open it with: flowscope serve {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
