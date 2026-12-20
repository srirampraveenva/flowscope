"""Checks examples/record_rectified_flow.py against tiny random diffusers models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "record_rectified_flow.py"


@pytest.fixture(scope="module")
def ex():
    spec = importlib.util.spec_from_file_location("record_rectified_flow", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    unet = diffusers.UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        norm_num_groups=8,
    ).eval()
    vae = diffusers.AutoencoderKL(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(16,),
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        norm_num_groups=8,
    ).eval()
    return unet, vae


def test_parse_runs(ex) -> None:
    assert ex.parse_runs("euler:25, heun:12") == [("euler", 25), ("heun", 12)]
    for bad in ["euler", "nope:3", "euler:0", "euler:x"]:
        with pytest.raises(ValueError):
            ex.parse_runs(bad)


def test_euler_matches_reference_pipeline_loop(ex, tiny) -> None:
    unet, _ = tiny
    b, n, g = 2, 4, 2.0
    cond = torch.randn(b, 7, 32)
    uncond = torch.randn(b, 7, 32)
    velocity = ex.RectifiedFlowVelocity(unet, cond, uncond, g, "cpu", torch.float32)
    x0 = np.random.default_rng(0).standard_normal((b, 4, 8, 8)).astype(np.float32)
    trace = flowscope_record(velocity, x0, n)

    # The model's own sampling loop: t_model = (1 - i/N) * 1000, x += v / N.
    latents = torch.from_numpy(x0.copy())
    with torch.inference_mode():
        for i in range(n):
            t_model = torch.full((2 * b,), (1.0 - i / n) * 1000.0)
            v = unet(
                torch.cat([latents, latents]),
                t_model,
                encoder_hidden_states=torch.cat([uncond, cond]),
            ).sample
            v_u, v_c = v.chunk(2)
            latents = latents + (v_u + g * (v_c - v_u)) / n
    np.testing.assert_allclose(trace.final, latents.numpy(), rtol=1e-4, atol=1e-4)


def flowscope_record(velocity, x0, n):
    import flowscope

    return flowscope.record(velocity, x0, solver="euler", num_steps=n)


def test_no_guidance_uses_one_pass(ex, tiny) -> None:
    unet, _ = tiny
    cond = torch.randn(1, 7, 32)
    velocity = ex.RectifiedFlowVelocity(unet, cond, None, 1.5, "cpu", torch.float32)
    assert not velocity.guided
    out = velocity(np.zeros((1, 4, 8, 8), np.float32), 0.3)
    assert out.shape == (1, 4, 8, 8) and out.dtype == np.float32


def test_batch_mismatch_raises(ex, tiny) -> None:
    unet, _ = tiny
    velocity = ex.RectifiedFlowVelocity(
        unet, torch.randn(2, 7, 32), None, 1.0, "cpu", torch.float32
    )
    with pytest.raises(ValueError):
        velocity(np.zeros((3, 4, 8, 8), np.float32), 0.0)


def test_record_runs_with_previews(ex, tiny, tmp_path: Path) -> None:
    import flowscope

    unet, vae = tiny
    cond = torch.randn(2, 7, 32)
    velocity = ex.RectifiedFlowVelocity(
        unet, cond, torch.randn(2, 7, 32), 1.5, "cpu", torch.float32
    )
    preview = ex.DecodedPreview(vae, 12, "cpu", torch.float32)
    x0 = np.random.default_rng(1).standard_normal((2, 4, 8, 8)).astype(np.float32)
    traces = ex.record_runs(
        velocity,
        preview,
        x0,
        [("euler", 3), ("heun", 2)],
        ("rk4", 2),
        {"model": ex.MODEL_NAME, "data_kind": "image", "layout": "CHW"},
        log=lambda *_: None,
    )
    assert list(traces) == ["euler-3", "heun-2", "reference"]
    for trace in traces.values():
        np.testing.assert_array_equal(trace.initial, x0)
        p = trace.extras["preview"]
        assert p.dtype == np.uint8 and p.shape == (trace.num_steps, 2, 12, 12, 3)
    path = tmp_path / "rf.fscope"
    flowscope.save_traces(path, traces)
    loaded = flowscope.load_traces(path)
    assert loaded["heun-2"].meta["model"] == ex.MODEL_NAME
    np.testing.assert_array_equal(
        loaded["euler-3"].extras["preview"], traces["euler-3"].extras["preview"]
    )


def test_main_end_to_end_with_tiny_models(
    ex, tiny, tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import flowscope

    unet, vae = tiny
    monkeypatch.setattr(
        ex, "load_pipeline", lambda device, dtype: SimpleNamespace(unet=unet, vae=vae)
    )
    monkeypatch.setattr(
        ex,
        "encode_prompts",
        lambda pipe, prompt, neg, batch, device: (
            torch.randn(batch, 7, 32),
            torch.randn(batch, 7, 32),
        ),
    )
    out = tmp_path / "main.fscope"
    code = ex.main(
        [
            "--size",
            "64",
            "--batch-size",
            "1",
            "--runs",
            "euler:2",
            "--reference",
            "none",
            "--preview-size",
            "16",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    runs = flowscope.load_traces(out)
    assert list(runs) == ["euler-2"]
    assert runs["euler-2"].xs.shape == (3, 1, 4, 8, 8)
    assert runs["euler-2"].extras["preview"].shape == (2, 1, 16, 16, 3)
