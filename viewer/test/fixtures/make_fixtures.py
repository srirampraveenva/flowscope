"""Generate the viewer test fixtures.

Run from the repository root with the flowscope venv active:

    python viewer/test/fixtures/make_fixtures.py

Writes runs.fscope (several runs in one file) and expected.json (diagnostics
computed with numpy from the stored arrays).
"""

import json
from pathlib import Path

import numpy as np

import flowscope
from flowscope import diagnostics as dg

HERE = Path(__file__).parent


def point_velocity(x, t):
    centers = np.array([[1.5, 0.5], [-1.0, 1.0], [0.0, -1.5], [1.0, -1.0], [-1.5, -0.5]])
    c = centers[: x.shape[0]]
    rot = np.stack([-x[:, 1], x[:, 0]], axis=1)
    return (c - x) + 0.6 * (1.0 - t) * rot


def pattern(h=16, w=16):
    yy, xx = np.mgrid[0:h, 0:w]
    p = -np.ones((h, w))
    p[(np.abs(yy - h / 2 + 0.5) < 2) | (np.abs(xx - w / 2 + 0.5) < 2)] = 0.8
    return p


def image_velocity(x, t):
    return 1.5 * (pattern()[None] - x)


def rgb_velocity(x, t):
    p = pattern(8, 8)
    target = np.stack([p, -p, 0.5 * p])[None]
    return 1.2 * (target - x)


def main():
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((5, 2))
    probes = {"x1_norm": lambda info: np.linalg.norm(info.x1_hat, axis=-1)}
    heun = flowscope.record(
        point_velocity, x0, solver="heun", num_steps=6, record_stages=True,
        probes=probes, meta={"data_kind": "points", "model": "test:points"},
    )
    euler = flowscope.record(
        point_velocity, x0, solver="euler", num_steps=10,
        meta={"data_kind": "points", "model": "test:points"},
    )
    reference = flowscope.record(
        point_velocity, x0, solver="rk4", num_steps=24,
        meta={"data_kind": "points", "model": "test:points"},
    )
    other = flowscope.record(
        point_velocity, rng.standard_normal((5, 2)), solver="euler", num_steps=4,
        meta={"model": "test:points"},
    )

    img0 = rng.standard_normal((2, 16, 16)).astype(np.float32)
    img = flowscope.record(
        image_velocity, img0, solver="euler", num_steps=8, dtype=np.float32,
        meta={"data_kind": "image", "layout": "HW", "value_range": [-1, 1], "model": "test:image"},
    )
    noise = 0.5 * np.random.default_rng(1).standard_normal(img0.shape).astype(np.float32)
    img_branch = flowscope.branch(image_velocity, img, 3, noise)
    img_branch.meta["parent"] = "image"

    rgb0 = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
    rgb = flowscope.record(
        rgb_velocity, rgb0, solver="midpoint", num_steps=5, dtype=np.float32,
        meta={"model": "test:rgb"},
    )

    runs = {
        "heun": heun,
        "euler": euler,
        "reference": reference,
        "other": other,
        "image": img,
        "image@3": img_branch,
        "rgb": rgb,
    }
    flowscope.save_traces(HERE / "runs.fscope", runs)

    # Expected diagnostics, from the arrays as stored on disk.
    loaded = flowscope.load_traces(HERE / "runs.fscope")
    expected = {}
    for name, tr in loaded.items():
        e = {
            "velocity_norm": dg.velocity_norm(tr).tolist(),
            "step_cosine": dg.step_cosine(tr).tolist(),
            "endpoint_drift": dg.endpoint_drift(tr, relative=True).tolist(),
            "endpoint_change": dg.endpoint_change(tr).tolist(),
            "straightness": dg.straightness(tr).tolist(),
            "x1_hat_last": tr.x1_hat[-1].reshape(tr.batch_size, -1)[0].tolist(),
        }
        expected[name] = e
    expected["final_error"] = {
        "heun": dg.final_error(loaded["heun"], loaded["reference"]).tolist(),
        "euler": dg.final_error(loaded["euler"], loaded["reference"]).tolist(),
        "image@3": dg.final_error(loaded["image@3"], loaded["image"]).tolist(),
    }
    (HERE / "expected.json").write_text(json.dumps(expected))


if __name__ == "__main__":
    main()
