from __future__ import annotations

import json

import numpy as np
import pytest

from flowscope import diagnostics as dg
from flowscope import record

B = 4
TARGET = np.array([2.0, -1.0])
ROT = np.array([[0.0, -1.0], [1.0, 0.0]])


def straight_field(x: np.ndarray, t: float) -> np.ndarray:
    """Velocity of the straight path from x0 to TARGET, exact under Euler."""
    return (TARGET - x) / (1.0 - t)


def constant_field(x: np.ndarray, t: float) -> np.ndarray:
    return np.broadcast_to(TARGET, x.shape).copy()


def rotation_field(x: np.ndarray, t: float) -> np.ndarray:
    return 2.0 * x @ ROT.T


def contracting_field(x: np.ndarray, t: float) -> np.ndarray:
    return -x


@pytest.fixture
def x0() -> np.ndarray:
    return np.random.default_rng(1).standard_normal((B, 2))


def test_straight_path(x0):
    tr = record(straight_field, x0, solver="euler", num_steps=10)
    np.testing.assert_allclose(dg.straightness(tr), 1.0, atol=1e-10)
    np.testing.assert_allclose(dg.step_cosine(tr), 1.0, atol=1e-10)
    np.testing.assert_allclose(dg.endpoint_drift(tr), 0.0, atol=1e-10)
    np.testing.assert_allclose(dg.endpoint_drift(tr, relative=True), 0.0, atol=1e-10)
    np.testing.assert_allclose(dg.endpoint_change(tr), 0.0, atol=1e-10)
    np.testing.assert_allclose(dg.commit_time(tr), tr.ts[0])
    np.testing.assert_allclose(dg.path_length(tr), np.linalg.norm(TARGET - x0, axis=1))
    np.testing.assert_allclose(
        dg.velocity_norm(tr), np.tile(np.linalg.norm(TARGET - x0, axis=1), (10, 1))
    )
    assert dg.velocity_norm(tr).shape == (10, B)
    assert dg.step_cosine(tr).shape == (9, B)


def test_curved_path(x0):
    tr = record(rotation_field, x0, solver="rk4", num_steps=20)
    assert np.all(dg.straightness(tr) < 1.0)
    assert np.all(dg.step_cosine(tr) < 1.0)
    assert np.all(dg.endpoint_drift(tr)[0] > 0)
    ct = dg.commit_time(tr)
    assert ct.shape == (B,)
    assert np.all((ct > 0) & (ct <= 1.0))


def test_commit_time_never():
    # with tol = 0 no drift is ever below tol, so every sample gets 1.0
    tr = record(rotation_field, np.ones((2, 2)), solver="rk4", num_steps=8)
    np.testing.assert_allclose(dg.commit_time(tr, tol=0.0), 1.0)


def test_final_error(x0):
    ref = record(rotation_field, x0, solver="rk4", num_steps=400)
    coarse = record(rotation_field, x0, solver="euler", num_steps=10)
    fine = record(rotation_field, x0, solver="euler", num_steps=40)
    np.testing.assert_allclose(dg.final_error(coarse, coarse), 0.0, atol=1e-12)
    assert dg.final_error(coarse, ref).shape == (B,)
    assert np.all(dg.final_error(coarse, ref) > dg.final_error(fine, ref))

    errs = [
        dg.final_error(record(rotation_field, x0, solver=s, num_steps=10), ref).mean()
        for s in ("euler", "heun", "rk4")
    ]
    assert errs[0] > errs[1] > errs[2]


def test_final_error_rejects_different_starts(x0):
    a = record(rotation_field, x0, num_steps=5)
    b = record(rotation_field, x0 + 1.0, num_steps=5)
    with pytest.raises(ValueError):
        dg.final_error(a, b)
    assert dg.final_error(a, b, check_start=False).shape == (B,)


def test_pixel_delta(x0):
    a = record(rotation_field, x0, solver="euler", num_steps=5)
    b = record(rotation_field, x0, solver="rk4", num_steps=5)
    d = dg.pixel_delta(a, b)
    assert d.shape == (B, 2)
    np.testing.assert_allclose(d, np.abs(a.final - b.final))


def test_stage_spread(x0):
    plain = record(rotation_field, x0, solver="heun", num_steps=6)
    assert dg.stage_spread(plain) is None
    staged = record(rotation_field, x0, solver="heun", num_steps=6, record_stages=True)
    spread = dg.stage_spread(staged)
    assert spread.shape == (6, B)
    assert np.all(spread > 0)
    flat = record(constant_field, x0, solver="rk4", num_steps=6, record_stages=True)
    np.testing.assert_allclose(dg.stage_spread(flat), 0.0, atol=1e-12)


def test_sensitivity(x0):
    tr = record(constant_field, x0, solver="heun", num_steps=8)
    sens = dg.sensitivity(constant_field, tr)
    assert sens.shape == (8, B)
    np.testing.assert_allclose(sens, 1.0, atol=1e-9)

    tr = record(contracting_field, x0, solver="euler", num_steps=8)
    sens = dg.sensitivity(contracting_field, tr)
    assert sens.shape == (8, B)
    assert np.all(sens < 1.0)
    # earlier perturbations are damped more because more contraction follows
    assert np.all(np.diff(sens, axis=0) > 0)
    # Euler on v = -x is linear, so the ratio is the product of (1 - h)
    np.testing.assert_allclose(sens[0], (1 - 1 / 8) ** 8, rtol=1e-9)

    sub = dg.sensitivity(contracting_field, tr, steps=[0, 7])
    np.testing.assert_allclose(sub, sens[[0, 7]])
    with pytest.raises(ValueError):
        dg.sensitivity(contracting_field, tr, steps=[8])


def test_summarize_is_json(x0):
    tr = record(rotation_field, x0, solver="heun", num_steps=7, record_stages=True)
    s = dg.summarize(tr)
    json.loads(json.dumps(s, allow_nan=False))
    n = tr.num_steps
    assert len(s["t"]) == n
    assert len(s["velocity_norm"]) == n
    assert len(s["endpoint_drift"]) == n
    assert len(s["stage_spread"]) == n
    assert len(s["step_cosine"]) == n - 1
    assert len(s["endpoint_change"]) == n - 1
    assert s["total_nfe"] == 14
    for key in ("straightness", "path_length", "commit_time"):
        assert isinstance(s[key], float)

    no_stages = dg.summarize(record(rotation_field, x0, num_steps=3))
    assert "stage_spread" not in no_stages


def test_report(x0):
    tr = record(rotation_field, x0, solver="heun", num_steps=50)
    ref = record(rotation_field, x0, solver="rk4", num_steps=200)
    text = dg.report(tr, reference=ref)
    assert isinstance(text, str) and text
    assert "heun" in text and "final error" in text
    assert len(text.splitlines()) <= 25
    short = dg.report(record(rotation_field, x0, num_steps=3))
    assert "final error" not in short
