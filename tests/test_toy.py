from __future__ import annotations

import numpy as np
import pytest

import flowscope
from flowscope.toy import GaussianMixtureFlow, ToyModel, get_model, list_models


def _gaussian_conditional_velocity(x, t, mu, s):
    """E[x1 - x0 | x_t = x] for one Gaussian, by explicit joint-Gaussian conditioning."""
    d = mu.shape[0]
    eye = np.eye(d)
    # Joint of (u, x_t) with u = x1 - x0 and x_t = (1 - t) x0 + t x1.
    cov_x0, cov_x1 = eye, s**2 * eye
    cov_u_xt = -(1 - t) * cov_x0 + t * cov_x1
    cov_xt = (1 - t) ** 2 * cov_x0 + t**2 * cov_x1
    gain = cov_u_xt @ np.linalg.inv(cov_xt)
    return mu + (x - t * mu) @ gain.T


@pytest.mark.parametrize("t", [0.0, 0.1, 0.5, 0.9, 0.999, 1.0])
def test_single_component_matches_closed_form(t):
    rng = np.random.default_rng(0)
    mu = np.array([1.5, -0.7, 0.3])
    s = 0.4
    flow = GaussianMixtureFlow(mu[None], s)
    x = rng.standard_normal((5, 3)) * 2
    expected = _gaussian_conditional_velocity(x, t, mu, s)
    np.testing.assert_allclose(flow.velocity(x, t), expected, rtol=1e-10, atol=1e-10)


def test_velocity_at_t0_is_mean_minus_x():
    rng = np.random.default_rng(1)
    means = rng.standard_normal((6, 2)) * 3
    weights = rng.uniform(0.1, 1.0, 6)
    flow = GaussianMixtureFlow(means, rng.uniform(0.1, 0.5, 6), weights)
    x = rng.standard_normal((10, 2)) * 4
    expected = (weights / weights.sum()) @ means - x
    np.testing.assert_allclose(flow.velocity(x, 0.0), expected, atol=1e-12)


def test_velocity_at_t1_is_finite_and_keeps_dtype():
    flow = get_model("gmm:glyphs").flow
    x = np.random.default_rng(2).standard_normal((4, 16, 16)).astype(np.float32) * 3
    for t in (0.0, 1.0):
        v = flow.velocity(x, t)
        assert v.dtype == np.float32 and v.shape == x.shape
        assert np.all(np.isfinite(v))
    # At t = 1 the state is the data point itself, so E[x1 - x0 | x1] = x1.
    np.testing.assert_allclose(flow.velocity(x, 1.0), x, rtol=1e-5, atol=1e-5)


def test_x1_hat_near_t1_snaps_to_nearest_mean():
    flow = get_model("gmm:eight_gaussians").flow
    t = 0.995
    rng = np.random.default_rng(3)
    k = np.arange(8)
    x = t * flow.means[k] + 0.02 * rng.standard_normal((8, 2))
    post = flow.posterior(x, t)
    np.testing.assert_array_equal(post.argmax(axis=1), k)
    assert np.all(post.max(axis=1) > 0.999)
    x1 = flow.x1_hat(x, t)
    np.testing.assert_allclose(flow.x1_hat(x, t), x + (1 - t) * flow.velocity(x, t))
    assert np.all(np.linalg.norm(x1 - flow.means[k], axis=1) < 0.1)


def test_rk4_samples_match_data_statistics():
    model = get_model("gmm:eight_gaussians")
    x0 = model.sample_noise(2000, seed=4).astype(np.float64)
    trace = flowscope.record(model.velocity, x0, solver="rk4", num_steps=100)
    final = trace.xs[-1]
    data = model.sample_data(20000, seed=5)
    np.testing.assert_allclose(final.mean(0), data.mean(0), atol=0.2)
    np.testing.assert_allclose(np.cov(final.T), np.cov(data.T), rtol=0.1, atol=0.2)
    nearest = np.linalg.norm(final[:, None] - model.flow.means[None], axis=-1).min(1)
    assert nearest.max() < 5 * 0.15


@pytest.mark.parametrize("dim", [1, 2])
def test_velocity_matches_monte_carlo_conditional_mean(dim):
    rng = np.random.default_rng(6)
    means = rng.uniform(-2.5, 2.5, (3, dim))
    stds = np.array([0.3, 0.5, 0.4])
    weights = np.array([0.5, 0.3, 0.2])
    flow = GaussianMixtureFlow(means, stds, weights)
    t = 0.55
    x = np.full((1, dim), 0.4)
    # Sample x1 from the target and weight it by p(x_t = x | x1). Given x1
    # and x_t, x0 is determined, so the weighted average of x1 - x0 is the
    # conditional mean of the target velocity.
    x1 = flow.sample_data(400_000, seed=7)
    logw = -0.5 * np.sum((x - t * x1) ** 2, axis=1) / (1 - t) ** 2
    w = np.exp(logw - logw.max())
    x0 = (x - t * x1) / (1 - t)
    mc = (w[:, None] * (x1 - x0)).sum(0) / w.sum()
    np.testing.assert_allclose(flow.velocity(x, t)[0], mc, atol=0.05)


@pytest.mark.parametrize("name", list_models())
def test_registry_models_build_and_behave(name):
    model = get_model(name)
    assert isinstance(model, ToyModel)
    assert get_model(name) is model
    meta = model.meta
    assert meta["model"] == name and meta["data_kind"] in ("points", "image")
    meta["model"] = "changed"
    assert model.meta["model"] == name

    a = model.sample_noise(4, seed=11)
    b = model.sample_noise(4, seed=11)
    assert a.dtype == np.float32 and a.shape == (4, *model.sample_shape)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, model.sample_noise(4, seed=12))

    data = model.sample_data(3, seed=0)
    assert data.shape == (3, *model.sample_shape)

    v = model.velocity(a, 0.3)
    assert v.shape == a.shape and v.dtype == np.float32 and np.all(np.isfinite(v))

    if meta["data_kind"] == "image":
        assert meta["value_range"] == [-1.0, 1.0]
        img = model.decode(data)
        assert img.dtype == np.uint8
        if meta["layout"] == "HW":
            assert img.shape == (3, *model.sample_shape)
        else:
            c, h, w = model.sample_shape
            assert meta["layout"] == "CHW" and img.shape == (3, h, w, c)
        single = model.decode(data[0])
        np.testing.assert_array_equal(single, img[0])
    else:
        assert model.sample_shape == (2,)
        np.testing.assert_array_equal(model.decode(data), data)


def test_glyph_images_use_full_range():
    model = get_model("gmm:glyphs")
    means = model.flow.means
    assert model.flow.num_components <= 200
    assert means.min() == pytest.approx(-1.0) and means.max() == pytest.approx(1.0)
    img = model.decode(means.reshape(-1, 16, 16)[:1])
    assert img.min() == 0 and img.max() == 255
    assert get_model("gmm:glyphs_rgb").flow.num_components <= 200


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="gmm:eight_gaussians"):
        get_model("gmm:nope")
