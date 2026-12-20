"""Exact flow matching velocity for a Gaussian mixture target.

With noise x0 ~ N(0, I) and data x1 drawn from a mixture of isotropic
Gaussians N(mu_k, s_k^2 I) with weights pi_k, the linear path
x_t = (1 - t) x0 + t x1 has the marginal

    p_t(x) = sum_k pi_k N(x; t mu_k, sigma_k(t)^2 I),
    sigma_k(t)^2 = (1 - t)^2 + t^2 s_k^2.

Inside component k, x1 - x0 and x_t are jointly Gaussian with cross
covariance (t s_k^2 - (1 - t)) I, so the conditional mean of the target
velocity is

    E[x1 - x0 | x_t = x, k] = mu_k + (t s_k^2 - (1 - t)) (x - t mu_k) / sigma_k(t)^2.

The marginal velocity is the posterior weighted sum of these terms, with the
posterior w_k(x, t) computed in log space. Everything here is closed form,
so the field needs no training and is exact for every t in [0, 1].
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["GaussianMixtureFlow"]


def _out_dtype(x: np.ndarray) -> np.dtype:
    """Floating inputs keep their dtype, anything else comes back as float64."""
    return x.dtype if np.issubdtype(x.dtype, np.floating) else np.dtype(np.float64)


class GaussianMixtureFlow:
    """Exact marginal velocity of the linear path from N(0, I) to a Gaussian mixture.

    Args:
        means: component means of shape (K, *D).
        stds: isotropic standard deviation of each component, a scalar or
            an array of shape (K,). Must be positive.
        weights: mixture weights of shape (K,). Uniform when omitted.
            They are normalised to sum to one.
    """

    def __init__(
        self,
        means: np.ndarray,
        stds: float | np.ndarray,
        weights: np.ndarray | None = None,
    ) -> None:
        means = np.asarray(means, dtype=np.float64)
        if means.ndim < 2:
            raise ValueError("means must have shape (K, *D)")
        self.num_components = int(means.shape[0])
        self.sample_shape: tuple[int, ...] = tuple(int(n) for n in means.shape[1:])
        self.dim = int(np.prod(self.sample_shape))
        self.means = means.reshape(self.num_components, self.dim)

        stds_arr = np.broadcast_to(
            np.asarray(stds, dtype=np.float64), (self.num_components,)
        )
        if np.any(stds_arr <= 0):
            raise ValueError("stds must be positive")
        self.stds = np.array(stds_arr)

        if weights is None:
            w = np.full(self.num_components, 1.0 / self.num_components)
        else:
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w.shape != (self.num_components,) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("weights must be non-negative with shape (K,)")
            w = w / w.sum()
        self.weights = w
        with np.errstate(divide="ignore"):
            self._log_weights = np.log(w)
        self._mean_sq = np.einsum("kd,kd->k", self.means, self.means)

    # Core ------------------------------------------------------------------

    def _flatten(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.shape[1:] != self.sample_shape:
            raise ValueError(
                f"x must have shape (batch, *{self.sample_shape}), got {x.shape}"
            )
        return x.reshape(x.shape[0], self.dim).astype(np.float64, copy=False)

    def _terms(self, xf: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the posterior (B, K) and the per-component coefficient c_k (K,)."""
        s2 = self.stds**2
        var = (1.0 - t) ** 2 + t**2 * s2
        # Squared distance ||x - t mu_k||^2 through the expanded form, which
        # needs one matrix product and stays accurate in float64.
        x_sq = np.einsum("bd,bd->b", xf, xf)
        dist2 = (
            x_sq[:, None]
            - 2.0 * t * (xf @ self.means.T)
            + t**2 * self._mean_sq[None, :]
        )
        np.maximum(dist2, 0.0, out=dist2)
        logits = (
            self._log_weights[None, :]
            - 0.5 * self.dim * np.log(var)[None, :]
            - 0.5 * dist2 / var[None, :]
        )
        logits -= logits.max(axis=1, keepdims=True)
        post = np.exp(logits)
        post /= post.sum(axis=1, keepdims=True)
        coef = (t * s2 - (1.0 - t)) / var
        return post, coef

    def posterior(self, x: np.ndarray, t: float) -> np.ndarray:
        """Posterior probability of each component given x_t = x, shape (B, K)."""
        post, _ = self._terms(self._flatten(x), float(t))
        return post

    def _velocity_flat(self, xf: np.ndarray, t: float) -> np.ndarray:
        post, coef = self._terms(xf, t)
        wc = post * coef[None, :]
        return (
            post @ self.means
            + wc.sum(axis=1, keepdims=True) * xf
            - t * (wc @ self.means)
        )

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact marginal velocity E[x1 - x0 | x_t = x], same shape and dtype as x."""
        x = np.asarray(x)
        v = self._velocity_flat(self._flatten(x), float(t))
        return v.reshape(x.shape).astype(_out_dtype(x), copy=False)

    def x1_hat(self, x: np.ndarray, t: float) -> np.ndarray:
        """Posterior mean E[x1 | x_t = x] = x + (1 - t) v(x, t), same shape and dtype as x."""
        x = np.asarray(x)
        t = float(t)
        xf = self._flatten(x)
        out = xf + (1.0 - t) * self._velocity_flat(xf, t)
        return out.reshape(x.shape).astype(_out_dtype(x), copy=False)

    # Sampling --------------------------------------------------------------

    def sample_data(self, n: int, seed: int | None = None) -> np.ndarray:
        """Draw n samples from the target mixture, float64 of shape (n, *D)."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.num_components, size=n, p=self.weights)
        eps = rng.standard_normal((n, self.dim))
        out = self.means[idx] + self.stds[idx, None] * eps
        return out.reshape((n, *self.sample_shape))

    def sample_noise(self, n: int, seed: int | None = None) -> np.ndarray:
        """Draw n samples of N(0, I), float64 of shape (n, *D)."""
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, *self.sample_shape))

    # Reference statistics ----------------------------------------------------

    def data_mean(self) -> np.ndarray:
        """Exact mean of the target, shape D."""
        return (self.weights @ self.means).reshape(self.sample_shape)

    def data_cov(self) -> np.ndarray:
        """Exact covariance of the flattened target, shape (d, d)."""
        mean = self.weights @ self.means
        centred = self.means - mean
        cov = (centred * self.weights[:, None]).T @ centred
        cov += np.eye(self.dim) * float(self.weights @ self.stds**2)
        return cov

    def __repr__(self) -> str:
        return (
            f"GaussianMixtureFlow(K={self.num_components}, "
            f"sample_shape={self.sample_shape})"
        )

    def describe(self) -> dict[str, Any]:
        return {
            "num_components": self.num_components,
            "sample_shape": list(self.sample_shape),
            "std_min": float(self.stds.min()),
            "std_max": float(self.stds.max()),
        }
