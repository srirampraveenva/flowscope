"""Toy targets built from Gaussian mixtures, wrapped as ready-to-sample models.

Every model here has an exact velocity field, so it can be sampled and
inspected without training anything. 2-D point targets use the shape (2,).
Glyph targets are small images with values in [-1, 1], where -1 is the
background and +1 is a full stroke.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .gmm import GaussianMixtureFlow

__all__ = [
    "ToyModel",
    "BUILDERS",
    "eight_gaussians",
    "two_moons",
    "checkerboard",
    "spiral",
    "glyph_templates",
    "glyphs",
    "glyphs_rgb",
]


@dataclass(frozen=True)
class ToyModel:
    """A named toy model with an exact velocity field.

    Attributes:
        name: registry name, for example "gmm:eight_gaussians".
        flow: the underlying GaussianMixtureFlow.
        sample_shape: per-sample shape D.
        base_meta: metadata for traces. Read it through the meta property,
            which returns a fresh copy that callers may change.
    """

    name: str
    flow: GaussianMixtureFlow
    sample_shape: tuple[int, ...]
    base_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def meta(self) -> dict[str, Any]:
        return copy.deepcopy(self.base_meta)

    @property
    def data_kind(self) -> str:
        return str(self.base_meta["data_kind"])

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact velocity, same shape and dtype as x."""
        return self.flow.velocity(x, t)

    def x1_hat(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact posterior mean of the data endpoint, E[x1 | x_t = x]."""
        return self.flow.x1_hat(x, t)

    def sample_noise(self, batch_size: int, seed: int) -> np.ndarray:
        """Starting noise of shape (batch_size, *D) as float32, fixed by seed."""
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch_size, *self.sample_shape), dtype=np.float32)

    def sample_data(self, n: int, seed: int) -> np.ndarray:
        """Exact samples from the target of shape (n, *D) as float64."""
        return self.flow.sample_data(n, seed)

    def decode(self, x: np.ndarray) -> np.ndarray:
        """Turn states into something displayable.

        Images are mapped from value_range to 0..255 and returned as uint8,
        in HW layout for single-channel models and HWC for colour models.
        A leading batch axis is kept. Points are returned unchanged.
        """
        x = np.asarray(x)
        if self.data_kind != "image":
            return x
        lo, hi = self.base_meta.get("value_range", [-1.0, 1.0])
        img = (x.astype(np.float64) - lo) / (hi - lo)
        img = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        if self.base_meta.get("layout") == "CHW":
            img = np.moveaxis(img, -3, -1)
        return img


def _points_model(name: str, flow: GaussianMixtureFlow) -> ToyModel:
    return ToyModel(
        name=name,
        flow=flow,
        sample_shape=flow.sample_shape,
        base_meta={"model": name, "data_kind": "points"},
    )


def _image_model(name: str, flow: GaussianMixtureFlow, layout: str) -> ToyModel:
    return ToyModel(
        name=name,
        flow=flow,
        sample_shape=flow.sample_shape,
        base_meta={
            "model": name,
            "data_kind": "image",
            "layout": layout,
            "value_range": [-1.0, 1.0],
        },
    )


# 2-D point targets -----------------------------------------------------------


def eight_gaussians() -> ToyModel:
    """Eight components evenly spaced on a circle of radius 3."""
    angles = 2.0 * np.pi * np.arange(8) / 8
    means = 3.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return _points_model("gmm:eight_gaussians", GaussianMixtureFlow(means, 0.15))


def two_moons(per_moon: int = 20) -> ToyModel:
    """Two interleaved half circles, each covered by per_moon small components."""
    theta = np.linspace(0.0, np.pi, per_moon)
    upper = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    lower = np.stack([1.0 - np.cos(theta), 0.5 - np.sin(theta)], axis=1)
    pts = np.concatenate([upper, lower])
    # The raw moons span x in [-1, 2] and y in [-0.5, 1]. Centre and scale
    # them so x spans [-3, 3].
    pts = (pts - np.array([0.5, 0.25])) * 2.0
    return _points_model("gmm:two_moons", GaussianMixtureFlow(pts, 0.15))


def checkerboard() -> ToyModel:
    """The eight dark squares of a 4x4 board over [-3, 3]^2.

    Each square of side 1.5 is filled by a 2x2 grid of components, which
    reads as a filled square at this scale.
    """
    centres = -2.25 + 1.5 * np.arange(4)
    offsets = np.array([-0.375, 0.375])
    means = []
    for i, cx in enumerate(centres):
        for j, cy in enumerate(centres):
            if (i + j) % 2 == 0:
                for ox in offsets:
                    for oy in offsets:
                        means.append([cx + ox, cy + oy])
    return _points_model("gmm:checkerboard", GaussianMixtureFlow(np.array(means), 0.22))


def spiral(per_arm: int = 45) -> ToyModel:
    """Two interleaved arms of an Archimedean spiral reaching radius 3.

    Components sit at equal arc length along each arm so the density looks
    even along the curve.
    """
    theta_lo, theta_hi = 0.5 * np.pi, 3.5 * np.pi
    b = 3.0 / theta_hi
    # For r = b theta the arc length from 0 is close to b theta^2 / 2, so
    # equal spacing in theta^2 gives near equal spacing along the arm.
    theta = np.sqrt(np.linspace(theta_lo**2, theta_hi**2, per_arm))
    r = b * theta
    arm = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    means = np.concatenate([arm, -arm])
    return _points_model("gmm:spiral", GaussianMixtureFlow(means, 0.14))


# Glyph images ------------------------------------------------------------------

_SIZE = 16


def _box(px: np.ndarray, py: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """Signed distance to an axis-aligned box with half sizes hx and hy."""
    qx = np.abs(px) - hx
    qy = np.abs(py) - hy
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside


def _glyph_sdfs() -> dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Signed distance functions in pixel units, centred on the origin."""
    s45 = np.sqrt(0.5)

    def triangle(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        # Apex at (0, -5.5) and base corners at (+-5.5, 4.5). The image y axis
        # points down, so the apex is at the top. Each edge term is an exact
        # half-plane distance, and their maximum is exact near the edges.
        apex_y, base_y, half_w = -5.5, 4.5, 5.5
        nx, ny = base_y - apex_y, -half_w
        norm = np.hypot(nx, ny)
        d_left = (-nx * px + ny * (py - apex_y)) / norm
        d_right = (nx * px + ny * (py - apex_y)) / norm
        d_base = py - base_y
        return np.maximum(np.maximum(d_left, d_right), d_base)

    def plus(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return np.minimum(_box(px, py, 1.1, 5.5), _box(px, py, 5.5, 1.1))

    def cross(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        u = s45 * (px + py)
        w = s45 * (px - py)
        return np.minimum(_box(u, w, 1.1, 6.5), _box(u, w, 6.5, 1.1))

    def hbars(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return np.minimum.reduce(
            [_box(px, py - dy, 5.5, 0.9) for dy in (-4.0, 0.0, 4.0)]
        )

    def vbars(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return hbars(py, px)

    return {
        "circle": lambda px, py: np.hypot(px, py) - 5.0,
        "ring": lambda px, py: np.abs(np.hypot(px, py) - 5.0) - 1.0,
        "square": lambda px, py: np.abs(_box(px, py, 5.0, 5.0)) - 0.9,
        "filled_square": lambda px, py: _box(px, py, 4.5, 4.5),
        "triangle": triangle,
        "plus": plus,
        "x": cross,
        "diamond": lambda px, py: (np.abs(px) + np.abs(py) - 6.0) * s45,
        "hbars": hbars,
        "vbars": vbars,
    }


GLYPH_NAMES: tuple[str, ...] = tuple(_glyph_sdfs())


def glyph_templates(
    shifts: tuple[tuple[int, int], ...] = ((0, 0),),
) -> tuple[np.ndarray, list[str]]:
    """Render every glyph at every shift as stroke coverage in [0, 1].

    Returns an array of shape (len(GLYPH_NAMES) * len(shifts), 16, 16) and
    the matching labels "<glyph>@<dx>,<dy>". Coverage comes from the signed
    distance clipped to one pixel, which gives antialiased edges.
    """
    coords = np.arange(_SIZE) + 0.5
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    out, labels = [], []
    for name, sdf in _glyph_sdfs().items():
        for dx, dy in shifts:
            d = sdf(gx - (_SIZE / 2 + dx), gy - (_SIZE / 2 + dy))
            out.append(np.clip(0.5 - d, 0.0, 1.0))
            labels.append(f"{name}@{dx},{dy}")
    return np.stack(out), labels


_GRAY_SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
_RGB_SHIFTS = ((0, 0), (1, 0), (0, 1))
GLYPH_COLORS: dict[str, tuple[float, float, float]] = {
    "red": (1.0, 0.25, 0.2),
    "green": (0.3, 0.9, 0.35),
    "blue": (0.3, 0.5, 1.0),
    "yellow": (1.0, 0.85, 0.2),
}


def glyphs() -> ToyModel:
    """Ten 16x16 single-channel glyphs, each with five 1-pixel shifted modes."""
    cover, _ = glyph_templates(_GRAY_SHIFTS)
    means = 2.0 * cover - 1.0
    return _image_model("gmm:glyphs", GaussianMixtureFlow(means, 0.05), "HW")


def glyphs_rgb() -> ToyModel:
    """The ten glyphs in four stroke colours, 3x16x16, with three shifts each.

    Shape and colour are separate factors of the mixture.
    """
    cover, _ = glyph_templates(_RGB_SHIFTS)
    colors = np.array(list(GLYPH_COLORS.values()))
    # (G, 16, 16) x (C, 3) -> (G * C, 3, 16, 16), colour varying fastest.
    rgb = cover[:, None, None, :, :] * colors[None, :, :, None, None]
    means = 2.0 * rgb.reshape(-1, 3, _SIZE, _SIZE) - 1.0
    return _image_model("gmm:glyphs_rgb", GaussianMixtureFlow(means, 0.05), "CHW")


BUILDERS: dict[str, Callable[[], ToyModel]] = {
    "gmm:eight_gaussians": eight_gaussians,
    "gmm:two_moons": two_moons,
    "gmm:checkerboard": checkerboard,
    "gmm:spiral": spiral,
    "gmm:glyphs": glyphs,
    "gmm:glyphs_rgb": glyphs_rgb,
}
