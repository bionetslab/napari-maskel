"""Synthetic sample masks: branching tubes that maskel can skeletonize at once.

They are drawn here, not loaded, so they carry no licence and need no download.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _draw_tree(
    canvas: np.ndarray,
    start: np.ndarray,
    direction: np.ndarray,
    length: float,
    depth: int,
    rng: np.random.Generator,
) -> None:
    """Draw a branch from *start* and, *depth* times, two shorter, turned children at its end."""
    steps = max(int(length), 2)
    end = start + direction * length
    for t in np.linspace(0.0, 1.0, steps):
        point = np.round(start + (end - start) * t).astype(int)
        if np.all(point >= 0) and np.all(point < canvas.shape):
            canvas[tuple(point)] = True
    if depth == 0:
        return
    for sign in (-1, 1):
        child = _turn(direction, sign * rng.uniform(0.35, 0.7), rng)
        _draw_tree(canvas, end, child, length * rng.uniform(0.6, 0.8), depth - 1, rng)


def _turn(direction: np.ndarray, angle: float, rng: np.random.Generator) -> np.ndarray:
    """*direction* turned by *angle* (in 3D around a random axis perpendicular to it)."""
    if direction.size == 2:
        c, s = np.cos(angle), np.sin(angle)
        return np.array(
            [c * direction[0] - s * direction[1], s * direction[0] + c * direction[1]]
        )
    axis = np.cross(direction, rng.normal(size=3))
    axis /= np.linalg.norm(axis)
    return (
        direction * np.cos(angle)
        + np.cross(axis, direction) * np.sin(angle)
        + axis * np.dot(axis, direction) * (1 - np.cos(angle))
    )


def branching_tubes(
    shape: tuple[int, ...], roots: list[tuple], radius: int, depth: int, seed: int
) -> np.ndarray:
    """A labels image with one branching tube per root ``(start, direction, length)``."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, dtype=np.uint16)
    ball = ndi.generate_binary_structure(len(shape), 1)
    for label, (start, direction, length) in enumerate(roots, start=1):
        lines = np.zeros(shape, dtype=bool)
        direction = np.asarray(direction, dtype=float)
        _draw_tree(
            lines,
            np.asarray(start, float),
            direction / np.linalg.norm(direction),
            length,
            depth,
            rng,
        )
        tube = ndi.binary_dilation(lines, ball, iterations=radius)
        labels[tube & (labels == 0)] = label
    return labels


def make_sample_2d():
    """Two branching tubes in 2D, as napari sample data."""
    labels = branching_tubes(
        (256, 256),
        [((250, 70), (-1, 0.1), 70), ((250, 190), (-1, -0.15), 60)],
        radius=3,
        depth=3,
        seed=1,
    )
    return [(labels, {"name": "maskel sample 2D"}, "labels")]


def make_sample_3d():
    """Two branching tubes in 3D, as napari sample data."""
    labels = branching_tubes(
        (64, 128, 128),
        [((32, 124, 40), (0.1, -1, 0.1), 36), ((32, 124, 92), (-0.1, -1, -0.1), 32)],
        radius=2,
        depth=3,
        seed=2,
    )
    return [(labels, {"name": "maskel sample 3D"}, "labels")]
