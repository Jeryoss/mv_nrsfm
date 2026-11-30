"""2D pose normalisation.

The network expects each 2D observation to be centred on joint 0
and scaled so the mean joint-to-root distance is 1. This reproduces the exact
normalisation used during training (``utils/h36m.py::Normalization.normalize_2d``)
but in a clean, batched, ``(..., J, 2)`` form.
"""

from __future__ import annotations

import numpy as np

from .skeleton import ROOT_JOINT


def normalize_2d(
    points2d: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Root-centre and scale-normalise a batch of 2D poses.

    Args:
        points2d: Array of shape ``(..., J, 2)``.
        eps: Numerical floor for the scale divisor.

    Returns:
        ``(normalized, scale)`` where ``normalized`` has the same shape as the
        input and ``scale`` has shape ``(..., 1, 1)`` (the per-pose divisor, so
        callers can invert the normalisation if needed).
    """
    pts = np.asarray(points2d, dtype=np.float64)
    if pts.shape[-1] != 2:
        raise ValueError(f"expected last dim 2 (u, v), got shape {pts.shape}")

    root = pts[..., ROOT_JOINT : ROOT_JOINT + 1, :]
    centered = pts - root

    # Mean distance from the root over the non-root joints (matches training).
    non_root = np.delete(centered, ROOT_JOINT, axis=-2)
    dist = np.sqrt(np.sum(non_root**2, axis=-1))  # (..., J-1)
    scale = dist.mean(axis=-1, keepdims=True)[..., None]  # (..., 1, 1)
    scale = np.maximum(scale, eps)

    return centered / scale, scale


def denormalize_2d(
    norm2d: np.ndarray, scale: np.ndarray, root: np.ndarray
) -> np.ndarray:
    """Invert :func:`normalize_2d` given the stored ``scale`` and original root.

    Args:
        norm2d: Normalised poses, shape ``(..., J, 2)``.
        scale: Per-pose scale from :func:`normalize_2d`, shape ``(..., 1, 1)``.
        root: Original root joint coordinates, shape ``(..., 1, 2)``.
    """
    return np.asarray(norm2d) * np.asarray(scale) + np.asarray(root)
