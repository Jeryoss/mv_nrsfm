"""Evaluation metrics for single-view NRSfM reconstructions.

The network recovers structure only up to a global rotation, scale (and a
reflection — an inherent orthographic NRSfM ambiguity), so 3D error is reported
*after* a Procrustes alignment to the ground truth. This mirrors
``utils/reconstruction.py::calibrate_by_procrustes`` from the original repo.
"""

from __future__ import annotations

import numpy as np


def procrustes_align(
    pred: np.ndarray, gt: np.ndarray, allow_reflection: bool = True
) -> np.ndarray:
    """Align ``pred`` to ``gt`` by similarity (scale + rotation) Procrustes.

    Args:
        pred: Predicted 3D points, ``(J, 3)``.
        gt: Ground-truth 3D points, ``(J, 3)``.
        allow_reflection: If True (default, matching the original repo) the
            optimal orthogonal transform may include a reflection — appropriate
            given NRSfM's depth-flip ambiguity. If False a proper rotation is
            enforced (det = +1).

    Returns:
        The aligned prediction, ``(J, 3)``.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)

    scale = np.linalg.norm(gt) / (np.linalg.norm(pred) + 1e-12)
    p = pred * scale

    u, _, vh = np.linalg.svd(p.T.dot(gt))
    rot = u.dot(vh)
    if not allow_reflection and np.linalg.det(rot) < 0:
        vh[-1, :] *= -1
        rot = u.dot(vh)
    return p.dot(rot)


def p_mpjpe(pred: np.ndarray, gt: np.ndarray, allow_reflection: bool = True) -> float:
    """Procrustes-aligned mean per-joint position error (same units as ``gt``)."""
    aligned = procrustes_align(pred, gt, allow_reflection=allow_reflection)
    return float(np.linalg.norm(aligned - gt, axis=-1).mean())


def relative_error_3d(
    pred: np.ndarray, gt: np.ndarray, allow_reflection: bool = True
) -> float:
    """Procrustes-aligned relative 3D error ``||pred-gt|| / ||gt||`` (the repo's error_3d)."""
    aligned = procrustes_align(pred, gt, allow_reflection=allow_reflection)
    return float(np.linalg.norm(aligned - gt) / (np.linalg.norm(gt) + 1e-12))


def pck(
    pred: np.ndarray, gt: np.ndarray, threshold: float, allow_reflection: bool = True
) -> float:
    """Percentage of Correct Keypoints within ``threshold`` (same units as ``gt``)."""
    aligned = procrustes_align(pred, gt, allow_reflection=allow_reflection)
    d = np.linalg.norm(aligned - gt, axis=-1)
    return float((d <= threshold).mean())


def reprojection_error(
    shape: np.ndarray, camera: np.ndarray, points2d: np.ndarray
) -> float:
    """Relative reprojection error ``||shape@camera - points2d|| / ||points2d||``.

    ``shape`` is ``(J, 3)``, ``camera`` is ``(3, 2)``, ``points2d`` the normalised
    2D input ``(J, 2)``. Low values indicate the recovered shape/camera explain
    the observation — the only self-supervised signal available without 3D GT.
    """
    reproj = np.asarray(shape).dot(np.asarray(camera))
    pts = np.asarray(points2d)
    return float(np.linalg.norm(reproj - pts) / (np.linalg.norm(pts) + 1e-12))
