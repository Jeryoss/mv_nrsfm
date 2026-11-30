"""Portable, non-pickled keypoint archives and Human3.6M adapters."""

from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

COCO_EDGES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 5),
    (0, 6),
]
H36M_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
]
H36M_32_TO_17 = [0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 15, 17, 18, 19, 25, 26, 27]
# Human3.6M has no COCO eye/ear landmarks. These five head entries are only a
# diagnostic input approximation; quantitative comparisons use body joints.
H36M_TO_COCO = [9, 10, 10, 10, 10, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]


def to_coco(points, layout):
    value = np.asarray(points)
    if layout == "coco17":
        return value
    if layout == "h36m17":
        return value[..., H36M_TO_COCO, :]
    raise ValueError(f"unsupported skeleton layout: {layout}")


def load_archive(path):
    """Load the public interchange format without permitting Python objects."""
    if Path(path).stat().st_size > 1024 * 1024 * 1024:
        raise ValueError("keypoint archive exceeds 1 GiB")
    try:
        with ZipFile(path) as archive:
            if (
                sum(entry.file_size for entry in archive.infolist())
                > 1024 * 1024 * 1024
            ):
                raise ValueError("expanded keypoint archive exceeds 1 GiB")
    except BadZipFile as error:
        raise ValueError("invalid NPZ archive") from error
    with np.load(path, allow_pickle=False) as source:
        if "keypoints2d" not in source:
            raise ValueError("archive must contain keypoints2d")
        points = np.asarray(source["keypoints2d"], dtype=np.float32)
        if points.ndim == 3:
            points = points[:, None]
        if (
            points.ndim != 4
            or points.shape[-2:] != (17, 2)
            or not 1 <= points.shape[1] <= 8
            or not len(points)
        ):
            raise ValueError(
                "keypoints2d must be nonempty (T,V,17,2), with 1 to 8 views"
            )
        if points.size > 30_000_000:
            raise ValueError("too many keypoints")
        fps = float(source["fps"]) if "fps" in source else 30.0
        if not np.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("fps must be in (0,240]")
        layout = str(source["layout"]) if "layout" in source else "coco17"
        if layout not in {"coco17", "h36m17"}:
            raise ValueError("layout must be coco17 or h36m17")
        confidence = (
            np.asarray(source["confidence"], dtype=np.float32)
            if "confidence" in source
            else np.ones(points.shape[:-1], np.float32)
        )
        if confidence.shape != points.shape[:-1] or not np.isfinite(confidence).all():
            raise ValueError("confidence must match (T,V,17) and be finite")
        result = {
            "keypoints2d": points,
            "confidence": confidence,
            "fps": fps,
            "layout": layout,
        }
        if "reference3d" in source:
            reference = np.asarray(source["reference3d"], dtype=np.float32)
            if reference.shape != (len(points), 17, 3):
                raise ValueError("reference3d must match (T,17,3)")
            result["reference3d"] = reference
            result["reference_layout"] = (
                str(source["reference_layout"])
                if "reference_layout" in source
                else layout
            )
            result["reference_units"] = (
                str(source["reference_units"]) if "reference_units" in source else "m"
            )
            if result["reference_layout"] not in {"coco17", "h36m17"} or result[
                "reference_units"
            ] not in {"m", "mm"}:
                raise ValueError("invalid reference skeleton or units")
    return result


def convert_h36m_cdf(path, output, *, fps=50.0, camera=None):
    """Read an original D3 Positions CDF and explicitly project a test input.

    Camera JSON contains R (world-to-camera), C (world camera centre, mm), and
    K. No unpickling or inferred unit conversion is used.
    """
    import json
    from cdflib import CDF

    with CDF(str(path)) as source:
        poses = np.asarray(source.varget("Pose")).reshape(-1, 32, 3)[:, H36M_32_TO_17]
    if camera is None:
        raise ValueError("supply the recording camera JSON (R, C, K) for 2D projection")
    calibration = json.loads(Path(camera).read_text())
    R = np.asarray(calibration["R"], float).reshape(3, 3)
    C = np.asarray(calibration["C"], float).reshape(3)
    K = np.asarray(calibration["K"], float).reshape(3, 3)
    local = (poses - C) @ R.T
    if np.any(local[..., 2] <= 0):
        raise ValueError("camera convention puts joints behind the camera")
    projected = local @ K.T
    projected = projected[..., :2] / projected[..., 2:3]
    np.savez_compressed(
        output,
        keypoints2d=projected[:, None],
        reference3d=poses / 1000.0,
        fps=fps,
        layout="h36m17",
        reference_layout="h36m17",
        reference_units="m",
    )


def _body_similarity(prediction, reference):
    source = np.asarray(prediction, float)[5:17]
    target = np.asarray(reference, float)[5:17]
    source_mean, target_mean = source.mean(0), target.mean(0)
    a, b = source - source_mean, target - target_mean
    u, singular, vt = np.linalg.svd(a.T @ b)
    rotation = u @ vt
    scale = singular.sum() / max(float((a * a).sum()), 1e-12)
    return source_mean, target_mean, rotation, scale


def align_pose_to_reference(prediction, reference):
    """Fit all joints using the same body-only similarity as the error metric."""
    source_mean, target_mean, rotation, scale = _body_similarity(prediction, reference)
    return (
        (np.asarray(prediction) - source_mean) @ rotation * scale + target_mean
    ).astype(np.float32)


def aligned_body_error(prediction, reference):
    """Similarity alignment for evaluation only; returns aligned reference too."""
    source = np.asarray(prediction, float)[5:17]
    target = np.asarray(reference, float)[5:17]
    source_mean, target_mean, rotation, scale = _body_similarity(prediction, reference)
    transformed = (source - source_mean) @ rotation * scale + target_mean
    error = float(np.linalg.norm(transformed - target, axis=1).mean() * 1000)
    # Reference in the prediction's frame is only a comparison overlay.
    overlay = (np.asarray(reference) - target_mean) @ rotation.T / max(
        scale, 1e-12
    ) + source_mean
    return error, overlay.astype(np.float32)
