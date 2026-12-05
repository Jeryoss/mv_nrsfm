"""Skeleton definition and joint-order conversions.

Joint order is part of the checkpoint contract. The bundled model manifest
declares COCO17, whose joint 0 is the nose; H36M17 uses the pelvis at index 0.
Normalisation anchors joint 0, so these layouts must not be interchanged merely
because both contain 17 joints.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

# Canonical H36M 17-joint order (index -> name).
H36M_NAMES: tuple[str, ...] = (
    "Hip",  # 0  (root / pelvis — normalisation centres here)
    "RHip",  # 1
    "RKnee",  # 2
    "RFoot",  # 3  (right ankle)
    "LHip",  # 4
    "LKnee",  # 5
    "LFoot",  # 6  (left ankle)
    "Spine",  # 7
    "Thorax",  # 8  (neck base / between shoulders)
    "Neck/Nose",  # 9
    "Head",  # 10
    "LShoulder",  # 11
    "LElbow",  # 12
    "LWrist",  # 13
    "RShoulder",  # 14
    "RElbow",  # 15
    "RWrist",  # 16
)

# Bone connectivity for the H36M order above (parent, child). Used for drawing.
H36M_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),  # right leg
    (0, 4),
    (4, 5),
    (5, 6),  # left leg
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),  # spine -> head
    (8, 11),
    (11, 12),
    (12, 13),  # left arm
    (8, 14),
    (14, 15),
    (15, 16),  # right arm
)

ROOT_JOINT = 0
NUM_JOINTS = len(H36M_NAMES)

# COCO-17 keypoint order, as produced by torchvision Keypoint R-CNN / RTMPose.
COCO_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
_C = {name: i for i, name in enumerate(COCO_NAMES)}


def coco17_to_h36m(coco: np.ndarray) -> np.ndarray:
    """Convert COCO-17 keypoints to an approximate H36M-17 layout.

    COCO has no pelvis / spine / thorax / head-centre joints, so those four are
    synthesised from midpoints (the standard convention used by lifting works
    such as VideoPose3D):

        Hip    = mid(L_hip, R_hip)
        Thorax = mid(L_shoulder, R_shoulder)
        Spine  = mid(Hip, Thorax)
        Head   = mid(L_ear, R_ear)

    Args:
        coco: Array of shape ``(..., 17, C)`` with ``C >= 2``. The first two
            channels are the (x, y) pixel coordinates; an optional third channel
            is treated as a confidence/score and averaged for synthesised joints.

    Returns:
        Array of shape ``(..., 17, C)`` in H36M order.
    """
    coco = np.asarray(coco, dtype=np.float64)
    if coco.ndim < 2 or coco.shape[-2] != 17 or coco.shape[-1] < 2:
        raise ValueError(f"expected (..., 17, C>=2) COCO keypoints, got {coco.shape}")

    def g(name: str) -> np.ndarray:
        return coco[..., _C[name], :]

    hip = (g("left_hip") + g("right_hip")) / 2.0
    thorax = (g("left_shoulder") + g("right_shoulder")) / 2.0
    spine = (hip + thorax) / 2.0
    head = (g("left_ear") + g("right_ear")) / 2.0

    joints = [
        hip,  # 0  Hip
        g("right_hip"),  # 1  RHip
        g("right_knee"),  # 2  RKnee
        g("right_ankle"),  # 3  RFoot
        g("left_hip"),  # 4  LHip
        g("left_knee"),  # 5  LKnee
        g("left_ankle"),  # 6  LFoot
        spine,  # 7  Spine
        thorax,  # 8  Thorax
        g("nose"),  # 9  Neck/Nose
        head,  # 10 Head
        g("left_shoulder"),  # 11 LShoulder
        g("left_elbow"),  # 12 LElbow
        g("left_wrist"),  # 13 LWrist
        g("right_shoulder"),  # 14 RShoulder
        g("right_elbow"),  # 15 RElbow
        g("right_wrist"),  # 16 RWrist
    ]
    return np.stack(joints, axis=-2)


# Bone connectivity for the COCO-17 order (for drawing COCO-layout poses).
COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),  # nose -> eyes -> ears
    (1, 2),
    (3, 5),
    (4, 6),  # connect the face to the torso
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),  # shoulders + arms
    (5, 11),
    (6, 12),
    (11, 12),  # torso
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),  # legs
)
COCO_ROOT = 0  # nose (normalisation centres here for a COCO-trained model)

# The COCO overlay graph is not an anatomical bone graph: it joins ears to
# shoulders and links the eyes. 3D display instead adds a shoulder-midpoint
# neck, leaving the model's original 17 landmarks and all metrics unchanged.
COCO_DISPLAY_NAMES = COCO_NAMES + ("neck_display",)
COCO_DISPLAY_NECK = 17
COCO_3D_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (17, 0),
    (5, 17),
    (17, 6),
    *((a, b) for a, b in COCO_SKELETON if a >= 5 and b >= 5 and (a, b) != (5, 6)),
)


def coco_display_pose(points: np.ndarray, mask=None) -> tuple[np.ndarray, np.ndarray]:
    """Append a display-only shoulder midpoint; never use it as model input."""
    points = np.asarray(points)
    if points.ndim < 2 or points.shape[-2:] != (17, 3):
        raise ValueError(f"expected (..., 17, 3) COCO pose, got {points.shape}")
    valid = np.isfinite(points).all(-1)
    if mask is not None:
        valid &= np.broadcast_to(np.asarray(mask, bool), valid.shape)
    neck_valid = valid[..., 5] & valid[..., 6]
    neck = np.where(
        neck_valid[..., None], (points[..., 5, :] + points[..., 6, :]) / 2, 0
    )
    return (
        np.concatenate([points, neck[..., None, :]], axis=-2),
        np.concatenate([valid, neck_valid[..., None]], axis=-1),
    )


# Panoptic COCO19 starts with neck/nose/pelvis, not the COCO17 face order.
PANOPTIC_TO_COCO = [1, 15, 17, 16, 18, 3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14]
# H36M lacks measured COCO facial landmarks. These are legacy input proxies,
# not observations; callers must retain coco_observed_joints for display/losses.
H36M_TO_COCO = [9, 10, 10, 10, 10, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
_COCO_ORDERS = {
    "coco17": (17, list(range(17))),
    "coco_wholebody133": (133, list(range(17))),
    "panoptic19": (19, PANOPTIC_TO_COCO),
    "h36m17": (17, H36M_TO_COCO),
}


def to_coco(points: np.ndarray, layout: str) -> np.ndarray:
    """Select COCO17 coordinates or scores from an explicitly declared layout.

    Accepts (..., J, C), including C=1 confidence channels. H36M facial entries
    are finite input proxies only, not recovered eye/ear measurements.
    """
    if layout not in _COCO_ORDERS:
        raise ValueError(f"unsupported skeleton layout: {layout}")
    count, order = _COCO_ORDERS[layout]
    value = np.asarray(points)
    if value.ndim < 2 or value.shape[-2] != count or value.shape[-1] < 1:
        raise ValueError(f"expected (..., {count}, C>=1) {layout}, got {value.shape}")
    return value[..., order, :]


def coco_observed_joints(layout: str) -> np.ndarray:
    """Which COCO slots have corresponding source annotations (before confidence)."""
    if layout not in _COCO_ORDERS:
        raise ValueError(f"unsupported skeleton layout: {layout}")
    mask = np.ones(17, dtype=bool)
    if layout == "h36m17":
        mask[:5] = False
    return mask


# H36M-17 index aliases (for conversions).
_H = {n: i for i, n in enumerate(H36M_NAMES)}


def coco_from_h36m(points3d: np.ndarray) -> np.ndarray:
    """Convert H36M-17 **3D** joints to the COCO-17 layout.

    The body joints map directly; the 5 face joints (nose/eyes/ears), which H36M
    lacks, are synthesised from a head frame built off the body (up = Head-Neck,
    right = R-L shoulder, forward = up x right; scale = shoulder width). Approximate
    for visualization only. These are not measured facial landmarks and this is
    not an inverse of coco17_to_h36m. Use to_coco for the archive input convention.

    Args:
        points3d: ``(..., 17, 3)`` in H36M order.

    Returns:
        ``(..., 17, 3)`` in COCO order.
    """
    p = np.asarray(points3d, dtype=np.float64)
    if p.shape[-2:] != (17, 3):
        raise ValueError(f"expected (..., 17, 3) H36M, got {p.shape}")

    def j(name):
        return p[..., _H[name], :]

    def unit(v):
        return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

    up = unit(j("Head") - j("Neck/Nose"))
    right = unit(j("RShoulder") - j("LShoulder"))
    fwd = unit(np.cross(up, right))
    s = np.linalg.norm(j("LShoulder") - j("RShoulder"), axis=-1, keepdims=True)
    head = j("Head")
    coco = [
        head + fwd * 0.10 * s,  # 0 nose
        head + fwd * 0.07 * s - right * 0.06 * s + up * 0.04 * s,  # 1 left_eye
        head + fwd * 0.07 * s + right * 0.06 * s + up * 0.04 * s,  # 2 right_eye
        head - right * 0.10 * s + up * 0.02 * s,  # 3 left_ear
        head + right * 0.10 * s + up * 0.02 * s,  # 4 right_ear
        j("LShoulder"),
        j("RShoulder"),
        j("LElbow"),
        j("RElbow"),
        j("LWrist"),
        j("RWrist"),
        j("LHip"),
        j("RHip"),
        j("LKnee"),
        j("RKnee"),
        j("LFoot"),
        j("RFoot"),
    ]
    return np.stack(coco, axis=-2)


def skeleton_for(layout: str) -> tuple[tuple[int, int], ...]:
    """Bone connectivity for a layout name ('h36m'/'native' -> H36M, 'coco' -> COCO)."""
    if layout in {"coco", "coco17", "coco_wholebody133"}:
        return COCO_SKELETON
    if layout in {"h36m", "h36m17", "native"}:
        return H36M_SKELETON
    raise ValueError(f"unsupported skeleton layout: {layout}")


def select_joints(points: np.ndarray, order: Sequence[int]) -> np.ndarray:
    """Reorder/select joints along the second-to-last axis."""
    return np.asarray(points)[..., list(order), :]
