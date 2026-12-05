"""Reference-only display coordinates, never inputs to reconstruction."""

import numpy as np


def reference_scene(points, up_axis=None):
    """Use one upright frame and ankle-derived floor for the whole recording.

    If axis metadata is absent, estimate its signed dominant axis from the torso.
    This is a visualization convention, not room calibration or floor sensing.
    """
    points = np.asarray(points, dtype=float)
    usable = points[np.isfinite(points[:, 5:17]).all(axis=(1, 2))]
    if not len(usable):
        return None
    inferred = up_axis is None
    if inferred:
        torso = (usable[:, 5] + usable[:, 6] - usable[:, 11] - usable[:, 12]) / 2
        direction = np.median(torso, axis=0)
        if np.linalg.norm(direction) < 1e-8:
            return None
        axis = int(np.argmax(np.abs(direction)))
        up_axis = ("-" if direction[axis] < 0 else "+") + "xyz"[axis]
    if up_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError("reference_up must be a signed axis such as +y or -z")
    up = np.zeros(3)
    up["xyz".index(up_axis[1])] = -1 if up_axis[0] == "-" else 1
    right = np.array([1, 0, 0]) if not up[0] else np.array([0, 0, 1])
    basis = np.stack([right, up, np.cross(right, up)], axis=1)
    upright = points @ basis
    valid = upright[np.isfinite(upright[:, 5:17]).all(axis=(1, 2))]
    origin = (valid[0, 11] + valid[0, 12]) / 2
    origin[1] = valid[:, [15, 16], 1].min()
    return {
        "points": (upright - origin).astype(np.float32),
        "floor": 0.0,
        "floor_source": "reference ankles",
        "up_axis": up_axis,
        "up_source": "estimated" if inferred else "metadata",
    }
