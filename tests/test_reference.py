import numpy as np
import pytest

from nrsfm_pose.datasets import align_pose_to_reference, aligned_body_error
from nrsfm_pose.studio.reference import reference_scene


@pytest.mark.parametrize("up_axis", ["+x", "-x", "+y", "-y", "+z", "-z"])
def test_reference_scene_is_upright_with_one_stable_floor(up_axis):
    points = np.zeros((3, 17, 3))
    axis = "xyz".index(up_axis[1])
    sign = -1 if up_axis[0] == "-" else 1
    points[:, [5, 6], axis] = sign * 1.6
    points[:, [11, 12], axis] = sign
    points[:, [15, 16], axis] = sign * 0.1
    horizontal = (axis + 1) % 3
    points[1:, :, horizontal] = 0.2
    before = points.copy()
    scene = reference_scene(points, up_axis)
    automatic = reference_scene(points)
    assert scene["floor"] == 0
    assert scene["floor_source"] == "reference ankles"
    assert scene["up_source"] == "metadata"
    assert automatic["up_source"] == "estimated"
    assert automatic["up_axis"] == up_axis
    assert np.allclose(scene["points"][:, [15, 16], 1], 0)
    assert np.allclose(scene["points"][:, [5, 6], 1], 1.5)
    assert np.isclose(
        np.linalg.norm(scene["points"][1, 11] - scene["points"][0, 11]), 0.2
    )
    assert np.array_equal(points, before)


def test_reference_scene_handles_missing_and_degenerate_reference():
    assert reference_scene(np.full((2, 17, 3), np.nan)) is None
    assert reference_scene(np.zeros((2, 17, 3))) is None
    with pytest.raises(ValueError, match="reference_up"):
        reference_scene(np.ones((2, 17, 3)), "north")


def test_display_alignment_preserves_shape_and_uses_body_only_similarity():
    rng = np.random.default_rng(2)
    prediction = rng.normal(size=(17, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    reference = prediction @ rotation * 0.6 + [2, 3, 4]
    reference[:5] += 0.2
    before = prediction.copy()
    aligned = align_pose_to_reference(prediction, reference)
    assert np.allclose(aligned[5:], reference[5:])
    assert np.allclose(aligned[:5], reference[:5] - 0.2)
    assert np.array_equal(prediction, before)
    assert aligned_body_error(prediction, reference)[0] < 1e-6


def test_missing_face_keeps_body_comparison_and_produces_finite_json():
    import json
    from types import SimpleNamespace

    from nrsfm_pose.studio.inference import pose_fields

    shape = np.random.default_rng(42).normal(size=(17, 3))
    reference = shape * 0.6 + [2, 3, 4]
    reference[:5] = np.nan
    scene = reference_scene(reference[None], "+y")
    assert scene is not None
    result = SimpleNamespace(shape3d=shape, cameras=np.eye(3)[:, :2])
    archive = {
        "fps": 10,
        "reference3d": reference[None],
        "reference_layout": "coco17",
        "reference_units": "m",
    }
    fields = pose_fields(result, 0, archive, scene)
    assert fields["error_mm"] < 1e-5
    assert fields["reference_mask"] == [False] * 5 + [True] * 12
    assert fields["reference_space"]["reference_mask"] == fields["reference_mask"]
    assert np.isfinite(fields["reference_space"]["pose"]).all()
    json.dumps(fields, allow_nan=False)


def test_h36m_reference_does_not_display_synthetic_eyes_and_ears():
    from types import SimpleNamespace

    from nrsfm_pose.studio.inference import pose_fields

    shape = np.random.default_rng(3).normal(size=(17, 3))
    result = SimpleNamespace(shape3d=shape, cameras=np.eye(3)[:, :2])
    archive = {
        "fps": 10,
        "reference3d": shape[None],
        "reference_layout": "h36m17",
        "reference_units": "m",
    }
    fields = pose_fields(result, 0, archive, None)
    assert fields["reference_mask"] == [False] * 5 + [True] * 12
    assert np.array_equal(np.array(fields["reference"])[:5], np.zeros((5, 3)))
