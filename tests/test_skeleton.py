import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nrsfm_pose.datasets import COCO_EDGES
from nrsfm_pose.skeleton import (
    COCO_NAMES,
    COCO_SKELETON,
    COCO_3D_SKELETON,
    coco17_to_h36m,
    coco_display_pose,
    coco_observed_joints,
    skeleton_for,
    to_coco,
)


def test_panoptic_face_and_body_indices_are_not_coco19_prefix():
    source = np.broadcast_to(np.arange(19)[None, :, None], (2, 19, 3))
    expected = [1, 15, 17, 16, 18, 3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14]
    converted = to_coco(source, "panoptic19")
    np.testing.assert_array_equal(converted[0, :, 0], expected)
    np.testing.assert_array_equal(converted[1, :, 2], expected)
    assert COCO_NAMES[:5] == ("nose", "left_eye", "right_eye", "left_ear", "right_ear")


def test_wholebody_uses_body_face_prefix_not_dense_face_landmarks():
    points = np.arange(133 * 2).reshape(133, 2)
    np.testing.assert_array_equal(to_coco(points, "coco_wholebody133"), points[:17])
    scores = np.arange(133)[:, None]
    np.testing.assert_array_equal(
        to_coco(scores, "coco_wholebody133")[:, 0], np.arange(17)
    )


def test_h36m_face_is_explicitly_a_proxy_not_a_measured_annotation():
    points = np.arange(17)[:, None]
    result = to_coco(points, "h36m17")[:, 0]
    np.testing.assert_array_equal(
        result, [9, 10, 10, 10, 10, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]
    )
    np.testing.assert_array_equal(
        coco_observed_joints("h36m17"), [False] * 5 + [True] * 12
    )
    assert coco_observed_joints("panoptic19").all()
    assert coco_observed_joints("coco_wholebody133").all()


def test_coco_to_h36m_does_not_swap_body_sides():
    source = np.broadcast_to(np.arange(17)[:, None], (17, 2))
    result = coco17_to_h36m(source)
    np.testing.assert_array_equal(
        result[[1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16], 0],
        [12, 14, 16, 11, 13, 15, 5, 7, 9, 6, 8, 10],
    )


@pytest.mark.parametrize(
    "points,layout",
    [
        (np.zeros((18, 2)), "coco17"),
        (np.zeros((134, 2)), "coco_wholebody133"),
        (np.zeros((17, 2)), "panoptic19"),
        (np.zeros(17), "h36m17"),
        (np.zeros((17, 2)), "openpose18"),
    ],
)
def test_undeclared_or_malformed_layout_is_rejected(points, layout):
    with pytest.raises(ValueError):
        to_coco(points, layout)


def test_drawing_graph_connects_every_face_joint_to_the_body():
    reached = {0}
    for _ in range(17):
        for a, b in COCO_SKELETON:
            if a in reached or b in reached:
                reached.update((a, b))
    assert reached == set(range(17))
    assert list(COCO_SKELETON) == COCO_EDGES
    assert skeleton_for("coco17") == COCO_SKELETON
    with pytest.raises(ValueError):
        skeleton_for("coc017")


def test_browser_and_python_draw_the_same_skeleton():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for the browser contract test")
    module = Path(__file__).parents[1] / "src/nrsfm_pose/studio/static/view-utils.mjs"
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            f'import {{ POSE_EDGES }} from "{module.as_uri()}"; console.log(JSON.stringify(POSE_EDGES));',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == [list(edge) for edge in COCO_SKELETON]


def test_3d_head_uses_a_neck_stem_not_ear_shoulder_or_eye_crossbars():
    edges = {frozenset(edge) for edge in COCO_3D_SKELETON}
    assert not edges & {
        frozenset(edge) for edge in [(1, 2), (3, 5), (4, 6), (0, 5), (0, 6)]
    }
    assert {
        frozenset(edge)
        for edge in [(17, 0), (5, 17), (17, 6), (0, 1), (0, 2), (1, 3), (2, 4)]
    } <= edges
    original_body = {
        edge for edge in COCO_SKELETON if min(edge) >= 5 and edge != (5, 6)
    }
    assert original_body == {
        edge for edge in COCO_3D_SKELETON if min(edge) >= 5 and 17 not in edge
    }


def test_display_neck_is_derived_without_changing_original_model_landmarks():
    original = np.arange(2 * 17 * 3, dtype=float).reshape(2, 17, 3)
    before = original.copy()
    display, mask = coco_display_pose(original)
    assert display.shape == (2, 18, 3)
    np.testing.assert_array_equal(original, before)
    np.testing.assert_array_equal(display[:, :17], original)
    np.testing.assert_array_equal(display[:, 17], original[:, [5, 6]].mean(1))
    assert mask.all()


def test_display_neck_requires_both_shoulders_but_not_measured_face():
    points = np.ones((17, 3))
    mask = np.array([False] * 5 + [True] * 12)
    _, valid = coco_display_pose(points, mask)
    assert valid[17]
    mask[5] = False
    display, valid = coco_display_pose(points, mask)
    assert not valid[17]
    assert np.isfinite(display).all()
    points[6] = np.nan
    _, valid = coco_display_pose(points)
    assert not valid[17]


def test_browser_and_python_use_the_same_display_geometry():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for the browser contract test")
    module = (
        Path(__file__).parents[1] / "src/nrsfm_pose/studio/static/pose-skeleton.mjs"
    )
    points = np.arange(51, dtype=float).reshape(17, 3)
    mask = [False] * 5 + [True] * 12
    script = (
        f'import {{ POSE_3D_EDGES, cocoDisplayPose }} from "{module.as_uri()}";'
        f"console.log(JSON.stringify({{edges:POSE_3D_EDGES,...cocoDisplayPose({json.dumps(points.tolist())},{json.dumps(mask)})}}));"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = json.loads(result.stdout)
    expected_points, expected_mask = coco_display_pose(points, mask)
    assert actual["edges"] == [list(edge) for edge in COCO_3D_SKELETON]
    np.testing.assert_array_equal(actual["points"], expected_points)
    np.testing.assert_array_equal(actual["mask"], expected_mask)
