import numpy as np
import pytest

from nrsfm_pose import NRSfMNet
from nrsfm_pose.datasets import aligned_body_error, load_archive, to_coco
from nrsfm_pose.training import train


def test_human36m_cdf_conversion(tmp_path):
    import json
    from cdflib import cdfwrite
    from nrsfm_pose.datasets import H36M_32_TO_17, convert_h36m_cdf

    poses = np.zeros((2, 32, 3))
    poses[:, :, 0] = np.arange(32) * 10
    poses[:, :, 2] = 1000
    source = tmp_path / "motion.cdf"
    with cdfwrite.CDF(source) as writer:
        writer.write_var(
            {
                "Variable": "Pose",
                "Data_Type": cdfwrite.CDF.CDF_DOUBLE,
                "Num_Elements": 1,
                "Rec_Vary": True,
                "Dim_Sizes": [96],
            },
            var_data=poses.reshape(2, 96),
        )
    camera = tmp_path / "camera.json"
    camera.write_text(
        json.dumps(
            {
                "R": np.eye(3).tolist(),
                "C": [0, 0, 0],
                "K": [[100, 0, 500], [0, 100, 500], [0, 0, 1]],
            }
        )
    )
    output = tmp_path / "clip.npz"
    convert_h36m_cdf(source, output, fps=50, camera=camera)
    archive = load_archive(output)
    assert archive["keypoints2d"].shape == (2, 1, 17, 2)
    assert archive["layout"] == "h36m17"
    assert np.allclose(archive["reference3d"], poses[:, H36M_32_TO_17] / 1000)
    assert np.allclose(
        archive["keypoints2d"][0, 0, :, 0], 500 + np.array(H36M_32_TO_17)
    )


def test_portable_archive(tmp_path, archive_bytes):
    path = tmp_path / "clip.npz"
    path.write_bytes(archive_bytes)
    data = load_archive(path)
    assert data["keypoints2d"].shape == (6, 3, 17, 2)
    assert data["fps"] == 10


@pytest.mark.parametrize(
    "field,value", [("fps", 0), ("layout", "unknown"), ("reference_units", "pixels")]
)
def test_invalid_metadata(tmp_path, archive_bytes, field, value):
    path = tmp_path / "clip.npz"
    path.write_bytes(archive_bytes)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data[field] = value
    np.savez(path, **data)
    with pytest.raises(ValueError):
        load_archive(path)


def test_object_arrays_not_unpickled(tmp_path):
    path = tmp_path / "object.npz"
    np.savez(path, keypoints2d=np.array([{"unexpected": "object"}], dtype=object))
    with pytest.raises(ValueError):
        load_archive(path)


def test_reference_alignment_is_evaluation_only():
    shape = np.random.default_rng(1).normal(size=(17, 3))
    reference = shape * 0.7 + [2, 3, 4]
    before = shape.copy()
    error, overlay = aligned_body_error(shape, reference)
    assert error < 1e-6
    assert np.array_equal(shape, before)
    assert np.allclose(overlay, shape)


def test_h36m_body_joint_mapping():
    points = np.arange(51).reshape(17, 3)
    coco = to_coco(points, "h36m17")
    assert np.array_equal(coco[5], points[11])
    assert np.array_equal(coco[11], points[4])
    assert np.array_equal(coco[16], points[3])


def test_training_checkpoint_roundtrip_uses_only_2d(tmp_path, archive_bytes):
    path = tmp_path / "train.npz"
    path.write_bytes(archive_bytes)
    output = tmp_path / "model.pt"
    report = train(path, output, epochs=1, tiny=True)
    assert report["reference3d_used"] is False
    assert np.isfinite(report["loss"]).all()
    assert NRSfMNet.from_checkpoint(output).cfg.num_atoms == 32
    assert NRSfMNet.from_checkpoint(output).joint_layout == "coco17"


def test_training_retains_h36m_layout_and_rejects_mismatched_finetuning(
    tmp_path, archive_bytes
):
    import io
    from nrsfm_pose import PoseLifter

    coco_path = tmp_path / "coco.npz"
    coco_path.write_bytes(archive_bytes)
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as archive:
        data = dict(archive)
    data["layout"] = "h36m17"
    native_path = tmp_path / "h36m.npz"
    np.savez(native_path, **data)
    output = tmp_path / "native.pt"
    train(native_path, output, epochs=1, tiny=True)
    assert PoseLifter.from_checkpoint(output, layout="h36m17").layout == "h36m17"
    with pytest.raises(ValueError, match="landmark layouts"):
        train(coco_path, tmp_path / "incorrect.pt", checkpoint=output)
