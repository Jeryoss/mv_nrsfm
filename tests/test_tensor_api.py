import numpy as np
import pytest
import torch

from nrsfm_pose import PoseLifter
from nrsfm_pose.normalize import normalize_2d, normalize_2d_tensor


def test_tensor_normalization_matches_numpy():
    value = torch.randn(4, 3, 17, 2) * 100 + 300
    expected, scale = normalize_2d(value.numpy())
    actual, tensor_scale = normalize_2d_tensor(value)
    np.testing.assert_array_equal(actual.numpy(), expected.astype(np.float32))
    np.testing.assert_array_equal(tensor_scale.numpy(), scale.astype(np.float32))


def test_multiple_bodies_do_not_fuse_together(tiny_net):
    lifter = PoseLifter(tiny_net)
    points = np.random.default_rng(42).normal(size=(4, 3, 17, 2)).astype(np.float32)
    result = lifter.lift_multiview_batch(points)
    assert result.shape3d.shape == (4, 17, 3)
    assert result.cameras.shape == (4, 3, 3, 2)
    assert result.shape3d.device.type == "cpu"
    for i in range(4):
        expected = lifter.lift_multiview(points[i])
        np.testing.assert_allclose(result.shape3d[i], expected.shape3d, atol=1e-5)
        np.testing.assert_allclose(result.cameras[i], expected.cameras, atol=1e-5)


def test_cached_encodings_match_direct_fusion(tiny_net):
    lifter = PoseLifter(tiny_net)
    points = torch.randn(2, 5, 17, 2)
    encoded = lifter.encode_views(points.reshape(-1, 17, 2))
    with torch.inference_mode():
        result = tiny_net.decode_multiview(
            encoded.structure_codes.reshape(2, 5, -1, 1, 1)
        )
    expected = lifter.lift_multiview_batch(points)
    torch.testing.assert_close(result, expected.shape3d)
    assert not result.requires_grad


@pytest.mark.parametrize(
    "points",
    [
        torch.zeros(2, 3, 17, 2),
        torch.randn(2, 1, 17, 2),
        torch.randn(0, 3, 17, 2),
        torch.full((2, 3, 17, 2), float("nan")),
    ],
)
def test_tensor_batch_validation(tiny_net, points):
    with pytest.raises(ValueError):
        PoseLifter(tiny_net).lift_multiview_batch(points)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_api_keeps_results_on_gpu(tiny_net):
    lifter = PoseLifter(tiny_net, device="cuda")
    result = lifter.lift_multiview_batch(torch.randn(2, 3, 17, 2, device="cuda"))
    assert result.shape3d.is_cuda and result.cameras.is_cuda
