import numpy as np
import pytest
import torch

from nrsfm_pose import PoseLifter
from nrsfm_pose.lifter import camera_oriented
from nrsfm_pose.stream import KeypointState, OneEuroFilter


def test_decoder_matches_direct_dictionary_contraction(tiny_net):
    value = torch.randn(3, 8, 1, 1)
    latent = value
    for layer in tiny_net.decoder_layers[:-1]:
        latent = torch.relu(layer(latent))
    weight = tiny_net.decoder_layers[-1].weight[..., 0]
    expected = torch.einsum(
        "ba,jac->bjc", latent[..., 0, 0], weight
    ) + tiny_net.decoder_bias.reshape(17, 3)
    assert torch.allclose(tiny_net.forward_decoder(value), expected, atol=1e-6)


def test_single_and_multiview_batch_parity(tiny_net):
    x = torch.randn(3, 17, 2)
    with torch.inference_mode():
        single, camera = tiny_net.lift(x[:1])
        listed, cameras = tiny_net([x[:1]])
        assert torch.equal(single, listed)
        assert torch.equal(camera, cameras[0])
        multi, cams = tiny_net([item[None] for item in x])
        batched, batch_cams = tiny_net.forward_batched(x)
        assert torch.allclose(multi, batched, atol=1e-5)
        assert torch.allclose(torch.cat(cams), batch_cams, atol=1e-5)


def test_checkpoint_facade_infers_nondefault_architecture(tmp_path, tiny_net):
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": tiny_net.state_dict()}, path)
    lifter = PoseLifter.from_checkpoint(path)
    assert lifter.net.cfg.num_atoms == 32
    result = lifter.lift(np.random.default_rng(2).normal(size=(17, 2)))
    assert result.shape3d.shape == (17, 3)
    assert np.isfinite(result.shape3d).all()


def test_camera_legacy_is_explicit_and_correct_polar_is_fixed_point(tiny_net):
    raw, _ = torch.linalg.qr(torch.randn(4, 3, 2))
    polar = tiny_net.orthonormalize_camera(raw, legacy=False)
    assert torch.allclose(polar, raw, atol=1e-5)
    legacy = tiny_net.orthonormalize_camera(raw)
    u, _, vh = torch.linalg.svd(raw, full_matrices=False)
    assert torch.equal(legacy, u @ vh.transpose(-2, -1))
    assert torch.allclose(
        legacy.transpose(-2, -1) @ legacy, torch.eye(2).expand(4, -1, -1), atol=1e-5
    )


@pytest.mark.parametrize(
    "points", [np.zeros((17, 2)), np.full((17, 2), np.nan), np.zeros((16, 2))]
)
def test_invalid_observations_are_rejected(tiny_net, points):
    with pytest.raises(ValueError):
        PoseLifter(tiny_net).lift(points)


def test_multiview_rejects_singleton(tiny_net):
    with pytest.raises(ValueError, match="V >= 2"):
        PoseLifter(tiny_net).lift_multiview(
            np.ones((1, 17, 2)) * np.arange(17)[None, :, None]
        )


def test_camera_orientation_preserves_distances():
    rng = np.random.default_rng(8)
    shape = rng.normal(size=(17, 3))
    camera, _ = np.linalg.qr(rng.normal(size=(3, 2)))
    oriented = camera_oriented(shape, camera)
    assert np.allclose(
        np.linalg.norm(shape - shape[0], axis=1),
        np.linalg.norm(oriented - oriented[0], axis=1),
        atol=1e-6,
    )


def test_short_gaps_are_causal_and_expire():
    state = KeypointState(max_gap=2)
    points = np.arange(34, dtype=float).reshape(17, 2)
    assert state.update(points, np.ones(17))[0] is not None
    absent = np.full((17, 2), np.nan)
    assert np.array_equal(state.update(absent, np.zeros(17))[0], points)
    assert state.update(absent, np.zeros(17))[0] is not None
    assert state.update(absent, np.zeros(17))[0] is None


def test_missing_first_observation_is_not_invented():
    state = KeypointState()
    assert state.update(np.full((17, 2), np.nan), np.zeros(17))[0] is None


def test_filter_has_no_future_dependency():
    filter_ = OneEuroFilter()
    a = filter_.update(np.array([0.0]), 0.0)
    b = filter_.update(np.array([1.0]), 0.1)
    assert a[0] == 0 and 0 < b[0] < 1
    assert filter_.update(np.array([9.0]), 0.0)[0] == 9
