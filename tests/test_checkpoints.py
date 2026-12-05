import json

import pytest
import torch

from nrsfm_pose.checkpoints import (
    BUNDLED_MODELS,
    install_bundled_models,
    list_models,
    model_path,
    register_model,
    sha256,
)


def test_register_and_verify_tensor_checkpoint(tmp_path, tiny_net):
    checkpoint = tmp_path / "input.pt"
    torch.save(tiny_net.state_dict(), checkpoint)
    home = tmp_path / "state"
    entry = register_model(checkpoint, "custom", home=home)
    path, loaded = model_path("custom", home)
    assert loaded == entry
    assert len(list_models(home)) == 1
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        model_path("custom", home)


def test_native_h36m_checkpoint_cannot_be_mislabeled_as_coco(tmp_path, tiny_net):
    from nrsfm_pose import PoseLifter

    checkpoint = tmp_path / "h36m.pt"
    torch.save(
        {"model_state_dict": tiny_net.state_dict(), "layout": "h36m17"}, checkpoint
    )
    with pytest.raises(ValueError, match="landmark layout"):
        PoseLifter.from_checkpoint(checkpoint)
    assert PoseLifter.from_checkpoint(checkpoint, layout="h36m17").layout == "h36m17"
    with pytest.raises(ValueError, match="COCO17"):
        register_model(checkpoint, "incorrect", home=tmp_path / "home")


def test_registration_rejects_invalid_contract_and_duplicates(tmp_path, tiny_net):
    checkpoint = tmp_path / "input.pt"
    torch.save(tiny_net.state_dict(), checkpoint)
    home = tmp_path / "state"
    with pytest.raises(ValueError):
        register_model(checkpoint, "../escape", home=home)
    with pytest.raises(ValueError):
        register_model(checkpoint, "custom", mode="single", views=3, home=home)
    register_model(checkpoint, "custom", home=home)
    with pytest.raises(ValueError, match="already exists"):
        register_model(checkpoint, "custom", home=home)


def test_manifest_path_cannot_escape_model_directory(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/manifest.json").write_text(
        json.dumps([{"file": "../../outside.pt"}])
    )
    with pytest.raises(ValueError):
        list_models(tmp_path)


def test_bundled_weights_are_complete_and_unchanged():
    from nrsfm_pose.model import NRSfMNet

    entries = json.loads((BUNDLED_MODELS / "manifest.json").read_text())
    assert [entry["trained_views"] for entry in entries] == [3, 4, 5]
    assert {path.name for path in BUNDLED_MODELS.glob("*.pt")} == {
        entry["file"] for entry in entries
    }
    for entry in entries:
        checkpoint = BUNDLED_MODELS / entry["file"]
        assert sha256(checkpoint) == entry["sha256"]
        assert entry["license"] == "MIT"
        NRSfMNet.from_checkpoint(checkpoint)


@pytest.mark.parametrize("views", [3, 4, 5])
def test_released_face_order_is_converted_on_both_sides_of_the_network(views):
    from nrsfm_pose.config import NRSfMConfig
    from nrsfm_pose.model import NRSfMNet

    checkpoint = BUNDLED_MODELS / f"multiview-{views}.pt"
    state = torch.load(checkpoint, weights_only=True)["model_state_dict"]
    original = NRSfMNet(NRSfMConfig.from_state_dict(state)).eval()
    original.load_state_dict(state)
    canonical = NRSfMNet.from_checkpoint(checkpoint)
    native_to_coco = [0, 3, 1, 4, 2] + list(range(5, 17))
    coco_to_native = torch.argsort(torch.tensor(native_to_coco))
    torch.manual_seed(19)
    points = torch.randn(2, views, 17, 2)
    with torch.inference_mode():
        expected, expected_cameras = original.forward_multiview_batch(
            points[:, :, native_to_coco]
        )
        actual, actual_cameras = canonical.forward_multiview_batch(points)
    torch.testing.assert_close(
        actual, expected[:, coco_to_native], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(actual_cameras, expected_cameras, atol=1e-5, rtol=1e-5)
    assert canonical.encoder_layers[0].weight is canonical.decoder_layers[-1].weight
    assert canonical.joint_layout == "coco17"


def test_canonical_weights_are_not_reordered_twice_after_copy_and_save(tmp_path):
    from nrsfm_pose.model import NRSfMNet

    copied = tmp_path / "renamed.pt"
    copied.write_bytes((BUNDLED_MODELS / "multiview-5.pt").read_bytes())
    canonical = NRSfMNet.from_checkpoint(copied)
    saved = tmp_path / "fitted.pt"
    torch.save({"model_state_dict": canonical.state_dict(), "layout": "coco17"}, saved)
    reloaded = NRSfMNet.from_checkpoint(saved)
    for key, tensor in canonical.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], tensor, atol=0, rtol=0)


def test_unrelated_checkpoint_with_release_filename_keeps_its_order(tmp_path, tiny_net):
    from nrsfm_pose.model import NRSfMNet

    checkpoint = tmp_path / "multiview-5.pt"
    torch.save(tiny_net.state_dict(), checkpoint)
    loaded = NRSfMNet.from_checkpoint(checkpoint)
    for key, tensor in tiny_net.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], tensor, atol=0, rtol=0)


def test_bundled_install_is_repeatable_and_preserves_user_models(tmp_path, tiny_net):
    checkpoint = tmp_path / "input.pt"
    torch.save(tiny_net.state_dict(), checkpoint)
    home = tmp_path / "state"
    register_model(checkpoint, "custom", home=home)
    assert install_bundled_models(home)["installed"] == 3
    before = (home / "models/manifest.json").read_bytes()
    assert install_bundled_models(home)["installed"] == 0
    assert before == (home / "models/manifest.json").read_bytes()
    assert [entry["id"] for entry in list_models(home)] == [
        "custom",
        "multiview-3",
        "multiview-4",
        "multiview-5",
    ]
    for model in list_models(home):
        assert model_path(model["id"], home)[0].is_file()


def test_bundled_install_rejects_id_conflicts_without_changing_files(
    tmp_path, tiny_net
):
    checkpoint = tmp_path / "input.pt"
    torch.save(tiny_net.state_dict(), checkpoint)
    register_model(checkpoint, "multiview-3", mode="multiview", views=3, home=tmp_path)
    before = {str(path): path.read_bytes() for path in (tmp_path / "models").iterdir()}
    with pytest.raises(ValueError, match="different weights"):
        install_bundled_models(tmp_path)
    assert before == {
        str(path): path.read_bytes() for path in (tmp_path / "models").iterdir()
    }


def test_bundled_install_rolls_back_when_manifest_cannot_be_published(
    tmp_path, monkeypatch
):
    from pathlib import Path

    replace = Path.replace

    def reject_manifest(path, target):
        if path.name == "manifest.json":
            raise OSError("publication failed")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", reject_manifest)
    with pytest.raises(OSError, match="publication failed"):
        install_bundled_models(tmp_path)
    assert not list((tmp_path / "models").iterdir())
    assert not list(tmp_path.glob(".install-models-*"))
