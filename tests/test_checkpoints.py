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
