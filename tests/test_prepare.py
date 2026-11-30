import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nrsfm_pose.checkpoints import list_models, model_path
from nrsfm_pose.prepare import prepare_habitat


@pytest.fixture
def habitat_workspace(tmp_path, tiny_net):
    workspace = tmp_path / "habitat-source"
    checkpoint = workspace / "external/MVMB-NRSFM/checkpoints/3_cameras_random.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"model_state_dict": tiny_net.state_dict()}, checkpoint)
    data = workspace / "mocap3d/data"
    data.mkdir(parents=True)
    np.savez(
        data / "squat_rgb_5v.npz",
        images=np.full((2, 4, 32, 32, 3), 128, np.uint8),
        gt3d=np.zeros((2, 17, 3)),
        fps=10,
    )
    np.savez(
        data / "squat_rgb_5v_pred_rtm.npz",
        pred2d=np.ones((2, 4, 17, 2)),
        pred_conf=np.ones((2, 4, 17)),
    )
    return workspace


def snapshot(home):
    return {
        str(path.relative_to(home)): path.read_bytes()
        for path in home.rglob("*")
        if path.is_file()
    }


def test_missing_workspace_preserves_existing_registry_and_files(app, tmp_path):
    home = app.state.store.home
    before = snapshot(home)
    with pytest.raises(FileNotFoundError):
        prepare_habitat(tmp_path / "missing", home=home)
    assert snapshot(home) == before
    assert not list(home.glob(".prepare-*"))


def test_encoder_failure_preserves_existing_sample_and_models(
    app, habitat_workspace, monkeypatch
):
    import imageio.v2 as imageio

    home = app.state.store.home
    sample = home / "samples/habitat-squat"
    sample.mkdir(parents=True)
    (sample / "keep.txt").write_text("existing sample")
    before = snapshot(home)

    def reject(*args, **kwargs):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(imageio, "get_writer", reject)
    with pytest.raises(RuntimeError, match="encoder failed"):
        prepare_habitat(habitat_workspace, home=home)
    assert snapshot(home) == before


def test_successful_preparation_merges_registry_and_is_repeatable(
    app, habitat_workspace
):
    home = app.state.store.home
    existing = list_models(home)
    other = home / "samples/custom/keep.txt"
    other.parent.mkdir(parents=True)
    other.write_text("unrelated sample")
    report = prepare_habitat(habitat_workspace, home=home)
    assert report["models"] == 1 and report["registry_models"] == 3
    assert list_models(home)[:2] == existing
    path, meta = model_path("multiview-3", home)
    assert path.is_file() and meta["mode"] == "multiview"
    assert all(item["id"] != "single-habitat" for item in list_models(home))
    before = (home / "models/manifest.json").read_bytes()
    prepare_habitat(habitat_workspace, home=home)
    assert (home / "models/manifest.json").read_bytes() == before
    assert other.read_text() == "unrelated sample"


def test_manifest_publication_failure_rolls_back_sample_and_new_weights(
    app, habitat_workspace, monkeypatch
):
    home = app.state.store.home
    sample = home / "samples/habitat-squat"
    sample.mkdir(parents=True)
    (sample / "keep.txt").write_text("existing sample")
    before = snapshot(home)
    replace = Path.replace

    def fail_manifest(path, target):
        if (
            path.name == "manifest.json"
            and Path(target) == home / "models/manifest.json"
        ):
            raise OSError("registry publication failed")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    with pytest.raises(OSError, match="registry publication failed"):
        prepare_habitat(habitat_workspace, home=home)
    assert snapshot(home) == before
    assert not list(home.glob(".prepare-*"))


def test_preparation_does_not_replace_conflicting_registered_model(
    app, habitat_workspace
):
    home = app.state.store.home
    manifest = home / "models/manifest.json"
    entries = json.loads(manifest.read_text())
    entries.append({**entries[0], "id": "multiview-3", "label": "User model"})
    manifest.write_text(json.dumps(entries))
    before = snapshot(home)
    with pytest.raises(ValueError, match="different weights"):
        prepare_habitat(habitat_workspace, home=home)
    assert snapshot(home) == before
