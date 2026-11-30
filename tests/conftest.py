import io
import json

import numpy as np
import pytest
import torch

from nrsfm_pose.checkpoints import sha256
from nrsfm_pose.config import NRSfMConfig
from nrsfm_pose.model import NRSfMNet
from nrsfm_pose.studio.app import create_app

torch.set_num_threads(1)


@pytest.fixture
def tiny_net():
    torch.manual_seed(7)
    return NRSfMNet(
        NRSfMConfig(num_atoms=32, num_dictionaries=3, num_atoms_bottleneck=8)
    ).eval()


@pytest.fixture
def archive_bytes():
    rng = np.random.default_rng(9)
    points = rng.normal(size=(6, 3, 17, 2)).astype(np.float32) * 10 + 32
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        keypoints2d=points,
        confidence=np.ones(points.shape[:-1]),
        reference3d=rng.normal(size=(6, 17, 3)).astype(np.float32),
        fps=10.0,
        layout="coco17",
        reference_layout="coco17",
        reference_units="m",
    )
    return stream.getvalue()


@pytest.fixture
def app(tmp_path, tiny_net):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    torch.save({"model_state_dict": tiny_net.state_dict()}, model_dir / "test.pt")
    shared = {
        "file": "test.pt",
        "sha256": sha256(model_dir / "test.pt"),
        "layout": "coco17",
    }
    models = [
        {
            **shared,
            "id": "test-single",
            "label": "Test single",
            "mode": "single",
            "trained_views": 1,
        },
        {
            **shared,
            "id": "test-multi",
            "label": "Test multi",
            "mode": "multiview",
            "trained_views": 3,
        },
    ]
    (model_dir / "manifest.json").write_text(json.dumps(models))
    return create_app(tmp_path)
