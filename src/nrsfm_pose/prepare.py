"""Explicit local preparation; none of these samples is committed to Git."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.parse
import urllib.request

import numpy as np
import torch

from .checkpoints import data_home, list_models, sha256
from .datasets import load_archive


def clean_checkpoint(source, destination):
    # Preparation accepts the user's known legacy checkpoints only. The runtime
    # and uploaded data paths never unpickle arbitrary model objects.
    legacy = torch.load(source, map_location="cpu", weights_only=False)
    state = legacy.get("model_state_dict", legacy)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("checkpoint state must contain tensors only")
    torch.save({"model_state_dict": state}, destination)


def prepare_habitat(source_workspace, home=None):
    home = Path(home) if home else data_home()
    existing = list_models(home)
    home.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=home) as temporary:
        staging = Path(temporary)
        _stage_habitat(source_workspace, staging)
        prepared = list_models(staging)
        known = {item["id"]: item for item in existing}
        additions = []
        for item in prepared:
            if item["id"] in known:
                if known[item["id"]]["sha256"] != item["sha256"]:
                    raise ValueError(
                        f"registered model {item['id']} has different weights"
                    )
                continue
            source = staging / "models" / item["file"]
            filename = f"{item['id']}-{item['sha256']}.pt"
            additions.append((source, {**item, "file": filename}))
        merged = existing + [item for _, item in additions]
        manifest = staging / "models/manifest.json"
        manifest.write_text(json.dumps(merged, indent=2) + "\n")
        models = home / "models"
        models.mkdir(exist_ok=True)
        root = home / "samples/habitat-squat"
        root.parent.mkdir(exist_ok=True)
        backup = staging / "previous-sample"
        created, published = [], False
        try:
            # Existing weight files stay untouched; publish the registry last.
            for source, item in additions:
                target = models / item["file"]
                if target.exists():
                    if sha256(target) != item["sha256"]:
                        raise ValueError("prepared checkpoint path already exists")
                else:
                    source.replace(target)
                    created.append(target)
            if root.exists():
                root.replace(backup)
            (staging / "samples/habitat-squat").replace(root)
            published = True
            manifest.replace(models / "manifest.json")
        except Exception:
            if published:
                root.replace(staging / "failed-sample")
            if backup.exists():
                backup.replace(root)
            for path in created:
                path.unlink()
            raise
    return {
        "models": len(prepared),
        "registry_models": len(merged),
        "sample": str(root),
    }


def _stage_habitat(source_workspace, home):
    import imageio.v2 as imageio

    workspace = Path(source_workspace)
    home = Path(home) if home else data_home()
    models = home / "models"
    models.mkdir(parents=True, exist_ok=True)
    items = []
    candidates = []
    for count in [3, 4, 5]:
        candidates.append(
            (
                f"multiview-{count}",
                f"Multi-view / {count} cameras",
                workspace
                / f"external/MVMB-NRSFM/checkpoints/{count}_cameras_random.pt",
                "multiview",
                count,
            )
        )
    for model_id, label, source, mode, count in candidates:
        if not source.is_file():
            continue
        target = models / f"{model_id}.pt"
        clean_checkpoint(source, target)
        items.append(
            {
                "id": model_id,
                "label": label,
                "file": target.name,
                "sha256": sha256(target),
                "layout": "coco17",
                "normalization": "joint 0; mean non-anchor joint distance",
                "mode": mode,
                "trained_views": count,
                "training": "Released multi-view model; complete source training split not established",
                "camera_projection": "legacy",
                "public_redistribution": "not authorized by this local preparation",
            }
        )
    (models / "manifest.json").write_text(json.dumps(items, indent=2))
    root = home / "samples/habitat-squat"
    root.mkdir(parents=True, exist_ok=True)
    sequence_path = workspace / "mocap3d/data/squat_rgb_5v.npz"
    detection_path = workspace / "mocap3d/data/squat_rgb_5v_pred_rtm.npz"
    with (
        np.load(sequence_path, allow_pickle=False) as sequence,
        np.load(detection_path, allow_pickle=False) as detections,
    ):
        fps = float(sequence["fps"])
        images = sequence["images"]
        views = []
        for index in range(4):
            name = f"view_{index}.mp4"
            with imageio.get_writer(
                root / name, fps=fps, codec="libx264", quality=7, macro_block_size=1
            ) as writer:
                for image in images[:, index]:
                    writer.append_data(image)
            views.append(
                {
                    "id": str(index),
                    "name": f"View {index + 1:02d}",
                    "file": name,
                    "kind": "video",
                    "width": int(images.shape[3]),
                    "height": int(images.shape[2]),
                    "duration": (len(images) - 1) / fps,
                    "fps": fps,
                    "offset": 0.0,
                }
            )
        np.savez_compressed(
            root / "keypoints.npz",
            keypoints2d=detections["pred2d"][:, :4],
            confidence=detections["pred_conf"][:, :4],
            reference3d=sequence["gt3d"],
            fps=fps,
            layout="coco17",
            reference_layout="coco17",
            reference_units="m",
        )
        meta = {
            "title": "Squat / four synchronized views",
            "source": "Habitat synthetic capture",
            "input_kind": "Saved RTMPose detections",
            "views": views,
            "fps": fps,
            "duration": (len(images) - 1) / fps,
            "temporal": True,
            "archive": "keypoints.npz",
            "keypoint_duration": (len(images) - 1) / fps,
            "provenance": "Local existing capture; not Human3.6M. Reference 3D is for evaluation only.",
        }
        (root / "session.json").write_text(json.dumps(meta, indent=2))
        load_archive(root / "keypoints.npz")


def fetch_h36m_fixture(home=None):
    """Fetch official MMPose test frames, not a fabricated motion sequence."""
    home = Path(home) if home else data_home()
    headers = {"User-Agent": "nrsfm-pose-local-test"}

    def fetch(url):
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=30
        ) as response:
            return response.read()

    commit = "759b39c13fea6ba094afc1fa932f51dc1b11cbf9"
    base = (
        f"https://raw.githubusercontent.com/open-mmlab/mmpose/{commit}/tests/data/h36m/"
    )
    raw = fetch(base + "test_h36m_body3d.npz")
    entries = []
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        for index, image_name in enumerate(data["imgname"]):
            sample_id = f"human36m-frame-{index + 1}"
            directory = home / "samples" / sample_id
            directory.mkdir(parents=True, exist_ok=True)
            image = fetch(base + urllib.parse.quote(str(image_name), safe="/"))
            (directory / "view_0.jpg").write_bytes(image)
            from PIL import Image

            with Image.open(directory / "view_0.jpg") as decoded:
                width, height = decoded.size
            np.savez_compressed(
                directory / "keypoints.npz",
                keypoints2d=data["part"][index : index + 1, None, :, :2],
                confidence=data["part"][index : index + 1, None, :, 2],
                reference3d=data["S"][index : index + 1, :, :3],
                fps=1.0,
                layout="h36m17",
                reference_layout="h36m17",
                reference_units="m",
            )
            title = ["Directions", "Sitting down", "Greeting", "Walking dog"][index]
            meta = {
                "title": f"Human3.6M / {title}",
                "source": "Human3.6M / MMPose test frame",
                "input_kind": "Annotated 2D; approximate head mapping, body-only evaluation",
                "fps": 1.0,
                "duration": 0.0,
                "temporal": False,
                "archive": "keypoints.npz",
                "views": [
                    {
                        "id": "0",
                        "name": "Camera 01",
                        "kind": "image",
                        "file": "view_0.jpg",
                        "width": width,
                        "height": height,
                        "duration": 0.0,
                        "fps": 1.0,
                        "offset": 0.0,
                    }
                ],
                "provenance": {
                    "source": base,
                    "commit": commit,
                    "image": str(image_name),
                    "fixture": "test_h36m_body3d.npz",
                    "scope": "Independent public test frame, not a continuous video; local use only; Human3.6M terms apply",
                },
            }
            (directory / "session.json").write_text(json.dumps(meta, indent=2))
            load_archive(directory / "keypoints.npz")
            entries.append(sample_id)
    return {"samples": entries, "source_commit": commit}
