"""Explicit checkpoint metadata and locally stored model weights."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

BUNDLED_MODELS = Path(__file__).with_name("weights")


def data_home() -> Path:
    return Path(os.environ.get("NRSFM_HOME", ".local")).expanduser().resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundled_joint_order(path):
    """Native-to-COCO indices for exact released weights, including copies."""
    digest = sha256(path)
    entries = json.loads((BUNDLED_MODELS / "manifest.json").read_text())
    entry = next((item for item in entries if item["sha256"] == digest), {})
    return entry.get("checkpoint_joint_order")


def list_models(home=None):
    root = Path(home) if home else data_home()
    manifest = root / "models/manifest.json"
    if not manifest.is_file():
        return []
    models = json.loads(manifest.read_text())
    for item in models:
        if (
            not (root / "models" / item["file"])
            .resolve()
            .is_relative_to((root / "models").resolve())
        ):
            raise ValueError("checkpoint path is outside the model directory")
    return models


def model_path(model_id, home=None):
    root = Path(home) if home else data_home()
    item = next((m for m in list_models(root) if m["id"] == model_id), None)
    if item is None:
        raise ValueError(f"unknown model: {model_id}")
    path = root / "models" / item["file"]
    if not path.is_file():
        raise ValueError(f"checkpoint is not installed: {item['file']}")
    if sha256(path) != item["sha256"]:
        raise ValueError("checkpoint checksum does not match its manifest")
    return path, item


def studio_models(home=None):
    """Keep archived simulator-demo weights out of the standalone workbench."""
    return [
        item
        for item in list_models(home)
        if item["id"] != "single-habitat" and item.get("scope") != "habitat-demo"
    ]


def install_bundled_models(home=None):
    """Install the released weights without replacing user-registered models."""
    root = Path(home) if home else data_home()
    entries = json.loads((BUNDLED_MODELS / "manifest.json").read_text())
    existing = list_models(root)
    known = {entry["id"]: entry for entry in existing}
    for entry in entries:
        if Path(entry["file"]).name != entry["file"]:
            raise ValueError("invalid bundled checkpoint filename")
        if sha256(BUNDLED_MODELS / entry["file"]) != entry["sha256"]:
            raise ValueError("bundled checkpoint checksum does not match its manifest")
        if entry["id"] in known:
            model_path(entry["id"], root)
            if known[entry["id"]]["sha256"] != entry["sha256"]:
                raise ValueError(
                    f"registered model {entry['id']} has different weights"
                )
    additions = [entry for entry in entries if entry["id"] not in known]
    if not additions:
        return {
            "installed": 0,
            "models": len(entries),
            "directory": str(root / "models"),
        }
    directory = root / "models"
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".install-models-", dir=root) as temporary:
        staging = Path(temporary)
        for entry in additions:
            shutil.copyfile(BUNDLED_MODELS / entry["file"], staging / entry["file"])
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(existing + additions, indent=2) + "\n")
        created = []
        try:
            for entry in additions:
                target = directory / entry["file"]
                if target.exists():
                    if sha256(target) != entry["sha256"]:
                        raise ValueError(
                            "bundled checkpoint destination already exists"
                        )
                else:
                    (staging / entry["file"]).replace(target)
                    created.append(target)
            manifest.replace(directory / "manifest.json")
        except Exception:
            for path in created:
                path.unlink()
            raise
    return {
        "installed": len(additions),
        "models": len(entries),
        "directory": str(directory),
    }


def register_model(
    checkpoint, model_id, *, label=None, mode="single", views=1, home=None
):
    """Validate and copy tensor-only COCO weights into a local Studio registry."""
    from .model import NRSfMNet

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", model_id):
        raise ValueError(
            "model id must contain only letters, digits, hyphens or underscores"
        )
    if mode not in {"single", "multiview"} or not 1 <= views <= 8:
        raise ValueError("invalid checkpoint mode or view count")
    if (mode == "single" and views != 1) or (mode == "multiview" and views < 2):
        raise ValueError("single-view needs one view; multi-view needs two to eight")
    root = Path(home) if home else data_home()
    models = list_models(root)
    if any(item["id"] == model_id for item in models):
        raise ValueError("model id already exists; choose a new id")
    net = NRSfMNet.from_checkpoint(checkpoint)
    if getattr(net, "joint_layout", None) not in {None, "coco17"}:
        raise ValueError("Studio registration requires a COCO17 checkpoint")
    directory = root / "models"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{model_id}.pt"
    if destination.exists():
        raise ValueError("destination already exists; choose a new id")
    shutil.copyfile(checkpoint, destination)
    item = {
        "id": model_id,
        "label": label or model_id,
        "file": destination.name,
        "sha256": sha256(destination),
        "mode": mode,
        "trained_views": views,
        "layout": "coco17",
        "camera_projection": "legacy",
        "normalization": "joint 0; mean non-anchor joint distance",
        "training": "User-supplied; training regime and COCO17 layout must match this declaration",
    }
    temporary = directory / "manifest.json.tmp"
    temporary.write_text(json.dumps(models + [item], indent=2) + "\n")
    temporary.replace(directory / "manifest.json")
    return item
