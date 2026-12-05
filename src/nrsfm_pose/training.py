"""A minimal 2D-only reprojection trainer, separate from frame inference."""

import json
from pathlib import Path

import numpy as np
import torch

from .config import NRSfMConfig
from .datasets import load_archive
from .model import NRSfMNet
from .normalize import normalize_2d


def train(
    data,
    output,
    *,
    epochs=1,
    batch_size=16,
    learning_rate=0.0001,
    checkpoint=None,
    device="cpu",
    tiny=False,
):
    archive = load_archive(data)
    points = archive["keypoints2d"]
    if not np.isfinite(points).all():
        raise ValueError("training input must have finite keypoints")
    normalized, _ = normalize_2d(points)
    x = torch.tensor(normalized, dtype=torch.float32, device=device)
    confidence = torch.tensor(archive["confidence"], dtype=torch.float32, device=device)
    torch.manual_seed(42)
    model = (
        NRSfMNet.from_checkpoint(checkpoint)
        if checkpoint
        else NRSfMNet(
            NRSfMConfig(num_atoms=32, num_dictionaries=3, num_atoms_bottleneck=8)
            if tiny
            else NRSfMConfig()
        )
    )
    if getattr(model, "joint_layout", None) not in {None, archive["layout"]}:
        raise ValueError(
            "training archive and checkpoint landmark layouts do not match"
        )
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for _ in range(epochs):
        losses = []
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size]
            scores = confidence[start : start + batch_size]
            shape, cameras = model([batch[:, v] for v in range(batch.shape[1])])
            prediction = torch.stack([shape @ camera for camera in cameras], dim=1)
            loss = (
                ((prediction - batch) * scores[..., None]) ** 2
            ).sum() / scores.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise ValueError("training produced a non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.cpu().state_dict(), "layout": archive["layout"]},
        output,
    )
    report = {
        "objective": "2D confidence-weighted reprojection only",
        "layout": archive["layout"],
        "training_frames": len(x),
        "views": points.shape[1],
        "epochs": epochs,
        "loss": history,
        "reference3d_used": False,
        "camera_projection": "released-checkpoint legacy convention",
        "seed": 42,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report
