"""Sequence-specific 2D reprojection fitting with an isolated model copy."""

import time
from copy import deepcopy

import numpy as np
import torch

from .normalize import normalize_2d


class FittingCancelled(RuntimeError):
    pass


def _reprojection(model, points, scores):
    shape, cameras = model([points[:, view] for view in range(points.shape[1])])
    projected = torch.stack([shape @ camera for camera in cameras], dim=1)
    residual = (projected - points) * scores[..., None]
    target = points * scores[..., None]
    # Match the original trainer's per-pose Frobenius reduction, not a batch RMS.
    return (
        torch.linalg.vector_norm(residual, dim=(-2, -1)).sum(),
        torch.linalg.vector_norm(target, dim=(-2, -1)).sum(),
    )


def fit_sequence(
    model,
    points2d,
    confidence,
    *,
    anchor_valid=None,
    epochs=100,
    learning_rate=5e-4,
    batch_size=32,
    seed=0,
    cancelled=None,
    progress=None,
):
    """Fit a copy using observed 2D only; select the best 2D objective, not 3D.

    Inputs are pixel coordinates (T,V,17,2) and confidence (T,V,17). Missing
    observations must have zero confidence, even if filled for model input.
    Optional boolean anchor_valid (T,V) declares usable normalization anchors
    independently of loss weights, e.g. H36M neck proxies for the COCO nose.
    Without it, positive joint-0 confidence remains required.
    """
    if not 1 <= epochs <= 500 or not 1e-6 <= learning_rate <= 0.01:
        raise ValueError("invalid offline fitting epochs or learning rate")
    if not 1 <= batch_size <= 128:
        raise ValueError("fitting batch size must be between 1 and 128")
    points = np.asarray(points2d, dtype=np.float32)
    scores = np.asarray(confidence, dtype=np.float32)
    if (
        points.ndim != 4
        or points.shape[-2:] != (17, 2)
        or not 1 <= points.shape[1] <= 6
    ):
        raise ValueError(
            "fitting points must have shape (T,V,17,2), with up to six views"
        )
    if (
        scores.shape != points.shape[:-1]
        or not np.isfinite(points).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "fitting requires finite filled points and matching confidence"
        )
    scores = np.clip(scores, 0, 1)
    if anchor_valid is None:
        anchors = scores[..., 0] > 0
    else:
        anchors = np.asarray(anchor_valid)
        if anchors.shape != points.shape[:2] or anchors.dtype != np.bool_:
            raise ValueError("anchor_valid must be a boolean array matching (T,V)")
    usable = (anchors & ((scores[..., 5:] > 0).sum(-1) >= 6)).all(-1)
    usable &= (
        np.linalg.norm(points - points[..., :1, :], axis=-1).mean(-1) > 1e-6
    ).all(-1)
    if not usable.any():
        raise ValueError("no usable observed 2D frames for offline fitting")
    normalized, _ = normalize_2d(points[usable])
    device = next(model.parameters()).device
    x = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    weights = torch.as_tensor(scores[usable], dtype=torch.float32, device=device)
    fitted = deepcopy(model).train()
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise FittingCancelled("Offline fitting cancelled")

    @torch.no_grad()
    def evaluate():
        fitted.eval()
        numerator, denominator = [], []
        for start in range(0, len(x), batch_size):
            check_cancelled()
            first, second = _reprojection(
                fitted,
                x[start : start + batch_size],
                weights[start : start + batch_size],
            )
            numerator.append(first)
            denominator.append(second)
        value = torch.stack(numerator).sum() / torch.stack(denominator).sum().clamp_min(
            1e-8
        )
        if not torch.isfinite(value):
            raise ValueError("offline fitting produced a non-finite 2D objective")
        return float(value)

    started = time.perf_counter()
    initial = best = evaluate()
    best_epoch = 0
    best_state = {
        key: value.detach().cpu().clone() for key, value in fitted.state_dict().items()
    }
    optimizer = torch.optim.Adam(
        fitted.parameters(), lr=learning_rate, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    history = [initial]
    for epoch in range(1, epochs + 1):
        check_cancelled()
        fitted.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            check_cancelled()
            indices = order[start : start + batch_size].to(device)
            first, second = _reprojection(fitted, x[indices], weights[indices])
            loss = first / second.clamp_min(1e-8)
            if not torch.isfinite(loss):
                raise ValueError("offline fitting produced a non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in fitted.parameters()
            ):
                raise ValueError("offline fitting produced a non-finite gradient")
            optimizer.step()
        scheduler.step()
        value = evaluate()
        history.append(value)
        if value < best:
            best, best_epoch = value, epoch
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in fitted.state_dict().items()
            }
        if progress is not None:
            progress(epoch, epochs, initial, best)
    check_cancelled()
    fitted.load_state_dict(best_state, strict=True)
    fitted.eval()
    report = {
        "status": "complete",
        "objective": "confidence-weighted relative 2D reprojection",
        "reduction": "sum of per-pose, per-view Frobenius norms",
        "selection": "lowest full-sequence 2D objective, including initialization",
        "initial_loss": initial,
        "final_loss": best,
        "best_epoch": best_epoch,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "gamma": 0.95,
        "weight_decay": 1e-5,
        "seed": seed,
        "fitting_frames": int(usable.sum()),
        "excluded_frames": int((~usable).sum()),
        "views": points.shape[1],
        "seconds": time.perf_counter() - started,
        "reference3d_used": False,
        "anchor_validity": "explicit normalization-anchor mask"
        if anchor_valid is not None
        else "positive joint-0 confidence",
        "history": history,
    }
    return fitted, report
