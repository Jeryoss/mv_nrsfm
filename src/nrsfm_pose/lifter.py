"""Checkpoint-compatible single-person inference for one or several views."""

from dataclasses import dataclass

import numpy as np
import torch

from .config import NRSfMConfig
from .model import NRSfMNet
from .normalize import normalize_2d, normalize_2d_tensor


@dataclass
class PoseResult:
    shape3d: np.ndarray
    cameras: np.ndarray
    normalized2d: np.ndarray


@dataclass
class TensorPoseResult:
    """Inference results kept on the selected device until explicitly exported."""

    shape3d: torch.Tensor
    cameras: torch.Tensor
    normalized2d: torch.Tensor


@dataclass
class EncodedViews:
    """Independent observation encodings, reusable across view hypotheses."""

    normalized2d: torch.Tensor
    cameras: torch.Tensor
    structure_codes: torch.Tensor


class PoseLifter:
    def __init__(self, net: NRSfMNet, device: str = "cpu", layout: str = "coco17"):
        if layout not in {"coco17", "h36m17"}:
            raise ValueError("layout must be coco17 or h36m17")
        checkpoint_layout = getattr(net, "joint_layout", None)
        if checkpoint_layout is not None and checkpoint_layout != layout:
            raise ValueError(
                f"checkpoint landmark layout is {checkpoint_layout}, not {layout}"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was selected but is not available")
        self.net = net.to(device).eval()
        self.device = device
        self.layout = layout

    @classmethod
    def from_checkpoint(
        cls, path, *, device="cpu", layout="coco17", config: NRSfMConfig | None = None
    ):
        # Do not override architecture inference with a default configuration.
        return cls(NRSfMNet.from_checkpoint(str(path), cfg=config), device, layout)

    def _prepare(self, points):
        value = np.asarray(points, dtype=np.float32)
        if value.shape[-2:] != (self.net.cfg.num_points, 2):
            raise ValueError(
                f"expected (..., {self.net.cfg.num_points}, 2), got {value.shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError("keypoints contain missing or non-finite coordinates")
        if np.any(
            np.linalg.norm(value - value[..., :1, :], axis=-1).mean(axis=-1) < 1e-6
        ):
            raise ValueError("keypoints have zero spatial extent")
        normalized, _ = normalize_2d(value)
        return normalized.astype(np.float32)

    @torch.inference_mode()
    def lift(self, points) -> PoseResult:
        normalized = self._prepare(points)
        squeeze = normalized.ndim == 2
        if squeeze:
            normalized = normalized[None]
        if normalized.ndim != 3:
            raise ValueError("single-view input must have shape (J,2) or (B,J,2)")
        shape, camera = self.net.lift(torch.as_tensor(normalized, device=self.device))
        arrays = [shape.cpu().numpy(), camera.cpu().numpy(), normalized]
        return PoseResult(*(value[0] if squeeze else value for value in arrays))

    @torch.inference_mode()
    def lift_multiview(self, points) -> PoseResult:
        normalized = self._prepare(points)
        if normalized.ndim != 3 or len(normalized) < 2:
            raise ValueError("multi-view input must have shape (V,J,2), with V >= 2")
        shape, cameras = self.net.forward_batched(
            torch.as_tensor(normalized, device=self.device)
        )
        return PoseResult(shape[0].cpu().numpy(), cameras.cpu().numpy(), normalized)

    def prepare_tensor(self, points) -> torch.Tensor:
        """Validate and normalize observations without a NumPy round trip."""
        value = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if value.ndim < 2 or value.shape[-2:] != (self.net.cfg.num_points, 2):
            raise ValueError(f"expected (..., {self.net.cfg.num_points}, 2)")
        if value.numel() == 0 or not torch.isfinite(value).all():
            raise ValueError("keypoints are empty or contain non-finite coordinates")
        if (
            torch.linalg.vector_norm(value - value[..., :1, :], dim=-1).mean(-1) < 1e-6
        ).any():
            raise ValueError("keypoints have zero spatial extent")
        return normalize_2d_tensor(value)[0]

    @torch.inference_mode()
    def encode_views(self, points) -> EncodedViews:
        """Encode ``(N,J,2)`` detections once, independently of camera grouping."""
        normalized = self.prepare_tensor(points)
        if normalized.ndim != 3:
            raise ValueError("expected detections (N,J,2)")
        raw_camera, codes = self.net.forward_rf(self.net.forward_encoder(normalized))
        return EncodedViews(normalized, self.net.forward_camera(raw_camera), codes)

    @torch.inference_mode()
    def lift_multiview_batch(self, points) -> TensorPoseResult:
        """Lift ``(B,V,J,2)`` independent bodies with V >= 2; retain tensors."""
        normalized = self.prepare_tensor(points)
        if normalized.ndim != 4 or normalized.shape[1] < 2:
            raise ValueError("expected (B,V,J,2), with V >= 2")
        shapes, cameras = self.net.forward_multiview_batch(normalized)
        return TensorPoseResult(shapes, cameras, normalized)


def camera_oriented(shape, camera):
    """Orient canonical structure using its estimated camera, never reference 3D."""
    right, up = camera[:, 0], -camera[:, 1]
    rotation = np.stack([right, up, np.cross(right, up)], axis=1)
    return (np.asarray(shape) @ rotation).astype(np.float32)
