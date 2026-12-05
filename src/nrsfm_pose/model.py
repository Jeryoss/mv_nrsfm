"""Deep dictionary NRSfM network (single-view first, multi-view capable).

This is a cleaned, documented port of ``Multi_RF_Nrsfm_Net`` from the original
``MVMB-NRSFM`` repository, kept *bit-for-bit weight compatible* with the
released checkpoints:

* submodule names (``encoder_layers``, ``decoder_layers``, ``coef_layer``,
  ``camera_layer``, ``rf_layer``, ``decoder_bias``) are preserved,
* encoder and decoder share the same weight tensors (tied), exactly as the
  original construction did,
* the orthographic camera is recovered as the closest orthonormal 3x2 block
  via SVD.

The architecture follows the deep hierarchical sparse-dictionary NRSfM idea
(Kong and Lucey, ICCV 2019): a 2D observation is encoded into block-sparse
dictionary coefficients; a linear *rotation-factorisation* (RF) head splits
the bottleneck code into a camera part and a structure part; the structure code is decoded
back to a 3D shape, and the shape reprojects through the camera to reconstruct
the input (self-supervised reprojection loss).

The public, single-view entry point is :meth:`NRSfMNet.lift`. The multi-view
``forward`` (sum structure codes across views, one shared 3D shape, per-view
cameras) is retained so the *same* weights drive the future computational
multi-view fusion without retraining.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from .checkpoints import bundled_joint_order
from .config import NRSfMConfig


class NRSfMNet(nn.Module):
    """Single-view deep NRSfM lifter with rotation-factorisation head."""

    def __init__(self, cfg: NRSfMConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Dictionary widths: [num_points, num_atoms, num_atoms/2, ..., bottleneck]
        if cfg.exp_atom_decrease:
            self.channels = [cfg.num_points] + [
                int(cfg.num_atoms / (2**f)) for f in range(cfg.num_dictionaries)
            ]
            assert self.channels[-1] == cfg.num_atoms_bottleneck
        else:
            self.channels = [cfg.num_points] + np.linspace(
                cfg.num_atoms, cfg.num_atoms_bottleneck, cfg.num_dictionaries - 1
            ).astype(np.int64).tolist()

        # One weight per dictionary block; first block has a (BLOCK_HEIGHT, 1)
        # kernel that lifts the 2D measurement into the 3x2 block grid.
        self._weights: List[nn.Parameter] = []
        for layer_idx, (in_ch, out_ch) in enumerate(
            zip(self.channels[:-1], self.channels[1:])
        ):
            if layer_idx == 0:
                w = nn.Parameter(torch.randn(in_ch, out_ch, cfg.block_height, 1))
            else:
                w = nn.Parameter(torch.randn(in_ch, out_ch, 1, 1))
            init.kaiming_uniform_(w.data)
            self._weights.append(w)

        self.decoder_bias = nn.Parameter(
            torch.randn(cfg.block_height * self.channels[0])
        )

        # Encoder (ConvTranspose) and decoder (Conv) share weights — tied.
        encoder_layers, decoder_layers = [], []
        for w in self._weights:
            enc = nn.ConvTranspose2d(
                w.shape[0], w.shape[1], kernel_size=(w.shape[2], w.shape[3])
            )
            enc.weight = w
            encoder_layers.append(enc)
            dec = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=1)
            dec.weight = w
            decoder_layers.append(dec)
        decoder_layers.reverse()

        self.encoder_layers = nn.ModuleList(encoder_layers)
        self.decoder_layers = nn.ModuleList(decoder_layers)

        self.coef_layer = nn.Conv2d(
            cfg.num_atoms_bottleneck,
            cfg.num_atoms_bottleneck,
            kernel_size=(cfg.block_height, cfg.block_width),
            padding="valid",
            bias=True,
        )
        self.camera_layer = nn.Conv2d(
            cfg.num_atoms_bottleneck,
            1,
            kernel_size=1,
            padding="valid",
            bias=True,
        )

        # Rotation-factorisation head: split bottleneck code -> (camera, structure).
        in_features = cfg.num_atoms_bottleneck * cfg.block_height * cfg.block_width
        out_features = cfg.block_height * cfg.block_width + cfg.num_atoms_bottleneck
        self.rf_layer = nn.Linear(in_features, out_features, bias=True)

    # ------------------------------------------------------------------ blocks
    def forward_encoder(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a 2D observation ``(B, J, 2)`` into the bottleneck code."""
        x = torch.unsqueeze(x, 2)  # (B, J, 1, 2)
        for layer in self.encoder_layers:
            x = torch.relu(layer(x))
        return x  # (B, bottleneck, BLOCK_HEIGHT, BLOCK_WIDTH)

    def forward_rf(self, code: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split a bottleneck code into camera atoms and structure atoms."""
        b = code.shape[0]
        out = self.rf_layer(code.view(b, -1))
        cam_atoms = self.cfg.block_height * self.cfg.block_width
        camera = out[:, :cam_atoms].view(b, self.cfg.block_height, self.cfg.block_width)
        structure = out[:, cam_atoms:].view(b, self.cfg.num_atoms_bottleneck, 1, 1)
        return camera, structure

    @staticmethod
    def orthonormalize_camera(
        raw: torch.Tensor, *, legacy: bool = True
    ) -> torch.Tensor:
        """Keep released-checkpoint behavior; opt in to the correct polar factor.

        Both outputs are orthonormal, but only U @ Vh is the closest block.
        Changing this during inference would change released camera predictions.
        """
        u, _, vh = torch.linalg.svd(raw, full_matrices=False)
        return torch.matmul(u, vh.transpose(-2, -1) if legacy else vh)

    def forward_camera(self, raw_camera: torch.Tensor) -> torch.Tensor:
        xx = raw_camera.contiguous().view(
            -1, self.cfg.block_height, self.cfg.block_width
        )
        return self.orthonormalize_camera(xx)

    def forward_decoder(self, structure_code: torch.Tensor) -> torch.Tensor:
        """Decode a structure code back to a 3D shape ``(B, J, 3)``."""
        d = structure_code
        for layer in self.decoder_layers[:-1]:
            d = torch.relu(layer(d))

        # Final tied layer: reshape the (J, atoms, BLOCK_HEIGHT, 1) weight into a
        # conv filter that maps the code to flattened (J*3) coordinates.
        # NOTE: this two-permute dance must match the original exactly — the
        # second permute is load-bearing (dropping it scrambles the 3D output).
        wht = self.decoder_layers[-1].weight
        out_ch, in_ch, h, w = wht.shape
        wht = wht.permute(2, 3, 1, 0)  # (out,in,h,w) -> (h,w,in,out)
        wht = wht.permute(1, 2, 3, 0)  # (h,w,in,out) -> (w,in,out,h)
        wht = wht.contiguous().view(w, 1, in_ch * out_ch, h)
        wht = wht.contiguous().view(w, 1, in_ch, h * out_ch)
        wht = wht.permute(3, 2, 0, 1)  # -> conv2d filter layout

        d = F.conv2d(d, wht, bias=self.decoder_bias)
        return d.view(-1, self.cfg.num_points, 3)

    # ------------------------------------------------------------------- API
    def lift(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-view lift: 2D keypoints ``(B, J, 2)`` -> ``(shape, camera)``.

        Returns:
            ``shape`` of shape ``(B, J, 3)`` (canonical, up to a global rotation
            and scale) and ``camera`` of shape ``(B, 3, 2)`` (orthonormal
            orthographic projection) such that ``shape @ camera`` reprojects to
            the (normalised) input.
        """
        code = self.forward_encoder(x)
        raw_camera, structure = self.forward_rf(code)
        camera = self.forward_camera(raw_camera)
        shape = self.forward_decoder(structure)
        return shape, camera

    def forward(
        self, x_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Multi-view forward: one shared 3D shape, one camera per view.

        Structure codes from all views are summed before decoding (a single
        common shape observed from ``len(x_list)`` cameras). With a single-element
        list this is identical to :meth:`lift`. Retained for the computational
        multi-view fusion; not needed for single-view inference.

        Prefer :meth:`forward_batched` for one pose from V cameras — it runs the
        encoder/RF/camera heads as a single batched pass instead of a Python loop
        (numerically identical, much faster on CPU). This list form stays for the
        general case where views have independent batch axes.
        """
        codes = [self.forward_encoder(x) for x in x_list]
        rf = [self.forward_rf(c) for c in codes]
        cameras = [self.forward_camera(cam) for cam, _ in rf]
        structure = torch.stack([s for _, s in rf], dim=0).sum(dim=0)
        shape = self.forward_decoder(structure)
        return shape, cameras

    def forward_batched(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Code-sum multi-view for *one* pose seen from V cameras, batched.

        ``x`` is ``(V, J, 2)`` — the V views stacked on the batch axis. The
        encoder, RF split and camera orthonormalisation run once over the whole
        batch; the V structure codes are summed and decoded a single time. This
        is bit-for-bit the same computation as ``forward([x[0], ..., x[V-1]])``
        but avoids the per-view Python loop, so it is far faster on CPU (where
        the loop, not the math, dominated — e.g. the 5-view code-sum lift).

        Returns:
            ``shape`` ``(1, J, 3)`` (the one shared structure) and ``cameras``
            ``(V, 3, 2)`` (one orthographic camera per view).
        """
        code = self.forward_encoder(x)  # (V, bott, BH, BW)
        raw_camera, structure = self.forward_rf(code)  # (V,BH,BW), (V,atoms,1,1)
        cameras = self.forward_camera(raw_camera)  # (V, 3, 2)
        structure = structure.sum(dim=0, keepdim=True)  # (1, atoms, 1, 1)
        shape = self.forward_decoder(structure)  # (1, J, 3)
        return shape, cameras

    # ---------------------------------------------------------------- loading
    def decode_multiview(self, structure_codes: torch.Tensor) -> torch.Tensor:
        """Fuse cached codes ``(B,V,atoms,1,1)`` independently for each body.

        Summation over views is unchanged from the released network. This entry
        point lets callers reuse detection encodings across matching hypotheses.
        """
        if structure_codes.ndim != 5 or structure_codes.shape[1] < 1:
            raise ValueError("expected structure codes (B,V,atoms,1,1)")
        return self.forward_decoder(structure_codes.sum(dim=1))

    def forward_multiview_batch(self, x: torch.Tensor):
        """Reconstruct B independent bodies from ``(B,V,J,2)`` observations."""
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError("expected nonempty (B,V,J,2)")
        b, v, j, _ = x.shape
        raw_camera, codes = self.forward_rf(
            self.forward_encoder(x.reshape(b * v, j, 2))
        )
        cameras = self.forward_camera(raw_camera).reshape(b, v, 3, 2)
        shapes = self.decode_multiview(codes.reshape(b, v, *codes.shape[1:]))
        return shapes, cameras

    @classmethod
    def from_checkpoint(
        cls, path: str, cfg: NRSfMConfig | None = None, map_location: str = "cpu"
    ) -> "NRSfMNet":
        """Build the network and load a checkpoint.

        If ``cfg`` is None the architecture is inferred from the checkpoint's own
        weight shapes (:meth:`NRSfMConfig.from_state_dict`), so *any* compatible
        checkpoint loads regardless of its dims or filename — the released
        ``*_random.pt`` and a properly-trained ``*_fixed.pt`` (or H36M weights)
        all just work. Handles the ``module.`` (DataParallel) prefix and loads
        with ``weights_only=True``. When present, landmark-layout metadata is
        retained for validation by the lifter and training/registration entry points.
        Exact released weights are reindexed from their legacy facial order to
        COCO17; the on-disk tensors and network computation remain unchanged.
        """
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        layout = (
            ckpt.get("layout")
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else None
        )
        if layout is not None and layout not in {"coco17", "h36m17"}:
            raise ValueError(f"unsupported checkpoint landmark layout: {layout}")
        state = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

        cfg = cfg or NRSfMConfig.from_state_dict(state)
        source_order = bundled_joint_order(path)
        if source_order is not None:
            if cfg.num_points != 17 or sorted(source_order) != list(range(17)):
                raise ValueError("invalid bundled checkpoint joint order")
            order = torch.as_tensor(np.argsort(source_order))
            # Reindex both sides of the tied dictionary and its XYZ output bias.
            final = f"decoder_layers.{cfg.num_dictionaries - 1}"
            for key in (
                "encoder_layers.0.weight", f"{final}.weight", f"{final}.bias"
            ):
                state[key] = state[key][order]
            state["decoder_bias"] = (
                state["decoder_bias"].reshape(17, 3)[order].reshape(-1)
            )
            layout = "coco17"
        net = cls(cfg)
        net.joint_layout = layout
        missing, unexpected = net.load_state_dict(state, strict=True)
        if missing or unexpected:  # strict=True already raises, but be explicit
            raise RuntimeError(
                f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        net.flush_subnormal_weights()
        net.eval()
        return net

    @torch.no_grad()
    def flush_subnormal_weights(self) -> int:
        """Zero out subnormal (denormal) weights — a free CPU-latency fix.

        Some released checkpoints carry a large fraction of denormal float32
        weights (``|w| < 1.18e-38``, e.g. the Panoptic ``102_best`` has ~27% of
        params at ~1e-41). Their contribution to any output is numerically zero,
        but x86 conv/FMA falls back to slow microcode on denormals, so a 5-view
        CPU lift was ~5x slower than an identical-architecture clean checkpoint.
        Flushing them to zero is bit-exact on the output and removes the penalty
        regardless of thread count or the process's flush-to-zero mode.

        Returns:
            The number of weights flushed.
        """
        tiny = float(torch.finfo(torch.float32).tiny)
        n = 0
        for p in self.parameters():
            mask = (p.abs() > 0) & (p.abs() < tiny)
            n += int(mask.sum())
            p[mask] = 0.0
        return n
