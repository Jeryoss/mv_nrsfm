import logging
from typing import Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NrsfmNet(nn.Module):
    """Non-Rigid Structure from Motion (NRSfM) network for single pose estimation.

    This model implements an encoder–decoder architecture to recover 3D structure
    from 2D keypoints using learned convolutional dictionaries. It also estimates camera
    parameters via a dedicated camera layer.

    Attributes:
        cfg: A configuration object that contains model parameters.
        channels: List of channel sizes for each convolutional block.
        weights: List of learned weight parameters used by the encoder/decoder.
        decoder_bias: Bias parameter for the final decoder convolution.
        encoder_layers: ModuleList of convolutional layers used for encoding.
        decoder_layers: ModuleList of convolutional layers used for decoding.
        coef_layer: Convolutional layer for aggregating features.
        camera_layer: Convolutional layer for estimating camera parameters.
    """

    def __init__(self, cfg: Any) -> None:
        """
        Args:
            cfg: A configuration object with the following attributes:
                 - exp_atom_decrease (bool): Whether to decrease atoms exponentially.
                 - num_points (int): Number of keypoints.
                 - num_atoms (int): Initial number of atoms.
                 - num_dictionaries (int): Number of dictionary layers.
                 - num_atoms_bottleneck (int): Number of atoms at the bottleneck.
                 - BLOCK_HEIGHT (int): Block height used in convolutions.
                 - BLOCK_WIDTH (int): Block width used in convolutions.
        """
        super(NrsfmNet, self).__init__()
        self.cfg = cfg

        # Determine the channels for each convolutional block.
        if cfg.exp_atom_decrease:
            self.channels = [cfg.num_points] + [int(cfg.num_atoms / (2 ** f))
                                                for f in range(cfg.num_dictionaries)]
            assert self.channels[-1] == cfg.num_atoms_bottleneck
        else:
            self.channels = [cfg.num_points] + np.linspace(
                cfg.num_atoms,
                cfg.num_atoms_bottleneck,
                cfg.num_dictionaries - 1
            ).astype(np.int64).tolist()

        # Initialize weights for encoder/decoder layers.
        self.weights: List[torch.nn.Parameter] = []
        for l, (inp_ch, out_ch) in enumerate(zip(self.channels[:-1], self.channels[1:])):
            if l == 0:
                weight = nn.Parameter(torch.randn(inp_ch, out_ch, cfg.BLOCK_HEIGHT, 1))
            else:
                weight = nn.Parameter(torch.randn(inp_ch, out_ch, 1, 1))
            init.kaiming_uniform_(weight.data)
            self.weights.append(weight)

        self.decoder_bias = nn.Parameter(torch.randn(cfg.BLOCK_HEIGHT * self.channels[0]))

        # Build encoder and decoder layers.
        encoder_layers = []
        decoder_layers = []
        for w in self.weights:
            # Create encoder layer with given weight.
            enc = nn.ConvTranspose2d(in_channels=w.shape[0],
                                     out_channels=w.shape[1],
                                     kernel_size=(w.shape[2], w.shape[3]),
                                     stride=1, padding=0)
            enc.weight = w
            encoder_layers.append(enc)

            # Create decoder layer with shared weights.
            dec = nn.Conv2d(in_channels=w.shape[1],
                            out_channels=w.shape[0],
                            kernel_size=1, stride=1, padding=0)
            dec.weight = w
            decoder_layers.append(dec)
        decoder_layers.reverse()  # Reverse order for decoder.

        self.encoder_layers = nn.ModuleList(encoder_layers)
        self.decoder_layers = nn.ModuleList(decoder_layers)

        self.coef_layer = nn.Conv2d(in_channels=cfg.num_atoms_bottleneck,
                                    out_channels=cfg.num_atoms_bottleneck,
                                    kernel_size=(cfg.BLOCK_HEIGHT, cfg.BLOCK_WIDTH),
                                    stride=1, padding='valid', bias=True)
        self.camera_layer = nn.Conv2d(in_channels=cfg.num_atoms_bottleneck,
                                      out_channels=1,
                                      kernel_size=1, stride=1, padding='valid',
                                      bias=True)

    def forward_encoder(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes the input tensor through a series of transposed convolution layers.

        Args:
            x: Input tensor of shape (batch_size, num_points).

        Returns:
            Encoded tensor with additional spatial dimensions.
        """
        try:
            x = torch.unsqueeze(x, 2)  # Add spatial dimension.
            for encoder_layer in self.encoder_layers:
                x = torch.relu(encoder_layer(x))
        except Exception as e:
            logger.error(f"Error in forward_encoder: {e}", exc_info=True)
            raise
        return x

    def forward_decoder(self, d: torch.Tensor) -> torch.Tensor:
        """Decodes the aggregated latent representation back to a 3D pose.

        Args:
            d: Input tensor from the aggregation layer.

        Returns:
            Decoded tensor reshaped as (batch_size, num_points, 3).
        """
        try:
            # Apply all decoder layers except the last one.
            for decoder_layer in self.decoder_layers[:-1]:
                d = torch.relu(decoder_layer(d))

            # Prepare the last layer's weight for convolution.
            wht = self.decoder_layers[-1].weight
            out_ch, in_ch, h, w = wht.shape

            # Permute and reshape weight tensor to match expected conv2d filter shape.
            wht = wht.permute(2, 3, 1, 0).contiguous()  # From (out_ch, in_ch, h, w) to (h, w, in_ch, out_ch)
            wht = wht.view(w, 1, in_ch * out_ch, h)
            wht = wht.view(w, 1, in_ch, h * out_ch)
            wht = wht.permute(3, 2, 0, 1).contiguous()  # Final shape for conv2d filter.

            # Apply convolution with the prepared weight and decoder bias.
            d = F.conv2d(d, wht, bias=self.decoder_bias, stride=1, padding=0)
            d = d.view(-1, self.cfg.num_points, 3)
        except Exception as e:
            logger.error(f"Error in forward_decoder: {e}", exc_info=True)
            raise
        return d

    def forward_camera(self, x: torch.Tensor) -> torch.Tensor:
        """Estimates the camera parameters for the input tensor.

        Args:
            x: Input tensor from the encoder.

        Returns:
            Tensor of camera parameters with shape (-1, BLOCK_HEIGHT, BLOCK_WIDTH)
            after enforcing orthonormality using SVD.
        """
        try:
            cameras = self.camera_layer(x)
            cameras = cameras.view(-1, self.cfg.BLOCK_HEIGHT, self.cfg.BLOCK_WIDTH)

            # Compute SVD and reconstruct an orthonormal camera matrix.
            U, _, Vh = torch.linalg.svd(cameras, full_matrices=False)
            cameras = torch.matmul(U, Vh.transpose(-2, -1))
        except Exception as e:
            logger.error(f"Error in forward_camera: {e}", exc_info=True)
            raise
        return cameras

    def forward(self, x_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Performs the forward pass for a list of inputs (from multiple views).

        Args:
            x_list: List of input tensors from different views,
                    each of shape (batch_size, num_points).

        Returns:
            A tuple containing:
                - d: Decoded 3D pose tensor of shape (batch_size, num_points, 3).
                - cameras: List of camera parameter tensors for each view.
        """
        try:
            # Process each view through the encoder.
            encoded_list = [self.forward_encoder(x) for x in x_list]
            cameras = [self.forward_camera(x) for x in encoded_list]

            # Aggregate the encoded features from all views.
            aggregated = torch.stack(encoded_list, dim=0).sum(dim=0)
            aggregated = self.coef_layer(aggregated)
            d = self.forward_decoder(aggregated)
        except Exception as e:
            logger.error(f"Error in forward: {e}", exc_info=True)
            raise
        return d, cameras


class MultiNrsfmNet(NrsfmNet):
    """Extension of NrsfmNet for handling multiple inputs.

    This model does not modify the core functionality but inherits the architecture
    from NrsfmNet.
    """

    def __init__(self, cfg: Any) -> None:
        """
        Args:
            cfg: A configuration object with model parameters.
        """
        try:
            super(MultiNrsfmNet, self).__init__(cfg)
        except Exception as e:
            logger.error(f"Error in Multi_Nrsfm_Net __init__: {e}", exc_info=True)
            raise

    def forward(self, x_list: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Performs the forward pass for multiple input tensors.

        Args:
            x_list: List of input tensors from different views.

        Returns:
            A tuple containing:
                - d: Decoded 3D pose tensor.
                - cameras: List of camera parameter tensors for each view.
        """
        try:
            encoded_list = [self.forward_encoder(x) for x in x_list]
            cameras = [self.forward_camera(x) for x in encoded_list]

            aggregated = self.coef_layer(torch.stack(encoded_list, dim=0).sum(dim=0))
            d = self.forward_decoder(aggregated)
        except Exception as e:
            logger.error(f"Error in Multi_Nrsfm_Net forward: {e}", exc_info=True)
            raise
        return d, cameras


class MultiRfNrsfmNet(NrsfmNet):
    """Extension of NrsfmNet with an additional Rotation Factorization (RF) layer.

    This model applies a linear layer to factorize the aggregated latent representation
    into camera-related atoms and structure-related atoms.
    """

    def __init__(self, cfg: Any) -> None:
        """
        Args:
            cfg: A configuration object with model parameters.
        """
        try:
            super(MultiRfNrsfmNet, self).__init__(cfg)
            in_features = cfg.num_atoms_bottleneck * cfg.BLOCK_HEIGHT * cfg.BLOCK_WIDTH
            out_features = cfg.BLOCK_HEIGHT * cfg.BLOCK_WIDTH + cfg.num_atoms_bottleneck
            self.rf_layer = nn.Linear(in_features=in_features, out_features=out_features, bias=True)
        except Exception as e:
            logger.error(f"Error in Multi_RF_Nrsfm_Net __init__: {e}", exc_info=True)
            raise

    def forward_camera(self, cameras: torch.Tensor, return_UV: bool = False) -> torch.Tensor:
        """Calculates camera parameters with an option to return additional SVD outputs.

        Args:
            cameras: Input tensor for camera estimation.
            return_UV: Whether to return additional U and V^T matrices.

        Returns:
            If return_UV is False:
                Tensor of camera parameters.
            Else:
                Tuple of tensors (cameras, xx, V) where xx is the reshaped input and V is V^T.
        """
        try:
            xx = cameras.contiguous().view(-1, self.cfg.BLOCK_HEIGHT, self.cfg.BLOCK_WIDTH)
            U, _, Vh = torch.linalg.svd(xx, full_matrices=False)
            cameras_out = torch.matmul(U, Vh.transpose(-2, -1))
            if return_UV:
                return cameras_out, xx, Vh.transpose(-2, -1)
            else:
                return cameras_out
        except Exception as e:
            logger.error(f"Error in forward_camera (Multi_RF_Nrsfm_Net): {e}", exc_info=True)
            raise

    def forward_rf(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the rotation factorization layer to the input tensor.

        Args:
            x: Input tensor from the encoder.

        Returns:
            A tuple containing:
                - Camera atoms reshaped to (batch_size, BLOCK_HEIGHT, BLOCK_WIDTH).
                - Structure atoms reshaped to (batch_size, num_atoms_bottleneck, 1, 1).
        """
        try:
            batch_size = x.shape[0]
            x_flat = x.view(batch_size, -1)
            rf_out = self.rf_layer(x_flat)
            camera_atoms = self.cfg.BLOCK_HEIGHT * self.cfg.BLOCK_WIDTH
            cam_out = rf_out[:, :camera_atoms].view(batch_size,
                                                    self.cfg.BLOCK_HEIGHT,
                                                    self.cfg.BLOCK_WIDTH)
            struct_out = rf_out[:, camera_atoms:].view(batch_size,
                                                       self.cfg.num_atoms_bottleneck,
                                                       1,
                                                       1)
            return cam_out, struct_out
        except Exception as e:
            logger.error(f"Error in forward_rf: {e}", exc_info=True)
            raise

    def forward(self, x_list: List[torch.Tensor], return_repr: bool = False
                ) -> Tuple[torch.Tensor, List[torch.Tensor]] or Tuple[
        torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Performs the forward pass with rotation factorization for multiple views.

        Args:
            x_list: List of input tensors from different views.
            return_repr: If True, also return the intermediate encoded representations.

        Returns:
            If return_repr is False:
                A tuple containing:
                    - d: Decoded 3D pose tensor.
                    - cameras: List of camera parameter tensors.
            If return_repr is True:
                A tuple containing:
                    - d: Decoded 3D pose tensor.
                    - cameras: List of camera parameter tensors.
                    - x_list: List of intermediate encoder outputs.
        """
        try:
            encoded_list = [self.forward_encoder(x) for x in x_list]
            cd = [self.forward_rf(x) for x in encoded_list]
            # Each element in cd is a tuple: (camera atoms, structure atoms)
            cameras = [self.forward_camera(c, return_UV=False) for c, _ in cd]
            # Sum the structure atoms from all views.
            d_aggregated = torch.stack([d for _, d in cd], dim=0).sum(dim=0)
            d = self.forward_decoder(d_aggregated)

            if return_repr:
                return d, cameras, encoded_list
            else:
                return d, cameras
        except Exception as e:
            logger.error(f"Error in Multi_RF_Nrsfm_Net forward: {e}", exc_info=True)
            raise
