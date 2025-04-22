import datetime
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from pandas import DataFrame
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from mv_nrsfm.utils.reconstruction import evaluate_reconstruction

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def k_cam_loss(preds: List[torch.Tensor],
               gts: List[torch.Tensor],
               return_mean: bool = True,
               scores: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
    """Calculate the K-CAM loss.

    This function computes a loss based on the Frobenius norm between the predicted and ground truth tensors.
    Optionally, if scores are provided, they are applied element-wise to weight the differences.

    Args:
        preds (List[torch.Tensor]): List of predicted tensors.
        gts (List[torch.Tensor]): List of ground truth tensors.
        return_mean (bool, optional): Whether to return the mean loss. Defaults to True.
        scores (Optional[List[torch.Tensor]], optional): Optional score tensors for weighting. Defaults to None.

    Returns:
        torch.Tensor: The computed K-CAM loss.

    Raises:
        ValueError: If the lengths of preds and gts differ or if scores is provided but its length mismatches.
    """
    if len(preds) != len(gts):
        raise ValueError("Lengths of preds and gts must be the same.")

    if scores is not None and len(scores) != len(preds):
        raise ValueError("Length of scores must match preds and gts when scores is not None.")

    try:
        # Compute weights using Frobenius norm for each ground truth tensor.
        weights = torch.stack([torch.linalg.norm(gt, ord="fro", dim=[-2, -1])
                               for gt in gts], dim=0).sum(dim=0).sum(dim=0)

        # Compute squared error, optionally using scores.
        if scores is None:
            squared_error = torch.stack(
                [torch.linalg.norm(pred - gt, ord="fro", dim=[-2, -1])
                 for pred, gt in zip(preds, gts)], dim=0).sum(dim=0).sum(dim=0)
        else:
            squared_error = torch.stack(
                [torch.linalg.norm(torch.mul((pred - gt), sc[:, :, None].repeat(1, 1, 2)),
                                   ord="fro", dim=[-2, -1])
                 for pred, gt, sc in zip(preds, gts, scores)], dim=0).sum(dim=0).sum(dim=0)

        if return_mean:
            mean_squared_error = (squared_error / weights).mean()
            return mean_squared_error
        else:
            return squared_error / weights

    except Exception as e:
        logger.error(f"Error in k_cam_loss: {e}", exc_info=True)
        raise


class TrainerMMPose:
    """Custom trainer class for MMPose models.

    This trainer handles model training, checkpointing, prediction, and loading for a neural network
    model trained on multi-view pose data.

    Attributes:
        train_loader (Optional[torch.utils.data.DataLoader]): DataLoader for training dataset.
        loss_fn: Loss function for training.
        net (nn.Module): The neural network model.
        optimizer: Optimizer used for training.
        scheduler: Learning rate scheduler.
        num_epochs (int): Total number of training epochs.
        save_each_epoch (int): Frequency of saving checkpoints.
        summary: Configuration object holding training parameters.
        exp_id (str): Unique experiment ID.
        device (torch.device): Device used for training.
    """

    def __init__(self, train_data: Any, net: nn.Module, device: torch.device, cfg: Any) -> None:
        """
        Initialize the TrainerMMPose.

        Args:
            train_data (torch.utils.data.Dataset): Training dataset.
            net (nn.Module): Neural network model.
            device (torch.device): Device for training.
            cfg (object): Configuration parameters with attributes:
                - batch_size, num_workers, learning_rate, explr_gamma, num_epochs,
                  save_each_epoch, num_atoms, num_atoms_bottleneck, num_dictionaries,
                  use_multigpu.
        """
        try:
            if train_data:
                self.train_loader = torch.utils.data.DataLoader(
                    train_data, shuffle=False, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
            else:
                self.train_loader = None

            self.loss_fn = k_cam_loss
            self.net = net
            self.optimizer = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, weight_decay=1e-05)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=cfg.explr_gamma)
            self.num_epochs = cfg.num_epochs
            self.save_each_epoch = cfg.save_each_epoch
            self.summary = cfg
            dt = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
            exp_id = f"pannoptic_atoms{cfg.num_atoms}_bottleneck{cfg.num_atoms_bottleneck}_dic{cfg.num_dictionaries}_LR{cfg.learning_rate}_gamma{cfg.explr_gamma}_{dt}"
            self.exp_id = exp_id
            self.device = device
            print(f"Selected device: {device}")
            self.net.to(device)

            if cfg.use_multigpu:
                self.net = nn.DataParallel(self.net)
                print("Training on Multiple GPUs")
            else:
                print("Training on a Single GPU or CPU")
        except Exception as e:
            logger.error(f"Error initializing TrainerMMPose: {e}", exc_info=True)
            raise

    def prepare_checkpoint_folder(self, checkpoints_path: str = "../checkpoints/") -> str:
        """Prepare the checkpoint folder for saving model checkpoints.

        Args:
            checkpoints_path (str, optional): Base path for checkpoints. Defaults to "../checkpoints/".

        Returns:
            str: Absolute path to the checkpoint folder.
        """
        try:
            checkpoint_folder = os.path.join(os.path.abspath(checkpoints_path), self.exp_id)
            if not os.path.exists(checkpoint_folder):
                os.makedirs(checkpoint_folder)
            return checkpoint_folder
        except Exception as e:
            logger.error(f"Error preparing checkpoint folder: {e}", exc_info=True)
            raise

    def train_epoch(self) -> float:
        """Train the model for one epoch.

        Returns:
            float: Mean loss for the epoch.
        """
        self.net.train()
        total_loss: List[float] = []
        for data in self.train_loader:
            try:
                # Assume data contains measurements, unused placeholders, and scores.
                measurements, _, scores = data
                measurements = [m.to(self.device) for m in measurements]
                scores = [s.to(self.device) for s in scores]

                shapes, cameras = self.net(measurements)
                loss = self.loss_fn([shapes @ camera for camera in cameras], measurements, scores=scores)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss.append(loss.item())
            except Exception as e:
                logger.error(f"Error in training loop: {e}", exc_info=True)
                raise
        self.scheduler.step()
        mean_epoch_loss = float(np.mean(total_loss))
        return mean_epoch_loss

    def train(self, checkpoint_path: Optional[str] = None) -> None:
        """Train the model over all epochs.

        Args:
            checkpoint_path (Optional[str], optional): Path to a checkpoint to resume training from.
        """
        try:
            log_path = os.path.join("../checkpoints/", self.exp_id)
            summary_writer = SummaryWriter(log_dir=log_path)
            if checkpoint_path is None:
                training_loss_history = {'train_loss': []}
                start_epoch = 0
            else:
                start_epoch, training_loss_history = self.load(checkpoint_path)

            for epoch in range(start_epoch, self.num_epochs):
                train_total_loss = self.train_epoch()
                training_loss_history['train_loss'].append(train_total_loss)
                summary_writer.add_scalar("Loss_Train/Total", train_total_loss, epoch)
                train_lr = self.scheduler.get_last_lr()[0]
                summary_writer.add_scalar("LR/Train", train_lr, epoch)

                if epoch % self.save_each_epoch == 0:
                    self.save(epoch, training_loss_history)
                    logger.info("LR: %s", self.scheduler.get_last_lr())

                logger.info("EPOCH %d/%d \t Train Loss: %f", epoch + 1, self.num_epochs, train_total_loss)
                # (Validation code could be added here)

            logger.info("Finished Training")
            self.save(epoch, training_loss_history)
        except Exception as e:
            logger.error(f"An error occurred during training: {e}", exc_info=True)
            raise

    def predict_mmpose(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Perform inference on a batch from the training loader.

        Returns:
            Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]: A tuple of:
                - predictions: List of dictionaries with keys 'pred3d', 'predCameras', 'predLosses', 'predProjs'.
                - inputs: List of dictionaries with keys 'points2d', 'orig_points_2d'.
        """
        predictions: List[Dict[str, Any]] = []
        inputs: List[Dict[str, Any]] = []
        try:
            for data in self.train_loader:
                proj_list, orig_list, score_list = data
                measurements = [m.to(self.device) for m in proj_list]
                scores = [s.to(self.device) for s in score_list]

                pred3d, cameras = self.net(measurements)
                pred_projs = [pred3d @ camera for camera in cameras]

                with torch.no_grad():
                    losses = [self.loss_fn([proj], [mea], return_mean=False)
                              for proj, mea, _ in zip(pred_projs, measurements, score_list)]

                pred3d_np = pred3d.detach().cpu().numpy()
                predCameras_np = np.asarray([camera.detach().cpu().numpy() for camera in cameras])
                predProjs_np = np.asarray([proj.detach().cpu().numpy() for proj in pred_projs])
                losses_np = np.asarray([loss.detach().cpu().numpy() for loss in losses])

                for i in range(len(data[0])):
                    predictions.append({
                        'pred3d': pred3d_np[i],
                        'predCameras': predCameras_np[i],
                        'predLosses': losses_np[i],
                        'predProjs': predProjs_np[i]
                    })

                proj_np = np.asarray([p.numpy() for p in proj_list])
                orig_proj_np = np.asarray([p.numpy() for p in orig_list])
                for i in range(len(data[0])):
                    inputs.append({
                        'points2d': proj_np[:, i],
                        'orig_points_2d': orig_proj_np[:, i]
                    })
        except Exception as e:
            logger.error(f"Error during prediction: {e}", exc_info=True)
            raise
        return predictions, inputs

    def eval(self, single_camera_inference: bool = True) -> Tuple[DataFrame, Dict[str, Any]]:
        """Evaluate the model's reconstruction performance.

        Args:
            single_camera_inference (bool, optional): Whether to use single-camera inference. Defaults to True.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: A tuple with a DataFrame of error metrics and a detailed results dictionary.
        """
        logger.info("Starting evaluation...")
        try:
            predictions, inputs = self.predict_mmpose()
            result = evaluate_reconstruction(predictions, inputs)
            logger.info("Evaluation successful.")
        except Exception as e:
            logger.error(f"An error occurred during evaluation: {e}", exc_info=True)
            raise
        return result

    def save(self, epoch: int, train_loss: Dict[str, List[float]]) -> str:
        """Save the model checkpoint.

        Args:
            epoch (int): Current epoch.
            train_loss (dict): Training loss history.

        Returns:
            str: Path to the saved checkpoint.
        """
        try:
            self.checkpoint_folder = self.prepare_checkpoint_folder()
            checkpoint_path = os.path.join(self.checkpoint_folder, f'{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'exp_id': self.exp_id,
                'loss': train_loss,
                'save_each_epoch': self.save_each_epoch,
                'num_epochs': self.num_epochs
            }, checkpoint_path)
            logger.info("Checkpoint saved: %s", checkpoint_path)
            return checkpoint_path
        except Exception as e:
            logger.error(f"An error occurred during model saving: {e}", exc_info=True)
            raise

    def load(self, checkpoint_path: str, load_all: bool = True) -> Union[Tuple[int, Dict[str, Any]], None]:
        """Load a checkpoint.

        Args:
            checkpoint_path (str): Path to the checkpoint file.
            load_all (bool): If True, load all training state. Otherwise, load only model state.

        Returns:
            Union[Tuple[int, Dict[str, Any]], None]: If load_all is True, returns (epoch, loss); otherwise, None.
        """
        try:
            checkpoint = torch.load(checkpoint_path)
            if load_all:
                self.exp_id = checkpoint['exp_id']
                self.save_each_epoch = checkpoint['save_each_epoch']
                self.num_epochs = checkpoint['num_epochs']
                self.net.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                if self.scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                epoch = checkpoint['epoch']
                loss = checkpoint['loss']
                return epoch, loss
            else:
                self.net.load_state_dict(checkpoint['model_state_dict'])
                return None
        except Exception as e:
            logger.error(f"An error occurred during model loading: {e}", exc_info=True)
            raise

    def load_rem(self, checkpoint_path: str) -> None:
        """Load a checkpoint restoring only the model and optimizer states.

        Args:
            checkpoint_path (str): Path to the checkpoint file.
        """
        try:
            checkpoint = torch.load(checkpoint_path)
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("Model loaded (excluding scheduler).")
        except Exception as e:
            logger.error(f"An error occurred during model loading (excluding scheduler): {e}", exc_info=True)
            raise
