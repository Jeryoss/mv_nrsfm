import datetime
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from mv_nrsfm.utils.human.h36m import H36M
from mv_nrsfm.utils.reconstruction import evaluate_reconstruction

# Configure multiprocessing and logging
torch.multiprocessing.set_sharing_strategy('file_system')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def k_cam_loss(preds: List[torch.Tensor],
               gts: List[torch.Tensor],
               n_cams: int,
               alpha: float = 0.8) -> torch.Tensor:
    """Custom loss to handle multi-view and single-view conditions.

    Computes a combination of multi-view reprojection loss and a single-view loss
    (using a randomly selected camera) as a weighted sum.

    Args:
        preds (List[torch.Tensor]): Predicted 3D poses, each tensor of shape (batch_size, num_joints, 3).
        gts (List[torch.Tensor]): Ground truth 2D poses, each tensor of shape (batch_size, num_joints, 2).
        n_cams (int): Number of cameras used in the training batch.
        alpha (float, optional): Weighting factor for the multi-view loss. Defaults to 0.8.

    Returns:
        torch.Tensor: The scalar total loss.
    """
    try:
        # Multi-View Reprojection Loss (sum over all cameras)
        weights = torch.stack([torch.linalg.norm(gt, ord="fro", dim=(-2, -1)) for gt in gts], dim=0).sum(dim=0)
        multi_view_loss = torch.stack(
            [torch.linalg.norm(pred - gt, ord="fro", dim=(-2, -1)) for pred, gt in zip(preds, gts)],
            dim=0).sum(dim=0) / weights

        # Single-View (Random Dropout) Loss: randomly select one camera index
        idx = np.random.randint(0, n_cams)
        single_view_loss = torch.linalg.norm(preds[idx] - gts[idx], ord="fro", dim=(-2, -1)).mean()

        # Combine the losses
        total_loss = alpha * multi_view_loss + (1 - alpha) * single_view_loss
        return total_loss.mean()
    except Exception as e:
        logger.error(f"Error in loss function: {e}", exc_info=True)
        raise


def calculate_jointwise_distance(predictions_array: np.ndarray,
                                 ground_truth_array: np.ndarray) -> float:
    """Calculate the average Euclidean distance between corresponding 3D joint positions.

    Args:
        predictions_array (np.ndarray): Predicted 3D points of shape (N, 3) or (num_samples, 3).
        ground_truth_array (np.ndarray): Ground truth 3D points of the same shape.

    Returns:
        float: The average Euclidean distance between corresponding joints.
    """
    try:
        error_array = np.zeros(len(predictions_array))
        for idx, (gt, pred) in enumerate(zip(ground_truth_array, predictions_array)):
            error_array[idx] = np.linalg.norm(pred - gt)
        error = float(np.mean(error_array))
        logger.debug("Successfully calculated jointwise distance.")
        return error
    except Exception as e:
        logger.error(f"Failed to calculate jointwise distance: {e}", exc_info=True)
        raise


class Trainer:
    """Trainer class to handle the training and evaluation of the model.

    This class loads the training and test data, sets up the optimizer and learning rate scheduler,
    and provides methods for training one epoch, validating, and evaluating the reconstruction error.

    Attributes:
        train_data: The training dataset.
        test_data: The testing dataset.
        net: The neural network model.
        device: The device (CPU or GPU) used for training.
        cfg: Configuration parameters.
        checkpoints_dir: Directory for saving model checkpoints.
        scheduler: The learning rate scheduler.
        optimizer: The optimizer.
        train_loader: DataLoader for the training dataset.
        test_loader: DataLoader for the testing dataset.
        exp_id: Unique experiment identifier.
        summary: Dictionary summarizing key configuration parameters.
    """

    def __init__(self,
                 train_data: Any,
                 test_data: Any,
                 net: nn.Module,
                 device: torch.device,
                 cfg: Dict[str, Any],
                 checkpoints_dir: str = "./checkpoints/",
                 learning_scheduler: str = "step") -> None:
        """
        Initialize the Trainer.

        Args:
            train_data (Dataset): The training dataset.
            test_data (Dataset): The testing dataset.
            net (nn.Module): The neural network model.
            device (torch.device): Device for training.
            cfg (dict): Configuration parameters.
            checkpoints_dir (str, optional): Directory to save checkpoints. Defaults to "./checkpoints/".
            learning_scheduler (str, optional): Scheduler type. Defaults to "step".
        """
        self.loss_fn = k_cam_loss
        self.net = net
        self.checkpoints_dir = checkpoints_dir

        # Set configuration parameters
        self.learning_rate = cfg.learning_rate
        self.num_epochs = cfg.num_epochs
        self.save_each_epoch = cfg.save_each_epoch
        self.batch_size = cfg.batch_size
        self.num_atoms = cfg.num_atoms
        self.num_atoms_bottleneck = cfg.num_atoms_bottleneck
        self.num_dictionaries = cfg.num_dictionaries
        self.BLOCK_HEIGHT = cfg.BLOCK_HEIGHT
        self.BLOCK_WIDTH = cfg.BLOCK_WIDTH
        self.num_points = cfg.num_points
        self.num_workers = cfg.num_workers
        self.n_cams = cfg.n_cams
        self.explr_gamma = cfg.explr_gamma
        self.step_size = cfg.step_size
        self.use_multigpu = cfg.use_multigpu

        # Create DataLoaders for training and testing
        self.train_loader = torch.utils.data.DataLoader(train_data, shuffle=True, batch_size=self.batch_size,
                                                        num_workers=self.num_workers)
        logger.debug("Train loader length: %s", len(self.train_loader))
        self.test_loader = torch.utils.data.DataLoader(test_data, batch_size=self.batch_size,
                                                       num_workers=self.num_workers)
        logger.debug("Test loader length: %s", len(self.test_loader))
        self.device = device
        logger.info("Selected device: %s", device)

        # Set optimizer and learning rate scheduler
        self.optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate, weight_decay=1e-05)
        if learning_scheduler == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=self.step_size,
                                                             gamma=self.explr_gamma)
        elif learning_scheduler == "exponential":
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=self.explr_gamma)
        elif learning_scheduler == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.num_epochs,
                                                                        eta_min=0)
        elif learning_scheduler == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1,
                                                                        patience=10, verbose=True,
                                                                        threshold=0.0001, threshold_mode='rel',
                                                                        cooldown=0, min_lr=0, eps=1e-08)
        elif learning_scheduler == "cyclic":
            self.scheduler = torch.optim.lr_scheduler.CyclicLR(self.optimizer, base_lr=0.0001, max_lr=0.01,
                                                               step_size_up=2000, mode='triangular',
                                                               gamma=1.0, cycle_momentum=True,
                                                               base_momentum=0.8, max_momentum=0.9)
        elif learning_scheduler == "onecycle":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer, max_lr=0.01, epochs=self.num_epochs,
                                                                 steps_per_epoch=len(self.train_loader), pct_start=0.3,
                                                                 anneal_strategy='cos', cycle_momentum=True,
                                                                 base_momentum=0.85, max_momentum=0.95,
                                                                 div_factor=25.0, final_div_factor=10000.0)
        elif learning_scheduler == "cosineannealing":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10,
                                                                                  T_mult=2, eta_min=0)
        elif learning_scheduler == "none":
            self.scheduler = None
        else:
            raise ValueError("Invalid learning scheduler")

        # Save key configuration parameters for logging and experiment tracking.
        self.summary = {
            "num_epochs": self.num_epochs,
            "save_each_epoch": self.save_each_epoch,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "num_atoms": self.num_atoms,
            "num_atoms_bottleneck": self.num_atoms_bottleneck,
            "num_dictionaries": self.num_dictionaries,
            "BLOCK_HEIGHT": self.BLOCK_HEIGHT,
            "BLOCK_WIDTH": self.BLOCK_WIDTH,
            "num_points": self.num_points,
            "num_workers": self.num_workers,
            "n_cams": self.n_cams,
            "explr_gamma": self.explr_gamma
        }

        dt = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        exp_id = f"{self.summary['n_cams']}_cameras_pannoptic_atoms{self.summary['num_atoms']}_bottleneck{self.summary['num_atoms_bottleneck']}_dic{self.summary['num_dictionaries']}_LR{self.summary['learning_rate']}_gamma{self.summary['explr_gamma']}_{dt}"
        self.exp_id = exp_id

        self.net.to(device)
        if self.use_multigpu:
            self.net = nn.DataParallel(self.net)
            logger.info("Training on multiple GPUs.")

    def prepare_checkpoint_folder(self) -> None:
        """Prepare the folder for saving checkpoints."""
        self.checkpoint_dir = os.path.join(self.checkpoints_dir, self.exp_id)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def train_epoch(self) -> float:
        """Train the model for one epoch.

        Returns:
            float: The average training loss for the epoch.
        """
        self.net.train()
        train_loss: List[float] = []
        for data in self.train_loader:
            try:
                if isinstance(self.train_loader.dataset, H36M):
                    measurements, _, _ = data
                else:
                    measurements, _, _, _, _, _, _, _ = data

                measurements = [measurement.to(self.device) for measurement in measurements]
                shapes, cameras = self.net(measurements)
                loss = self.loss_fn([shapes @ camera for camera in cameras], measurements, self.n_cams)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                train_loss.append(loss.detach().cpu().numpy())
            except Exception as e:
                logger.error(f"Error in training loop: {e}", exc_info=True)
                raise
        if self.scheduler is not None:
            self.scheduler.step()
        return float(np.mean(train_loss))

    def val_epoch(self) -> float:
        """Validate the model for one epoch.

        Returns:
            float: The average validation loss for the epoch.
        """
        self.net.eval()
        val_loss: List[float] = []
        for data in self.test_loader:
            try:
                if isinstance(self.test_loader.dataset, H36M):
                    measurements, _, _ = data
                else:
                    measurements, _, _, _, _, _, _, _ = data

                measurements = [measurement.to(self.device) for measurement in measurements]
                shapes, cameras = self.net(measurements)
                with torch.no_grad():
                    loss = self.loss_fn([shapes @ camera for camera in cameras], measurements, self.n_cams)
                    val_loss.append(loss.detach().cpu().numpy())
            except Exception as e:
                logger.error(f"Error in validation loop: {e}", exc_info=True)
                raise
        return float(np.mean(val_loss))

    def calculate_error(self, data: Dict[str, Any]) -> float:
        """Calculate the average jointwise error between predicted and ground truth 3D poses.

        Args:
            data (dict): Dictionary containing 'shapes_procrustes', 'scales', and 'groundtruth'.

        Returns:
            float: The mean jointwise Euclidean distance error.
        """
        try:
            error_list: List[float] = []
            for index in range(len(data["shapes_procrustes"])):
                pred = data["shapes_procrustes"][index] * data["scales"][index][0]
                gt = data["groundtruth"][index][0] * data["scales"][index][0]
                error = calculate_jointwise_distance(pred, gt)
                error_list.append(error)
            return float(np.mean(np.asarray(error_list)))
        except Exception as e:
            logger.error(f"Error in calculate_error: {e}", exc_info=True)
            raise

    def train(self, checkpoint_path: Optional[str] = None) -> Tuple[float, SummaryWriter]:
        """Train the model over all epochs and log progress.

        Args:
            checkpoint_path (Optional[str], optional): Path to a checkpoint for resuming training. Defaults to None.

        Returns:
            Tuple[float, SummaryWriter]: The best jointwise error and the TensorBoard SummaryWriter.
        """
        best_error = 20.0
        try:
            log_path = os.path.join(self.checkpoints_dir, self.exp_id)
            summaryWriter = SummaryWriter(log_dir=log_path)
            if checkpoint_path is None:
                diz_loss = {'train_loss': []}
                start_epoch = 0
            else:
                start_epoch, diz_loss = self.load(checkpoint_path)

            for epoch in tqdm(range(start_epoch, self.num_epochs), desc="Training Epochs"):
                train_loss = self.train_epoch()
                diz_loss['train_loss'].append(train_loss)
                summaryWriter.add_scalar("Loss/Train", train_loss, epoch)
                train_lr = self.scheduler.get_last_lr()[0] if self.scheduler is not None else self.learning_rate
                summaryWriter.add_scalar("LR/Train", train_lr, epoch)

                if epoch % self.save_each_epoch == 0 and epoch > 0:
                    self.save(epoch, diz_loss)

                logger.info("Epoch %d: LR: %s, Train Loss: %f", epoch + 1,
                            self.scheduler.get_last_lr() if self.scheduler is not None else train_lr, train_loss)
                val_loss = self.val_epoch()
                logger.info("Epoch %d/%d \t Train Loss: %f \t Val Loss: %f", epoch + 1, self.num_epochs, train_loss,
                            val_loss)
                summaryWriter.add_scalar("Loss/Validation", val_loss, epoch)

                if epoch % 1 == 0:
                    dataframe, data = self.eval()
                    joint_distance_error = self.calculate_error(data)
                    logger.info("Multi View Joint Distance Error: %f", joint_distance_error)
                    summaryWriter.add_scalar("Multi View Joint Distance Error", joint_distance_error, epoch)

            logger.info("Finished Training")
            self.save(epoch, diz_loss)

            dataframe, data = self.eval()
            joint_distance_error = self.calculate_error(data)
            df_error_2d = dataframe['error_2d'].describe().to_dict()
            df_error_3d = dataframe['error_3d'].describe().to_dict()
            df_error_abs = dataframe['error_abs'].describe().to_dict()
            summaryWriter.add_hparams(
                {
                    'batch_size': self.summary['batch_size'],
                    'num_epochs': self.num_epochs,
                    'num_atoms': self.summary['num_atoms'],
                    'num_atoms_bottleneck': self.summary['num_atoms_bottleneck'],
                    'num_dictionaries': self.summary['num_dictionaries'],
                    'BLOCK_HEIGHT': self.summary['BLOCK_HEIGHT'],
                    'BLOCK_WIDTH': self.summary['BLOCK_WIDTH'],
                    'num_points': self.summary['num_points'],
                    'num_workers': self.summary['num_workers'],
                    'n_cams': self.summary['n_cams'],
                    'learning_rate': self.summary['learning_rate'],
                    'explr_gamma': self.summary['explr_gamma']
                },
                {
                    'hparam/error_2d_count': df_error_2d['count'],
                    'hparam/error_2d_mean': df_error_2d['mean'],
                    'hparam/error_3d_count': df_error_3d['count'],
                    'hparam/error_3d_mean': df_error_3d['mean'],
                    'hparam/error_abs_count': df_error_abs['count'],
                    'hparam/error_abs_mean': df_error_abs['mean'],
                    'hparam/error_2d_std': df_error_2d['std'],
                    'hparam/error_2d_min': df_error_2d['min'],
                    'hparam/error_2d_max': df_error_2d['max'],
                    'hparam/error_2d_25p': df_error_2d['25%'],
                    'hparam/error_2d_50p': df_error_2d['50%'],
                    'hparam/error_2d_75p': df_error_2d['75%'],
                    'hparam/error_3d_std': df_error_3d['std'],
                    'hparam/error_3d_min': df_error_3d['min'],
                    'hparam/error_3d_max': df_error_3d['max'],
                    'hparam/error_3d_25p': df_error_3d['25%'],
                    'hparam/error_3d_50p': df_error_3d['50%'],
                    'hparam/error_3d_75p': df_error_3d['75%'],
                    'hparam/error_abs_std': df_error_abs['std'],
                    'hparam/error_abs_min': df_error_abs['min'],
                    'hparam/error_abs_max': df_error_abs['max'],
                    'hparam/error_abs_25p': df_error_abs['25%'],
                    'hparam/error_abs_50p': df_error_abs['50%'],
                    'hparam/error_abs_75p': df_error_abs['75%']
                }
            )
        except Exception as e:
            logger.error(f"An error occurred during training: {e}", exc_info=True)
            raise

        return best_error, summaryWriter

    def predict(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Predict the 3D poses and camera parameters for each sample in the test set.

        Returns:
            Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]: A tuple containing:
                - predictions: A list of dictionaries with predicted 3D poses and camera parameters.
                - inputs: A list of dictionaries with ground truth and additional input data.
        """
        logger.info("Starting prediction...")
        predictions: List[Dict[str, Any]] = []
        inputs: List[Dict[str, Any]] = []
        try:
            for data in self.test_loader:
                if isinstance(self.test_loader.dataset, H36M):
                    proj_list, points3d_list, scale_list = data
                else:
                    proj_list, orig_proj_list, points3d_list, scale_list, seq_names, frame_indeces, body_indeces, cam_list = data

                measurements = [measurement.to(self.device) for measurement in proj_list]
                pred3d, cameras = self.net(measurements)

                pred3d = pred3d.detach().cpu().numpy()
                predCameras = np.asarray([camera.detach().cpu().numpy() for camera in cameras])
                for i in range(len(pred3d)):
                    predictions.append(dict(pred3d=pred3d[i], predCameras=predCameras[:, i]))

                proj = np.asarray([proj.numpy() for proj in proj_list])
                orig_proj = np.asarray([proj.numpy() for proj in orig_proj_list])
                points3d = np.asarray([points3d.numpy() for points3d in points3d_list])
                scale_list = np.asarray([scale.numpy() for scale in scale_list])
                gt_cameras = [[self.test_loader.dataset.seq_cameras[seq][cam_id] for cam_id in cam_ids]
                              for seq, cam_ids in zip(seq_names, cam_list)]
                frame_indeces = [int(frame_idx.numpy()) for frame_idx in frame_indeces]
                poses = [self.test_loader.dataset.seq_skels[seq_id][frame_idx][body_idx].reshape(-1, 4)[:, :3]
                         for seq_id, frame_idx, body_idx in zip(seq_names, frame_indeces, body_indeces)]

                for i in range(len(seq_names)):
                    inputs.append(dict(points3d=points3d[:, i],
                                       points2d=proj[:, i],
                                       origpoints2d=orig_proj[:, i],
                                       predCameras=predCameras[:, i],
                                       seq_name=seq_names[i],
                                       frame_idx=frame_indeces[i],
                                       body_idx=body_indeces[i],
                                       gt_cameras=gt_cameras[i],
                                       scales=scale_list[:, i],
                                       pose=poses[i]))
        except Exception as e:
            logger.error(f"Error during prediction: {e}", exc_info=True)
            raise
        return predictions, inputs

    def eval(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Evaluate the model's reconstruction performance.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: A tuple containing a DataFrame with error metrics and
                a dictionary with detailed reconstruction results.
        """
        logger.info("Starting evaluation...")
        try:
            predictions, inputs = self.predict()
            result = evaluate_reconstruction(predictions, inputs)
            logger.info("Evaluation successful.")
        except Exception as e:
            logger.error(f"An error occurred during evaluation: {e}", exc_info=True)
            raise
        return result

    def save(self, epoch: int, train_loss: Dict[str, List[float]],
             file_name: Optional[str] = None, jde: float = 0.0) -> str:
        """Save the model checkpoint.

        Args:
            epoch (int): The current epoch.
            train_loss (dict): The training loss history.
            file_name (Optional[str], optional): Custom file name for the checkpoint. Defaults to None.
            jde (float, optional): A metric value to include in the filename. Defaults to 0.0.

        Returns:
            str: The path to the saved checkpoint.
        """
        logger.info("Starting model saving...")
        try:
            self.prepare_checkpoint_folder()
            if file_name is None:
                checkpoint_path = os.path.join(self.checkpoint_dir, f'{epoch}.pt')
            else:
                checkpoint_path = os.path.join(self.checkpoint_dir,
                                               f'{epoch}_{file_name}_{str(round(jde * 10, 2))}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
                'exp_id': self.exp_id,
                'loss': train_loss,
                'save_each_epoch': self.save_each_epoch,
                'num_epochs': self.num_epochs
            }, checkpoint_path)
            logger.info("Checkpoint saved: %s", checkpoint_path)
        except Exception as e:
            logger.error(f"An error occurred during model saving: {e}", exc_info=True)
            raise
        return checkpoint_path

    def load_weights(self, checkpoint_path: str) -> None:
        """Load model weights from a checkpoint.

        Args:
            checkpoint_path (str): Path to the checkpoint file.
        """
        logger.info("Starting model loading...")
        try:
            checkpoint = torch.load(checkpoint_path)
            self.net.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Model loading successful.")
        except Exception as e:
            logger.error(f"An error occurred during model loading: {e}", exc_info=True)
            raise

    def load(self, checkpoint_path: str) -> Tuple[int, Dict[str, Any]]:
        """Load the model state from a checkpoint.

        Args:
            checkpoint_path (str): Path to the checkpoint file.

        Returns:
            Tuple[int, dict]: The epoch and training loss history loaded from the checkpoint.
        """
        logger.info("Starting model loading...")
        try:
            checkpoint = torch.load(checkpoint_path)
            self.exp_id = checkpoint['exp_id']
            self.save_each_epoch = checkpoint['save_each_epoch']
            self.num_epochs = checkpoint['num_epochs']
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if self.scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            epoch = checkpoint['epoch']
            loss = checkpoint['loss']
            logger.info("Model loading successful.")
        except Exception as e:
            logger.error(f"An error occurred during model loading: {e}", exc_info=True)
            raise
        return epoch, loss

    def load_rem(self, checkpoint_path: str) -> None:
        """Load the model state from a checkpoint, excluding the scheduler.

        Args:
            checkpoint_path (str): Path to the checkpoint file.
        """
        logger.info("Starting model loading (excluding scheduler)...")
        try:
            checkpoint = torch.load(checkpoint_path)
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("Model loading (excluding scheduler) successful.")
        except Exception as e:
            logger.error(f"An error occurred during model loading (excluding scheduler): {e}", exc_info=True)
            raise
