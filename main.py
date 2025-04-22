import argparse
import datetime
import logging
from typing import Any, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from mv_nrsfm.utils.misc import Struct
from mv_nrsfm.utils.model import MultiRfNrsfmNet
from mv_nrsfm.utils.normalization import PoseDatasetBase
from mv_nrsfm.utils.panoptic.panoptic import Panoptic
from mv_nrsfm.utils.trainer import Trainer

# Configure logging
logging.basicConfig(level=logging.ERROR,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PanopticPipeline:
    """
    A class representing the complete training and evaluation pipeline for the Panoptic dataset.

    Attributes
    ----------
    landmarks_connections : np.ndarray
        An array representing the landmark connections.
    colors : list
        List of colors used for visualization.
    arrow_edges : np.ndarray
        Array representing arrow edges for visualization.
    """

    landmarks_connections: np.ndarray = np.array(
        [[1, 2], [1, 4], [4, 5], [5, 6], [1, 3], [3, 7],
         [7, 8], [8, 9], [3, 13], [13, 14], [14, 15], [1, 10],
         [10, 11], [11, 12]]) - 1

    colors: List[Any] = plt.cm.hsv(np.linspace(0, 1, 10)).tolist()
    arrow_edges: np.ndarray = np.array([[0, 19], [0, 20], [0, 21]])

    def __init__(self,
                 data_path: str = "/nas/database/panoptic/",
                 train_subjects: Optional[List[str]] = None,
                 test_subjects: Optional[List[str]] = None,
                 pose_estimator: str = "gt",
                 input_type: str = "video",
                 number_of_landmarks: int = 19,
                 people_count: int = -1,
                 checkpoint_path: str = './notebooks/checkpoints/last_checkpoint.pt',
                 cameras: Optional[List[Any]] = None,
                 use_cache: bool = True,
                 cache_path: str = '../data/panoptic_cache/',
                 num_atoms: int = 1024,
                 num_atoms_bottleneck: int = 16,
                 num_dictionaries: int = 7,
                 exp_atom_decrease: bool = True,
                 BLOCK_HEIGHT: int = 3,
                 BLOCK_WIDTH: int = 2,
                 num_points: int = 19,
                 batch_size: int = 64,
                 num_workers: int = 8,
                 n_cams: int = 3,
                 learning_rate: float = 0.0005,
                 explr_gamma: float = 0.95,
                 num_epochs: int = 100,
                 use_multigpu: bool = True,
                 cuda_id: int = 0,
                 save_each_epoch: int = 100,
                 load_checkpoint: bool = False) -> None:
        """
        Construct a PanopticPipeline instance.

        Args:
            data_path (str): Path to the dataset.
            train_subjects (Optional[List[str]]): List of training subjects.
            test_subjects (Optional[List[str]]): List of testing subjects.
            pose_estimator (str): Pose estimator method.
            input_type (str): Type of input.
            number_of_landmarks (int): Number of landmarks.
            people_count (int): Number of people.
            checkpoint_path (str): Path to the checkpoint file.
            cameras (Optional[List[Any]]): List of cameras.
            use_cache (bool): Whether to use cached data.
            cache_path (str): Cache path.
            num_atoms (int): Number of atoms.
            num_atoms_bottleneck (int): Bottleneck atoms.
            num_dictionaries (int): Number of dictionaries.
            exp_atom_decrease (bool): Flag for exponential atom decrease.
            BLOCK_HEIGHT (int): Block height.
            BLOCK_WIDTH (int): Block width.
            num_points (int): Number of points/landmarks.
            batch_size (int): Batch size.
            num_workers (int): Number of data loader workers.
            n_cams (int): Number of cameras.
            learning_rate (float): Learning rate.
            explr_gamma (float): Exploration gamma.
            num_epochs (int): Number of training epochs.
            use_multigpu (bool): Whether to use multiple GPUs.
            cuda_id (int): CUDA device id.
            save_each_epoch (int): Frequency for saving checkpoints.
            load_checkpoint (bool): Whether to load a checkpoint.
        """
        try:
            # Main parameters
            self.train_subjects = train_subjects
            self.test_subjects = test_subjects
            self.data_path = data_path
            self.pose_estimator = pose_estimator
            self.input_type = input_type
            self.number_of_landmarks = number_of_landmarks
            self.camera_count = n_cams
            self.people_count = people_count
            self.num_points = num_points
            self.pose_data = PoseDatasetBase()

            # Output related parameters
            self.experiment_id = self.get_experiment_id()
            self.output_visualization = f"output/bbox_test_small_{self.experiment_id}"

            # Input related parameters
            self.checkpoint_path = checkpoint_path
            self.cfg = self.set_config(num_atoms=num_atoms,
                                       num_atoms_bottleneck=num_atoms_bottleneck,
                                       num_dictionaries=num_dictionaries,
                                       exp_atom_decrease=exp_atom_decrease,
                                       BLOCK_HEIGHT=BLOCK_HEIGHT,
                                       BLOCK_WIDTH=BLOCK_WIDTH,
                                       num_points=num_points,
                                       batch_size=batch_size,
                                       num_workers=num_workers,
                                       n_cams=n_cams,
                                       learning_rate=learning_rate,
                                       explr_gamma=explr_gamma,
                                       num_epochs=num_epochs,
                                       use_multigpu=use_multigpu,
                                       cuda_id=cuda_id,
                                       save_each_epoch=save_each_epoch,
                                       step_size=2,
                                       device=None)
            self.device = self.initialize_cuda()

            self.train_data = self.load_data(self.data_path, self.train_subjects, cameras=cameras, train=True,
                                             use_cache=use_cache,
                                             cache_path=f"{cache_path}/train/")
            self.test_data = self.load_data(self.data_path, self.test_subjects, cameras=cameras, train=False,
                                            use_cache=use_cache,
                                            cache_path=f"{cache_path}/test/")

            # Load the model and initialize the trainer.
            self.net = MultiRfNrsfmNet(self.cfg)
            self.trainer = Trainer(self.train_data, self.test_data, self.net, self.device, self.cfg)
            if load_checkpoint:
                self.trainer.load_weights(self.checkpoint_path)
        except Exception as e:
            logger.error(f"Error in PanopticPipeline __init__: {e}", exc_info=True)
            raise

    def load_data(self, data_path: str, subjects: List[str], cameras: Any,
                  train: bool = True, use_cache: bool = True,
                  cache_path: str = 'panoptic_custom_data_band/') -> PoseDatasetBase:
        """
        Loads the Panoptic dataset.

        Args:
            data_path (str): Path to the dataset.
            subjects (List[str]): List of subject names.
            cameras (Any): List of cameras.
            train (bool): Flag for training data.
            use_cache (bool): Flag for using cache.
            cache_path (str): Cache directory path.

        Returns:
            PoseDatasetBase: The loaded dataset.
        """
        try:
            return Panoptic(data_path=data_path, train=train, n_cams=self.camera_count,
                            subjects=subjects, cameras=cameras, use_cache=use_cache,
                            cache_path=cache_path)
        except Exception as e:
            logger.error(f"Error in load_data: {e}", exc_info=True)
            raise

    def train(self, checkpoint_path: Optional[str] = None) -> None:
        """
        Train the model.

        Args:
            checkpoint_path (Optional[str], optional): Path to a checkpoint to resume training.
        """
        try:
            self.trainer.train(checkpoint_path)
        except Exception as e:
            logger.error(f"Error in train: {e}", exc_info=True)
            raise

    def set_config(self,
                   num_atoms: int = 12,
                   num_atoms_bottleneck: int = 16,
                   num_dictionaries: int = 7,
                   exp_atom_decrease: bool = True,
                   BLOCK_HEIGHT: int = 3,
                   BLOCK_WIDTH: int = 2,
                   num_points: int = 19,
                   batch_size: int = 128,
                   num_workers: int = 8,
                   n_cams: int = 3,
                   learning_rate: float = 0.001,
                   explr_gamma: float = 0.997,
                   num_epochs: int = 600,
                   use_multigpu: bool = True,
                   cuda_id: int = 0,
                   save_each_epoch: int = 10,
                   step_size: int = 2,
                   device: Optional[str] = None) -> Any:
        """
        Set configuration parameters for the training pipeline.

        Args:
            num_atoms (int, optional): Number of atoms. Defaults to 12.
            num_atoms_bottleneck (int, optional): Bottleneck atoms. Defaults to 16.
            num_dictionaries (int, optional): Number of dictionaries. Defaults to 7.
            exp_atom_decrease (bool, optional): Flag for exponential atom decrease. Defaults to True.
            BLOCK_HEIGHT (int, optional): Block height. Defaults to 3.
            BLOCK_WIDTH (int, optional): Block width. Defaults to 2.
            num_points (int, optional): Number of landmarks. Defaults to 19.
            batch_size (int, optional): Batch size. Defaults to 128.
            num_workers (int, optional): Number of workers. Defaults to 8.
            n_cams (int, optional): Number of cameras. Defaults to 3.
            learning_rate (float, optional): Learning rate. Defaults to 0.001.
            explr_gamma (float, optional): Exploration gamma. Defaults to 0.997.
            num_epochs (int, optional): Number of epochs. Defaults to 600.
            use_multigpu (bool, optional): Flag for multiple GPUs. Defaults to True.
            cuda_id (int, optional): CUDA device ID. Defaults to 0.
            save_each_epoch (int, optional): Frequency to save checkpoints. Defaults to 10.
            step_size (int, optional): Step size for the scheduler. Defaults to 2.
            device (Optional[str], optional): Device to use. Defaults to None.

        Returns:
            Any: A configuration object (Struct).
        """
        try:
            # Override provided num_atoms values.
            num_atoms = 2 ** 12  # 4096
            num_dictionaries = 7
            num_atoms_bottleneck = num_atoms // (2 ** (num_dictionaries - 1))

            cfg_dict = dict(
                num_atoms=num_atoms,
                num_atoms_bottleneck=num_atoms_bottleneck,
                num_dictionaries=num_dictionaries,
                exp_atom_decrease=exp_atom_decrease,
                BLOCK_HEIGHT=BLOCK_HEIGHT,
                BLOCK_WIDTH=BLOCK_WIDTH,
                num_points=num_points,
                batch_size=batch_size,
                num_workers=num_workers,
                n_cams=n_cams,
                learning_rate=learning_rate,
                explr_gamma=explr_gamma,
                num_epochs=num_epochs,
                use_multigpu=use_multigpu,
                cuda_id=cuda_id,
                exp_id=self.experiment_id,
                step_size=step_size,
                save_each_epoch=save_each_epoch,
                device=device
            )
            cfg = Struct(**cfg_dict)
            return cfg
        except Exception as e:
            logger.error(f"Error in set_config: {e}", exc_info=True)
            raise

    def get_experiment_id(self) -> str:
        """
        Generate and return a unique experiment ID.

        Returns:
            str: Unique experiment ID.
        """
        timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        return f"{self.pose_estimator}_{self.camera_count}_{self.number_of_landmarks}_{timestamp}"

    def initialize_cuda(self) -> torch.device:
        """
        Initialize CUDA and return the device.

        Returns:
            torch.device: The device to use for computation.
        """
        try:
            use_cuda = torch.cuda.is_available()
            if use_cuda:
                torch.cuda.empty_cache()
            if self.cfg.use_multigpu:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                device = torch.device(f"cuda:{self.cfg.cuda_id}" if torch.cuda.is_available() else "cpu")
            gpu_brand = torch.cuda.get_device_name(self.cfg.cuda_id) if use_cuda else None
            gpu_count = torch.cuda.device_count() if self.cfg.use_multigpu else 1
            if use_cuda:
                print('Using %d CUDA cores [%s] for training!' % (gpu_count, gpu_brand))
            return device
        except Exception as e:
            logger.error(f"Error initializing CUDA: {e}", exc_info=True)
            raise

    def evaluate(self) -> None:
        """
        Evaluate the model's performance and print summary statistics.
        """
        try:
            self.dataframe, self.predicted_data = self.trainer.eval()
            print(self.dataframe.describe())
        except Exception as e:
            logger.error(f"Error during evaluation: {e}", exc_info=True)
            raise

    # Main entry point for training and evaluation.
    def run(self) -> None:
        """
        Execute the full training and evaluation pipeline.
        """
        try:
            self.train()
            self.evaluate()
        except Exception as e:
            logger.error(f"Error in run: {e}", exc_info=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train and evaluate the PanopticPipeline model.')
    parser.add_argument('--train_subjects', nargs='+', default=None, help='List of subjects for training.')
    parser.add_argument('--test_subjects', nargs='+', default=None, help='List of subjects for testing.')
    parser.add_argument('--cameras', nargs='*', default=None, help='List of cameras.')
    parser.add_argument('--n_cams', type=int, default=5, help='Number of cameras.')
    parser.add_argument('--use_cache', type=bool, default=True, help='Flag indicating whether to use cache.')
    parser.add_argument('--num_epochs', type=int, default=150, help='Number of epochs for training.')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training.')
    parser.add_argument('--load_checkpoint', type=bool, default=False,
                        help='Flag indicating whether to load checkpoint.')
    parser.add_argument('--cache_path', type=str, default='../data/panoptic_cache/17_landmarks_full/',
                        help='Path to the cache.')
    parser.add_argument('--checkpoint_path', type=str, default='../checkpoints/3_cameras_random.pt',
                        help='Path to the checkpoint.')

    args = parser.parse_args()

    pipeline = PanopticPipeline(
        train_subjects=args.train_subjects,
        test_subjects=args.test_subjects,
        cameras=args.cameras,
        n_cams=args.n_cams,
        use_cache=args.use_cache,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        load_checkpoint=args.load_checkpoint,
        cache_path=args.cache_path,
        checkpoint_path=args.checkpoint_path,
        num_points=17,
        learning_rate=0.0005,
        explr_gamma=0.95
    )
    pipeline.run()
