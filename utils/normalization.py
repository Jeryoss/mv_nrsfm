import logging
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Normalization2(object):
    """Utility class providing static methods for normalizing 2D and 3D poses."""

    @staticmethod
    def normalize_3d(pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize a 3D pose.

        The function centers the pose and scales it by the mean distance between joints.

        Args:
            pose (torch.Tensor): A tensor of shape (num_joints, 3) representing a 3D pose.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - The normalized pose with shape (num_joints, 3).
                - The scale factor used for normalization.
        """
        try:
            # Transpose so that each coordinate axis is separate.
            pose_t = pose.transpose(0, 1)
            xs = pose_t[0::3] - pose_t[0]
            ys = pose_t[1::3] - pose_t[1]
            zs = pose_t[2::3] - pose_t[2]
            ls = torch.sqrt(xs[1:] ** 2 + ys[1:] ** 2 + zs[1:] ** 2)
            scale = ls.mean(dim=0) + 1e-8

            # Normalize the pose.
            norm_pose = pose_t / scale
            norm_pose[0::3] -= norm_pose[0].clone()
            norm_pose[1::3] -= norm_pose[1].clone()
            norm_pose[2::3] -= norm_pose[2].clone()

            logger.info("3D pose normalization successful.")
            return norm_pose.transpose(0, 1), scale
        except Exception as e:
            logger.error(f"Error in normalize_3d: {e}", exc_info=True)
            raise

    @staticmethod
    def normalize_2d(pose: torch.Tensor) -> torch.Tensor:
        """Normalize a 2D pose.

        The function centers the pose and scales it by the mean distance between joints.

        Args:
            pose (torch.Tensor): A tensor of shape (num_joints, 2) representing a 2D pose.

        Returns:
            torch.Tensor: The normalized 2D pose with shape (num_joints, 2).
        """
        try:
            pose_t = pose.transpose(0, 1)
            xs = pose_t[0::2] - pose_t[0]
            ys = pose_t[1::2] - pose_t[1]
            scale = torch.sqrt(xs[1:] ** 2 + ys[1:] ** 2).mean(dim=0)
            norm_pose = pose_t / scale
            mu_x = norm_pose[0].clone()
            mu_y = norm_pose[1].clone()
            norm_pose[0::2] -= mu_x
            norm_pose[1::2] -= mu_y

            logger.info("2D pose normalization successful.")
            return norm_pose.transpose(0, 1)
        except Exception as e:
            logger.error(f"Error in normalize_2d: {e}", exc_info=True)
            raise

    @staticmethod
    def normalize_3d_ref(pose: torch.Tensor, ref_pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize a 3D pose with reference to another pose.

        Centers and scales the pose relative to a reference pose by averaging the
        x and y coordinates and scaling based on the joint distances.

        Args:
            pose (torch.Tensor): A tensor representing the 3D pose to normalize.
            ref_pose (torch.Tensor): A tensor representing the reference 3D pose.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - The normalized pose (concatenation of both poses) with shape (num_joints_total, 3).
                - The scale factor used for normalization.
        """
        try:
            # Compute average x and y between the two poses.
            xa = (pose.t()[0] + ref_pose.t()[0]) / 2
            ya = (pose.t()[1] + ref_pose.t()[1]) / 2

            xs = torch.cat([pose.t()[0::3], ref_pose.t()[0::3]]) - xa
            ys = torch.cat([pose.t()[1::3], ref_pose.t()[1::3]]) - ya
            ls = torch.sqrt(xs ** 2 + ys ** 2)
            scale = ls.mean(dim=0)

            # Concatenate and normalize both poses.
            cat_pose = torch.cat([pose.t(), ref_pose.t()]) / scale
            xa /= scale
            ya /= scale

            cat_pose[0::3] -= xa
            cat_pose[1::3] -= ya
            cat_pose[2::3] -= cat_pose[2].clone()

            logger.info("3D pose normalization with reference successful.")
            return cat_pose.transpose(0, 1), scale
        except Exception as e:
            logger.error(f"Error in normalize_3d_ref: {e}", exc_info=True)
            raise

    @staticmethod
    def normalize_2d_ref(pose: torch.Tensor, ref_pose: torch.Tensor) -> torch.Tensor:
        """Normalize a 2D pose with reference to another pose.

        Centers and scales the pose relative to a reference pose by averaging the
        x and y coordinates and scaling based on the joint distances.

        Args:
            pose (torch.Tensor): A tensor representing the 2D pose to normalize.
            ref_pose (torch.Tensor): A tensor representing the reference 2D pose.

        Returns:
            torch.Tensor: The normalized 2D pose (concatenation of both poses) with shape (num_joints_total, 2).
        """
        try:
            xa = (pose.T[0] + ref_pose.T[0]) / 2
            ya = (pose.T[1] + ref_pose.T[1]) / 2

            xs = torch.cat([pose.T[0::2], ref_pose.T[0::2]]) - xa
            ys = torch.cat([pose.T[1::2], ref_pose.T[1::2]]) - ya

            scale = torch.sqrt(xs ** 2 + ys ** 2).mean(dim=0)

            cat_pose = torch.cat([pose.T, ref_pose.T]) / scale
            xa /= scale
            ya /= scale

            cat_pose[0::2] -= xa
            cat_pose[1::2] -= ya

            logger.info("2D pose normalization with reference successful.")
            return cat_pose.T
        except Exception as e:
            logger.error(f"Error in normalize_2d_ref: {e}", exc_info=True)
            raise


class Normalization(object):
    @staticmethod
    def normalize_3d(pose):
        xs = pose.T[0::3] - pose.T[0]
        ys = pose.T[1::3] - pose.T[1]
        zs = pose.T[2::3] - pose.T[2]
        ls = np.sqrt(xs[1:] ** 2 + ys[1:] ** 2, zs[1:] ** 2)
        scale = ls.mean(axis=0)
        pose = pose.T / scale
        pose[0::3] -= pose[0].copy()
        pose[1::3] -= pose[1].copy()
        pose[2::3] -= pose[2].copy()
        return pose.T, scale

    @staticmethod
    def normalize_2d(pose):
        pose.T[0::2] -= pose.T[0]
        pose.T[1::2] -= pose.T[1]

        xs = pose.T[0::2]
        ys = pose.T[1::2]
        pose = pose.T / np.sqrt(xs[1:] ** 2 + ys[1:] ** 2).mean(axis=0)

        return pose.T

    @staticmethod
    def denormalize_2d(pose, orig_pose):
        xs = orig_pose.T[0::2] - orig_pose.T[0]
        ys = orig_pose.T[1::2] - orig_pose.T[1]
        scale = np.sqrt(xs[1:] ** 2 + ys[1:] ** 2).mean(axis=0)

        pose = (pose * scale).T
        pose[0::2] += orig_pose.T[0]
        pose[1::2] += orig_pose.T[1]

        return pose.T, scale


def _normalize_3d(pose):
    return Normalization.normalize_3d(pose)


def _normalize_2d(pose):
    return Normalization.normalize_2d(pose)


def _denormalize_2d(pose, orig_pose):
    return Normalization.denormalize_2d(pose, orig_pose)


class PoseDatasetBase(Dataset):
    """Base class for pose datasets with normalization utilities."""

    def _normalize_3d(self, pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize a 3D pose.

        Args:
            pose (torch.Tensor): A tensor representing a 3D pose.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The normalized 3D pose and the scale factor.
        """
        try:
            norm_pose, scale = Normalization.normalize_3d(pose)
            return norm_pose, scale
        except Exception as e:
            logger.error(f"Error in _normalize_3d: {e}", exc_info=True)
            raise

    def _normalize_2d(self, pose: torch.Tensor) -> torch.Tensor:
        """Normalize a 2D pose.

        Args:
            pose (torch.Tensor): A tensor representing a 2D pose.

        Returns:
            torch.Tensor: The normalized 2D pose.
        """
        try:
            norm_pose = Normalization.normalize_2d(pose)
            return norm_pose
        except Exception as e:
            logger.error(f"Error in _normalize_2d: {e}", exc_info=True)
            raise

    def _normalize_3d_ref(self, pose: torch.Tensor, ref_pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize a 3D pose with reference to another pose.

        Args:
            pose (torch.Tensor): A tensor representing the 3D pose to normalize.
            ref_pose (torch.Tensor): A tensor representing the reference 3D pose.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The normalized pose and the scale factor.
        """
        try:
            norm_pose, scale = Normalization.normalize_3d_ref(pose, ref_pose)
            return norm_pose, scale
        except Exception as e:
            logger.error(f"Error in _normalize_3d_ref: {e}", exc_info=True)
            raise

    def _normalize_2d_ref(self, pose: torch.Tensor, ref_pose: torch.Tensor) -> torch.Tensor:
        """Normalize a 2D pose with reference to another pose.

        Args:
            pose (torch.Tensor): A tensor representing the 2D pose to normalize.
            ref_pose (torch.Tensor): A tensor representing the reference 2D pose.

        Returns:
            torch.Tensor: The normalized 2D pose.
        """
        try:
            norm_pose = Normalization.normalize_2d_ref(pose, ref_pose)
            return norm_pose
        except Exception as e:
            logger.error(f"Error in _normalize_2d_ref: {e}", exc_info=True)
            raise


def main():
    # Create an instance of Normalization class
    norm = Normalization()

    # Create some dummy data
    pose = torch.tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    ref_pose = torch.tensor(np.array([[10, 11, 12], [13, 14, 15], [16, 17, 18]]))

    # Test normalize_3d method
    print(norm.normalize_3d(pose))

    # Test normalize_2d method
    print(norm.normalize_2d(pose))

    # Test normalize_3d_ref method
    print(norm.normalize_3d_ref(pose, ref_pose))

    # Test normalize_2d_ref method
    # print(norm.normalize_2d_ref(pose, ref_pose))

    # Create an instance of PoseDatasetBase class
    pose_dataset = PoseDatasetBase()

    # Test _normalize_3d method
    print(pose_dataset._normalize_3d(pose))

    # Test _normalize_2d method
    print(pose_dataset._normalize_2d(pose))

    # Test _normalize_3d_ref method
    print(pose_dataset._normalize_3d_ref(pose, ref_pose))

    # Test _normalize_2d_ref method
    # print(pose_dataset._normalize_2d_ref(pose, ref_pose))


if __name__ == "__main__":
    main()
