import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def calibrate_by_procrustes(points3d: np.ndarray,
                            camera: Optional[np.ndarray],
                            gt: np.ndarray,
                            others: Optional[List[np.ndarray]] = None
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrate the predicted 3D points by the Procrustes algorithm.

    This function estimates an orthonormal matrix for aligning the predicted 3D points
    to the ground truth using the Procrustes algorithm, ensuring global optimality of the solution.

    Args:
        points3d (np.ndarray): The predicted 3D points of shape (N, 3).
        camera (Optional[np.ndarray]): The camera parameters of shape (M, M) (if provided).
        gt (np.ndarray): The ground truth 3D points of shape (N, 3).
        others (Optional[List[np.ndarray]]): Optional list of additional points to be transformed.

    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple containing:
            - The transformed 3D points (or the list of transformed additional points if `others` is provided).
            - The transformed camera parameters.
    """
    try:
        if camera is not None:
            singular_value = np.linalg.norm(camera, 2)
            camera = camera / singular_value
            points3d = points3d * singular_value

        scale = np.linalg.norm(gt) / np.linalg.norm(points3d)
        points3d = points3d * scale

        U, _, Vh = np.linalg.svd(points3d.T.dot(gt))
        rot = U.dot(Vh)

        points3d = points3d.dot(rot)
        if camera is not None:
            camera = rot.T.dot(camera)

        if others is not None:
            others_transformed = [o * scale for o in others]
            others_transformed = [o.dot(rot) for o in others_transformed]
            logger.debug("Procrustes calibration completed with additional points.")
            return np.array(others_transformed), camera

        logger.debug("Procrustes calibration completed.")
        return points3d, camera

    except Exception as e:
        logger.error("An error occurred during the Procrustes calibration.", exc_info=True)
        raise


def evaluate_reconstruction(predictions: List[Dict[str, Any]],
                            inputs: List[Dict[str, Any]],
                            save: bool = False,
                            error_dir: Optional[str] = None,
                            result_dir: Optional[str] = None
                            ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluates the reconstruction of 3D points and cameras.

    This function calculates error metrics for the predicted 3D points (and associated cameras)
    by comparing them with ground truth data. It returns a DataFrame of error metrics and
    a dictionary of detailed results. Optionally, the results can be saved to disk.

    Args:
        predictions (List[Dict[str, Any]]): List of dictionaries with keys "pred3d" and "predCameras".
        inputs (List[Dict[str, Any]]): List of dictionaries with ground truth data and additional inputs.
        save (bool, optional): Whether to save the results to a file. Defaults to False.
        error_dir (Optional[str], optional): Directory for saving error metrics (CSV). Required if save is True.
        result_dir (Optional[str], optional): Directory for saving reconstruction results (NPZ). Required if save is True.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: A tuple containing:
            - A DataFrame with error metrics.
            - A dictionary with detailed reconstruction results.
    """
    projections: List[Any] = []
    origprojections: List[Any] = []
    shapes: List[Any] = []
    shapes_procrustes: List[Any] = []
    cameras: List[Any] = []
    shapes_gt: List[Any] = []
    seq_names: List[Any] = []
    gt_cameras: List[Any] = []
    frame_ideces: List[Any] = []
    body_ideces: List[Any] = []
    scales: List[Any] = []
    poses: List[Any] = []
    us: List[Any] = []
    vs: List[Any] = []

    metrics = {
        "error_2d": [],
        "error_3d": [],
        "error_abs": []
    }

    try:
        for pred, inp in zip(predictions, inputs):
            # Calibrate predicted 3D points with Procrustes algorithm
            points3d, camera = calibrate_by_procrustes(
                pred["pred3d"], pred["predCameras"][0], inp["points3d"][0], None)

            # Project the calibrated 3D points to 2D using the calibrated camera
            points2d = points3d.dot(camera)

            # Compute error metrics
            error_2d = np.linalg.norm(points2d - inp["points2d"][0]) / np.linalg.norm(inp["points2d"][0])
            error_3d = np.linalg.norm(points3d - inp["points3d"][0]) / np.linalg.norm(inp["points3d"][0])
            error_abs = np.linalg.norm(points3d - inp["points3d"][0], axis=1).mean()

            metrics["error_2d"].append(error_2d)
            metrics["error_3d"].append(error_3d)
            metrics["error_abs"].append(error_abs)

            # Collect predictions and ground truth for further analysis
            projections.append(inp["points2d"])
            origprojections.append(inp["origpoints2d"])
            cameras.append(pred["predCameras"])
            shapes_gt.append(inp["points3d"])
            shapes.append(pred["pred3d"])
            shapes_procrustes.append(points3d)
            seq_names.append(inp["seq_name"])
            frame_ideces.append(inp["frame_idx"])
            body_ideces.append(inp["body_idx"])
            gt_cameras.append(inp["gt_cameras"])
            scales.append(inp["scales"])
            poses.append(inp["pose"])

        dataframe = pd.DataFrame(metrics)
        logger.info("Reconstruction evaluation completed successfully.")

        if save:
            if error_dir is None or result_dir is None:
                raise ValueError("error_dir and result_dir must be provided when save=True.")
            dataframe.to_csv(error_dir)
            np.savez(result_dir,
                     shapes=shapes,
                     cameras=cameras,
                     groundtruth=shapes_gt,
                     projections=projections)
            logger.info(f"Results saved to {error_dir} and {result_dir}.")
            return dataframe, {}
        else:
            result = {
                "shapes": shapes,
                "shapes_procrustes": shapes_procrustes,
                "cameras": cameras,
                "us": us,
                "vs": vs,
                "groundtruth": shapes_gt,
                "projections": projections,
                "origprojections": origprojections,
                "gt_cameras": gt_cameras,
                "seq_names": seq_names,
                "frame_ideces": frame_ideces,
                "body_ideces": body_ideces,
                "scales": scales,
                "poses": poses
            }
            return dataframe, result

    except Exception as e:
        logger.error("Error during evaluation of reconstruction.", exc_info=True)
        raise


def main() -> None:
    """Main function to test the reconstruction evaluation functions with dummy data."""
    try:
        # Fix the random seed for reproducibility
        np.random.seed(0)

        # Create dummy data for testing
        predictions = [
            {
                "pred3d": np.random.rand(3, 3),
                "predCameras": [np.random.rand(3, 3)]
            }
        ]

        inputs = [
            {
                "points3d": [np.random.rand(3, 3)],
                "points2d": [np.random.rand(3, 3)],
                "origpoints2d": [np.random.rand(3, 3)],
                "seq_name": "test_seq",
                "frame_idx": 0,
                "body_idx": 0,
                "gt_cameras": [np.random.rand(3, 3)],
                "scales": [1.0],
                "pose": [np.random.rand(3, 3)]
            }
        ]

        # Evaluate reconstruction on dummy data
        dataframe, result = evaluate_reconstruction(predictions, inputs)

        # Log and print the results
        logger.info("Evaluation DataFrame:")
        print(dataframe)
        logger.info("Detailed Result:")
        print(result)

        # Calculate and print the sum of all numbers in predicted and ground truth 3D points.
        total_sum = np.sum([np.sum(pred["pred3d"]) for pred in predictions]) + \
                    np.sum([np.sum(inp["points3d"][0]) for inp in inputs])
        logger.info("Sum of all numbers: %f", total_sum)
        print("\nSum of all numbers:")
        print(total_sum)

    except Exception as e:
        logger.error("Error in main function.", exc_info=True)
        raise


if __name__ == "__main__":
    main()
