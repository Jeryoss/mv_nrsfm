import os
import math
import json
import logging
from typing import Any, List, Optional, Tuple, Union, Dict

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go
import plotly.offline as py

import mv_nrsfm.utils.panoptic.panoptic_utils as panutils

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


BLUE: str = "rgb(90, 130, 238)"
RED: str = "rgb(205, 90, 76)"
GREEN: str = "rgb(10, 200, 76)"
colors: List[Any] = plt.cm.hsv(np.linspace(0, 1, 10)).tolist()

CONNECTIONS_PANOPTIC: np.ndarray = np.array([
    [0, 1], # neck, nose

    [1, 15], # nose, left eye
    [1, 17], # nose, right eye

    [15, 16], # left eye, left ear
    [17, 18], # right eye, right ear

    [0, 3], # neck, left shoulder
    [0, 9], # neck, right shoulder

    [3, 4], # left shoulder, left elbow
    [4, 5], # left elbow, left hand

    [9, 10], # right shoulder, right elbow
    [10, 11], # right elbow, right hand

    [0, 2], # neck, hip center

    [2, 6], # hip center, left hip
    [2, 12], # hip center, right hip

    [6, 7], # left hip, left knee
    [7, 8], # left knee, left foot

    [12, 13], # right hip, right knee
    [13, 14], # right knee, right foot
])


def rotation_matrix_from_vectors(vec1: np.ndarray, vec2: np.ndarray) -> np.ndarray:
    """
    Compute the rotation matrix that aligns vec1 to vec2.

    Args:
        vec1 (np.ndarray): A 3D source vector.
        vec2 (np.ndarray): A 3D destination vector.

    Returns:
        np.ndarray: A 3x3 rotation matrix that aligns vec1 with vec2.

    Raises:
        Exception: If an error occurs during computation.
    """
    try:
        a = (vec1 / np.linalg.norm(vec1)).reshape(3)
        b = (vec2 / np.linalg.norm(vec2)).reshape(3)
        v = np.cross(a, b)
        c = np.dot(a, b)
        s = np.linalg.norm(v)
        kmat = np.array([[0, -v[2], v[1]],
                         [v[2], 0, -v[0]],
                         [-v[1], v[0], 0]])
        rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
        return rotation_matrix
    except Exception as e:
        logger.error(f"Error in rotation_matrix_from_vectors: {e}", exc_info=True)
        raise


def rotation_matrix(axis: np.ndarray, theta: float) -> np.ndarray:
    """
    Return the rotation matrix associated with counterclockwise rotation about
    the given axis by theta radians.

    Args:
        axis (np.ndarray): The axis for rotation.
        theta (float): The rotation angle in radians.

    Returns:
        np.ndarray: The 3x3 rotation matrix.

    Raises:
        Exception: If an error occurs during the calculation.
    """
    try:
        axis = np.asarray(axis)
        axis = axis / math.sqrt(np.dot(axis, axis))
        a = math.cos(theta / 2.0)
        b, c, d = -axis * math.sin(theta / 2.0)
        aa, bb, cc, dd = a * a, b * b, c * c, d * d
        bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
        return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                         [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                         [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])
    except Exception as e:
        logger.error(f"Error in rotation_matrix: {e}", exc_info=True)
        raise


def add_camera_view(fig: Any, index: int, connected_samples: List[int], cam_idx: int,
                    data_path: str, data: Dict[str, Any]) -> None:
    """
    Add a camera view to a matplotlib figure.

    Args:
        fig (Any): Matplotlib figure object.
        index (int): Index of the current frame.
        connected_samples (List[int]): Indices of samples connected in the current frame.
        cam_idx (int): Index of the camera.
        data (Dict[str, Any]): Data dictionary containing sequence names, poses, and ground truth cameras.
        data_path (str): Path to the image data.

    Raises:
        Exception: If an error occurs while adding the camera view.
    """
    try:
        ax = fig.add_subplot(3, 1, cam_idx + 1)
        cam = data["gt_cameras"][index][cam_idx]
        seq_name = data["seq_names"][index]
        hd_idx = data["frame_ideces"][index]
        hd_img_path = os.path.join(data_path, seq_name, 'hdImgs',
                                   '{0:02d}_{1:02d}/{0:02d}_{1:02d}_{2:08d}.jpg'.format(
                                       cam['panel'], cam['node'], hd_idx))
        im = plt.imread(hd_img_path)
        ax.set_title(f'3D Body Projection on HD view ({cam["name"]})')
        ax.imshow(im)
        ax.set_autoscale_on(False)

        for i, si in enumerate(connected_samples):
            skel = data["poses"][si].transpose()
            pt = panutils.projectPoints(skel, cam['K'], cam['R'], cam['t'], cam['distCoef'])
            ax.plot(pt[0, :], pt[1, :], '.', color=colors[i])
            for edge in body_edges:
                ax.plot(pt[0, edge], pt[1, edge], color=colors[i])
    except Exception as e:
        logger.error(f"Error in add_camera_view: {e}", exc_info=True)
        raise


def get_figure3d(points3ds: List[np.ndarray],
                 gts: Optional[List[np.ndarray]] = None,
                 cameras: Optional[np.ndarray] = None,
                 range_scale: float = 1,
                 connections: np.ndarray = CONNECTIONS_PANOPTIC,
                 colors: Optional[List[str]] = [RED, BLUE]) -> go.Figure:
    """
    Generate a Plotly 3D figure for visualization of 3D points, ground truth, and cameras.

    Args:
        points3ds (List[np.ndarray]): List of predicted 3D point clouds.
        gts (Optional[List[np.ndarray]]): List of ground truth 3D point clouds.
        cameras (Optional[np.ndarray]): 3D camera positions.
        range_scale (float, optional): Scaling factor for the plot range. Defaults to 1.
        connections (np.ndarray, optional): Connections between landmarks. Defaults to CONNECTIONS_PANOPTIC.
        colors (Optional[List[str]], optional): List of colors for each set. Defaults to None.

    Returns:
        go.Figure: Plotly figure for 3D visualization.

    Raises:
        Exception: If an error occurs during figure generation.
    """
    try:
        if colors is None:
            colors = [BLUE] * len(points3ds)
        traces: List[Any] = []

        for c, points3d in enumerate(points3ds):
            traces += get_trace3d(points3d, colors[c], colors[c], "prediction", connections=connections)
        if gts is not None:
            for gt in gts:
                traces += get_trace3d(gt, BLUE, BLUE, "groundtruth", connections=connections)
        if cameras is not None:
            traces.append(get_camera_trace3d(cameras, GREEN))
        layout = go.Layout(
            scene=dict(
                aspectratio=dict(x=0.8, y=0.8, z=3.0),
                xaxis=dict(range=(-0.5 * range_scale, 0.5 * range_scale)),
                yaxis=dict(range=(-0.5 * range_scale, 0.5 * range_scale)),
                zaxis=dict(range=(-1 * range_scale, 1 * range_scale))
            ),
            width=700,
            margin=dict(r=20, l=10, b=10, t=10)
        )
        return go.Figure(data=traces, layout=layout)
    except Exception as e:
        logger.error(f"Error in get_figure3d: {e}", exc_info=True)
        raise


def get_camera_trace3d(camera: np.ndarray,
                       point_color: Optional[str] = None,
                       name: str = "Camera") -> go.Scatter3d:
    """
    Generate a Plotly trace for 3D visualization of a camera's position.

    Args:
        camera (np.ndarray): 3D camera positions (shape: [N, 3]).
        point_color (Optional[str], optional): Color for the camera marker. Defaults to "rgb(30, 20, 160)".
        name (str, optional): Name for the trace. Defaults to "Camera".

    Returns:
        go.Scatter3d: A trace object for visualizing the camera position.

    Raises:
        Exception: If an error occurs during trace creation.
    """
    try:
        if point_color is None:
            point_color = "rgb(30, 20, 160)"
        trace = go.Scatter3d(
            x=camera[:, 0],
            y=camera[:, 2],
            z=camera[:, 1],
            mode="markers",
            name=name,
            marker=dict(symbol="circle", size=3, color=point_color)
        )
        return trace
    except Exception as e:
        logger.error(f"Error in get_camera_trace3d: {e}", exc_info=True)
        raise

def get_trace3d(points3d: np.ndarray,
                point_color: Optional[str] = None,
                line_color: Optional[str] = None,
                name: str = "PointCloud",
                connections: Optional[List[List[int]]] = CONNECTIONS_PANOPTIC) -> List[go.Scatter3d]:
    """
    Generate Plotly 3D traces for a point cloud and its connecting lines.

    Args:
        points3d (np.ndarray): Array of 3D points with shape (N, 3).
        point_color (Optional[str], optional): Color for the points. Defaults to "rgb(30, 20, 160)".
        line_color (Optional[str], optional): Color for the connecting lines. Defaults to "rgb(30, 20, 160)".
        name (str, optional): Name for the trace. Defaults to "PointCloud".
        connections (Optional[List[List[int]]], optional): List of connections (pairs of indices). Defaults to CONNECTIONS.

    Returns:
        List[go.Scatter3d]: A list containing the point and line traces.

    Raises:
        Exception: If an error occurs during trace generation.
    """
    try:
        if point_color is None:
            point_color = "rgb(30, 20, 160)"
        if line_color is None:
            line_color = "rgb(30, 20, 160)"
        trace_points = go.Scatter3d(
            x=points3d[:, 0],
            y=points3d[:, 2],
            z=points3d[:, 1],
            mode="markers",
            name=name,
            marker=dict(symbol="circle", size=3, color=point_color)
        )
        xlines, ylines, zlines = [], [], []
        if connections is None:
            connections = CONNECTIONS_PANOPTIC
        for connection in connections:
            for point in connection:
                xlines.append(points3d[point, 0])
                ylines.append(points3d[point, 2])
                zlines.append(points3d[point, 1])
            xlines.append(None)
            ylines.append(None)
            zlines.append(None)
        trace_lines = go.Scatter3d(
            x=xlines,
            y=ylines,
            z=zlines,
            mode="lines",
            name=name,
            line=dict(color=line_color)
        )
        return [trace_points, trace_lines]
    except Exception as e:
        logger.error(f"Error in get_trace3d: {e}", exc_info=True)
        raise



def normalize_points(points3ds: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
    """
    Normalize the given 3D points to the range [-1, 1].

    Args:
        points3ds (Union[np.ndarray, List[np.ndarray]]): 3D points to normalize.

    Returns:
        np.ndarray: Normalized points.

    Raises:
        Exception: If normalization fails.
    """
    try:
        pts = np.array(points3ds)
        min_val = np.min(pts)
        max_val = np.max(pts)
        normalized_points = (pts - min_val) / (max_val - min_val) * 2 - 1
        return normalized_points
    except Exception as e:
        logger.error(f"Error in normalize_points: {e}", exc_info=True)
        raise


def export_frames_as_images(points3ds: Union[np.ndarray, List[np.ndarray]],
                            gts: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
                            output_folder: str = "output",
                            range_scale: float = 1,
                            connections: Optional[List[List[int]]] = None,
                            index: int = 0) -> None:
    """
    Export a 3D frame as an image using Plotly and save it to the specified folder.

    Args:
        points3ds (Union[np.ndarray, List[np.ndarray]]): 3D points to visualize.
        gts (Optional[Union[np.ndarray, List[np.ndarray]]], optional): Ground truth points. Defaults to None.
        output_folder (str): Folder where the image will be saved.
        range_scale (float, optional): Scaling factor for plot range. Defaults to 1.
        connections (Optional[List[List[int]]], optional): List of connections between points.
        index (int, optional): Frame index for naming the output image.

    Raises:
        Exception: If exporting the frame fails.
    """
    try:
        # normalized_points = normalize_points(points3ds)
        os.makedirs(output_folder, exist_ok=True)
        fig = get_figure3d(points3ds, gts, range_scale=range_scale, connections=connections)
        image_path = os.path.join(output_folder, f"frame_{index:04d}.png")
        # Optionally, display the figure in an interactive Plotly window.
        if index in list(range(0, 10)):
            py.iplot(fig, filename='3d-point-cloud')
        fig.write_image(image_path)
        logger.info(f"Frame {index} exported as image to {image_path}.")
    except Exception as e:
        logger.error(f"Error in export_frames_as_images: {e}", exc_info=True)
        raise


def color_string(color: Tuple[float, float, float]) -> str:
    """
    Convert an RGB color tuple to a Plotly-compatible RGB string.

    Args:
        color (Tuple[float, float, float]): Tuple with R, G, B values in [0, 1].

    Returns:
        str: RGB color string in format "rgb(R, G, B)".

    Raises:
        Exception: If conversion fails.
    """
    try:
        return "rgb({}, {}, {})".format(int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))
    except Exception as e:
        logger.error(f"Error in color_string: {e}", exc_info=True)
        raise
