"""Result archives and small, reproducible two-panel demo videos."""

import json

import numpy as np

from ..datasets import COCO_EDGES
from ..skeleton import COCO_NAMES, COCO_3D_SKELETON, coco_display_pose


def export_result(job, meta, directory, kind, *, variant="original"):
    snapshot = job.snapshot()
    failed_fit = (
        snapshot["status"] == "failed"
        and snapshot["options"].get("optimize")
        and variant == "original"
    )
    if snapshot["status"] not in {"complete", "cancelled"} and not failed_fit:
        raise ValueError("finish or cancel reconstruction before exporting")
    if variant not in {"original", "optimized"}:
        raise ValueError("unknown result variant")
    if (
        variant == "optimized"
        and snapshot.get("optimization", {}).get("status") != "complete"
    ):
        raise ValueError("offline fitting must finish before exporting fitted results")
    frames = (
        snapshot["optimized_frames"] if variant == "optimized" else snapshot["frames"]
    )
    if not any(frame["valid"] for frame in frames):
        raise ValueError("no reconstructed frames to export")
    suffix = "_fitted" if variant == "optimized" else ""
    path = directory / f"reconstruction_{job.id[:8]}{suffix}.{kind}"
    metrics = {**snapshot["metrics"]}
    if variant == "optimized":
        metrics.update(
            {
                key: snapshot["optimization"][key]
                for key in ("pmpjpe_mm", "mean_ms", "p95_ms")
            }
        )
        metrics.update(
            processing_fps=None,
            offline_fit_seconds=snapshot["optimization"]["seconds"],
            lift_ms=snapshot["optimization"]["mean_ms"],
        )
    selected = {
        **snapshot,
        "frames": frames,
        "metrics": metrics,
        "variant": variant,
        "layout": "coco17",
        "joint_names": COCO_NAMES,
    }
    if kind == "json":
        path.write_text(json.dumps({"session": meta, **selected}, indent=2))
    elif kind == "npz":
        np.savez_compressed(
            path,
            timestamps=np.array([f["time"] for f in frames]),
            pose3d=np.array(
                [f.get("canonical", np.full((17, 3), np.nan)) for f in frames],
                np.float32,
            ),
            display3d=np.array(
                [f.get("pose", np.full((17, 3), np.nan)) for f in frames], np.float32
            ),
            valid=np.array([f["valid"] for f in frames]),
            metadata=json.dumps(
                {
                    "source": meta["source"],
                    "options": snapshot["options"],
                    "metrics": metrics,
                    "variant": variant,
                    "optimization": snapshot.get("optimization", {}),
                    "units": "normalized; not world coordinates",
                    "layout": "coco17",
                    "joint_names": COCO_NAMES,
                }
            ),
        )
    elif kind in {"mp4", "gif"}:
        options = snapshot["options"]
        view_index = options["views"][0]
        offsets = options.get("offsets")
        offset = (
            offsets[view_index]
            if offsets is not None
            else meta["views"][view_index].get("offset", 0)
        )
        render_video(
            path,
            frames,
            meta,
            directory,
            view_index,
            snapshot["metrics"]["sample_fps"],
            kind,
            offset,
        )
    else:
        raise ValueError("unsupported export format")
    return path


def render_video(path, frames, meta, directory, view_index, fps, kind, offset=0):
    import cv2
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    view = meta["views"][view_index]
    capture = (
        cv2.VideoCapture(str(directory / view["file"]))
        if view["kind"] == "video"
        else None
    )
    stride = (
        max(1, int(np.ceil(fps / 15)), int(np.ceil(len(frames) / 600)))
        if kind == "gif"
        else 1
    )
    selected = frames[::stride]
    if kind == "gif":
        # Sample the full clip and preserve its duration, including the final bin.
        boundaries = np.append(np.arange(0, len(frames), stride), len(frames))
        ticks = np.rint(boundaries * 100 / fps).astype(int)
        durations = (np.diff(ticks) * 10).tolist()
        writer = imageio.get_writer(str(path), duration=durations, loop=0)
    else:
        writer = imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=7, macro_block_size=1
        )
    figure = plt.figure(figsize=(10, 4.5), dpi=100, facecolor="#171a1e")
    left = figure.add_subplot(121)
    right = figure.add_subplot(122, projection="3d")
    valid_poses = np.array([f["pose"] for f in frames if f["valid"]])
    radius = max(float(np.ptp(valid_poses, axis=(0, 1)).max()) * 0.6, 0.5)
    center = np.median(valid_poses.reshape(-1, 3), axis=0)
    try:
        for frame in selected:
            left.clear()
            right.clear()
            left.set_facecolor("#171a1e")
            right.set_facecolor("#171a1e")
            image = None
            if capture is not None:
                capture.set(cv2.CAP_PROP_POS_MSEC, (frame["time"] + offset) * 1000)
                ok, bgr = capture.read()
                if ok:
                    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            elif view["kind"] == "image":
                bgr = cv2.imread(str(directory / view["file"]))
                if bgr is not None:
                    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if image is not None:
                left.imshow(image)
            else:
                left.set(
                    xlim=(0, view["width"]), ylim=(view["height"], 0), aspect="equal"
                )
            points = frame["keypoints"][view_index]
            if points is not None:
                points = np.array(points)
                masks = frame.get("keypoint_mask")
                mask = np.isfinite(points).all(-1)
                if masks is not None and masks[view_index] is not None:
                    mask &= np.asarray(masks[view_index], bool)
                for a, b in COCO_EDGES:
                    if not (mask[a] and mask[b]):
                        continue
                    left.plot(
                        points[[a, b], 0], points[[a, b], 1], color="#a4e4c1", lw=1.5
                    )
                left.scatter(points[mask, 0], points[mask, 1], s=6, color="#e3fff0")
            left.set_axis_off()
            left.set_title(
                f"{meta['source']} | {view['name']}", color="#e8ecf0", fontsize=10
            )
            for key, color, alpha in [
                ("reference", "#a3a8b0", 0.5),
                ("pose", "#9be1ba", 1.0),
            ]:
                if frame.get(key) is not None:
                    points3d = np.array(frame[key])
                    mask = np.isfinite(points3d).all(-1)
                    if key == "reference" and "reference_mask" in frame:
                        mask &= np.asarray(frame["reference_mask"], bool)
                    points3d, mask = coco_display_pose(points3d, mask)
                    for a, b in COCO_3D_SKELETON:
                        if not (mask[a] and mask[b]):
                            continue
                        right.plot(
                            points3d[[a, b], 0],
                            points3d[[a, b], 2],
                            points3d[[a, b], 1],
                            color=color,
                            alpha=alpha,
                            lw=2.2,
                        )
            right.set(
                xlim=(center[0] - radius, center[0] + radius),
                ylim=(center[2] - radius, center[2] + radius),
                zlim=(center[1] - radius, center[1] + radius),
                box_aspect=(1, 1, 1),
            )
            right.set_axis_off()
            right.view_init(15, -65)
            right.set_title("NRSfM | normalized 3D", color="#e8ecf0", fontsize=10)
            figure.canvas.draw()
            writer.append_data(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    finally:
        writer.close()
        plt.close(figure)
        if capture is not None:
            capture.release()
