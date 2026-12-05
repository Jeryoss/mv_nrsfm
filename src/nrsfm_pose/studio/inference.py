"""Incremental reconstruction jobs. The model never receives reference 3D."""

from dataclasses import dataclass, field
import json
import threading
import time
import uuid

import numpy as np

from ..checkpoints import model_path, studio_models
from ..datasets import (
    align_pose_to_reference,
    aligned_body_error,
    load_archive,
    to_coco,
)
from ..lifter import PoseLifter, camera_oriented
from ..fitting import FittingCancelled, fit_sequence
from ..stream import KeypointState, OneEuroFilter
from ..skeleton import coco_observed_joints
from .reference import reference_scene
from .runtime import create_detector


def pose_fields(result, timestamp, archive, comparison, smoother=None):
    camera = result.cameras if result.cameras.ndim == 2 else result.cameras[0]
    shape = result.shape3d
    if not np.isfinite(shape).all() or not np.isfinite(camera).all():
        raise ValueError("model produced non-finite 3D output")
    hip = (shape[11] + shape[12]) / 2
    display = camera_oriented(shape - hip, camera)
    if smoother is not None:
        display = smoother.update(display, float(timestamp))
    fields = {
        "valid": True,
        "pose": display.tolist(),
        "canonical": shape.tolist(),
        "camera": camera.tolist(),
    }
    index = int(round(timestamp * archive["fps"])) if archive is not None else -1
    if (
        archive is not None
        and "reference3d" in archive
        and 0 <= index < len(archive["reference3d"])
    ):
        reference = to_coco(archive["reference3d"][index], archive["reference_layout"])
        if archive["reference_units"] == "mm":
            reference = reference / 1000
        reference_mask = np.isfinite(reference).all(-1) & coco_observed_joints(
            archive["reference_layout"]
        )
        if reference_mask[5:17].all():
            error, overlay = aligned_body_error(shape, reference)
            fields["error_mm"] = error
            overlay = camera_oriented(overlay - hip, camera)
            fields["reference"] = np.where(reference_mask[:, None], overlay, 0).tolist()
            fields["reference_mask"] = reference_mask.tolist()
            if comparison is not None:
                truth = comparison["points"][index]
                fields["reference_space"] = {
                    "pose": align_pose_to_reference(display, truth).tolist(),
                    "reference": np.where(reference_mask[:, None], truth, 0).tolist(),
                    "reference_mask": reference_mask.tolist(),
                    **{
                        key: value
                        for key, value in comparison.items()
                        if key != "points"
                    },
                }
    return fields


@dataclass
class Job:
    id: str
    session_id: str
    options: dict
    status: str = "queued"
    progress: float = 0
    message: str = "Queued"
    phase: str = "queued"
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    frames: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    optimized_frames: list = field(default_factory=list)
    optimization: dict = field(default_factory=dict)
    cancelled: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self, after=0, optimized_after=0):
        with self.lock:
            return {
                "id": self.id,
                "session_id": self.session_id,
                "status": self.status,
                "progress": self.progress,
                "message": self.message,
                "phase": self.phase,
                "elapsed_seconds": (self.finished_at or time.monotonic())
                - self.started_at,
                "frames": self.frames[after:],
                "cursor": len(self.frames),
                "metrics": dict(self.metrics),
                "options": self.options,
                "optimized_frames": self.optimized_frames[optimized_after:],
                "optimized_cursor": len(self.optimized_frames),
                "optimization": dict(self.optimization),
            }


class JobManager:
    def __init__(self, store):
        self.store, self.jobs = store, {}
        self.worker_lock = threading.Lock()
        self.models = {}
        self.detectors = {}

    def start(self, session_id, options):
        meta = self.store.get(session_id)
        if not meta["views"]:
            raise ValueError("no views are loaded")
        views = options["views"]
        if not 1 <= len(views) <= 6:
            raise ValueError("select between one and six reconstruction cameras")
        if len(set(views)) != len(views) or any(
            v < 0 or v >= len(meta["views"]) for v in views
        ):
            raise ValueError("invalid view selection")
        if options["mode"] == "single" and len(views) != 1:
            raise ValueError("single-view inference requires exactly one view")
        if options["mode"] == "multiview" and len(views) < 2:
            raise ValueError("multi-view inference requires at least two views")
        if options["model"] not in {
            item["id"] for item in studio_models(self.store.home)
        }:
            raise ValueError("checkpoint is not available in the standalone workbench")
        model_path(options["model"], self.store.home)
        if options["source"] == "keypoints" and "archive" not in meta:
            raise ValueError(
                "this session has no saved keypoints; select RGB detection"
            )
        if options["source"] == "rgb" and any(
            meta["views"][v]["kind"] == "keypoints" for v in views
        ):
            raise ValueError("selected views have no RGB images")
        if any(job.status in {"running", "queued"} for job in self.jobs.values()):
            raise ValueError("another reconstruction is active; cancel it first")
        job = Job(uuid.uuid4().hex, session_id, dict(options))
        self.jobs[job.id] = job
        threading.Thread(target=self._worker, args=(job,), daemon=True).start()
        return job

    def get(self, job_id):
        if job_id not in self.jobs:
            raise ValueError("job not found")
        return self.jobs[job_id]

    def _worker(self, job):
        captures = {}
        try:
            with self.worker_lock:
                self._run(job, captures)
        except FittingCancelled:
            with job.lock:
                job.status, job.message = "cancelled", "Cancelled"
                job.optimization["status"] = "cancelled"
        except Exception as error:
            with job.lock:
                job.status, job.message = "failed", str(error)
        finally:
            with job.lock:
                job.phase = job.status
                if job.finished_at is None:
                    job.finished_at = time.monotonic()
            for capture in captures.values():
                capture.release()

    def _run(self, job, captures):
        import cv2
        import torch

        meta = self.store.get(job.session_id)
        directory = self.store.directory(job.session_id)
        options = job.options
        with job.lock:
            job.status, job.message = "running", "Loading model"
            job.phase = "loading"
        model_file, model_meta = model_path(options["model"], self.store.home)
        if model_meta["layout"] != "coco17":
            raise ValueError(
                "Studio requires a COCO17 checkpoint; use the native API for H36M17"
            )
        model_key = (options["model"], options["device"])
        started = time.perf_counter()
        if model_key not in self.models:
            self.models[model_key] = PoseLifter.from_checkpoint(
                model_file, device=options["device"], layout=model_meta["layout"]
            )
        model = self.models[model_key]
        archive = (
            load_archive(directory / meta["archive"]) if "archive" in meta else None
        )
        comparison = None
        if archive is not None and "reference3d" in archive:
            truth = to_coco(archive["reference3d"], archive["reference_layout"])
            if archive["reference_units"] == "mm":
                truth = truth / 1000
            comparison = reference_scene(truth, meta.get("reference_up"))
        chosen = options["views"]
        offsets = options.get("offsets") or [
            float(view.get("offset", 0)) for view in meta["views"]
        ]
        if len(offsets) != len(meta["views"]) or not all(np.isfinite(offsets)):
            raise ValueError("one finite offset is required for each view")
        start = max(options["start"], max(-offsets[index] for index in chosen))
        end = min(
            options["end"] if options["end"] is not None else float("inf"),
            min(meta["views"][v]["duration"] - offsets[v] for v in chosen),
        )
        if archive is not None and options["source"] == "keypoints":
            end = min(
                end,
                (len(archive["keypoints2d"]) - 1) / archive["fps"]
                - max(offsets[v] for v in chosen),
            )
        if end < start:
            raise ValueError("selected views have no overlapping time range")
        source_fps = (
            archive["fps"]
            if options["source"] == "keypoints"
            else min(meta["views"][index].get("fps", meta["fps"]) for index in chosen)
        )
        sample_fps = min(options["fps"], source_fps)
        timestamps = np.arange(start, end + 0.5 / sample_fps, 1 / sample_fps)
        timestamps = timestamps[timestamps <= end + 1e-6][: options["max_frames"]]
        if not len(timestamps):
            timestamps = np.array([start])
        detector = None
        if options["source"] == "rgb":
            device = options["device"]
            if device not in self.detectors:
                self.detectors[device] = create_detector(device)
            detector = self.detectors[device]
        states = {index: KeypointState() for index in chosen}
        smoother = OneEuroFilter()
        times, detection_times, lift_times, errors = [], [], [], []
        failures = 0
        fitting_points, fitting_scores, fitting_indices = [], [], []
        fitting_anchors = []
        load_ms = (time.perf_counter() - started) * 1000
        with job.lock:
            job.phase = "preparing"
        for number, timestamp in enumerate(timestamps):
            if job.cancelled.is_set():
                with job.lock:
                    job.status, job.message = "cancelled", "Cancelled"
                break
            frame_started = time.perf_counter()
            selected_points, selected_scores, observed_scores = {}, {}, {}
            selected_anchors = {}
            all_points = [None] * len(meta["views"])
            all_masks = [None] * len(meta["views"])
            # All cameras get their own 2D overlays; only chosen cameras feed 3D.
            for view_index, view in enumerate(meta["views"]):
                source_time = timestamp + offsets[view_index]
                selected = view_index in states
                if not selected and not -1e-6 <= source_time <= view["duration"] + 1e-6:
                    continue
                if options["source"] == "keypoints":
                    index = int(round(source_time * archive["fps"]))
                    if not 0 <= index < len(archive["keypoints2d"]):
                        if selected:
                            raise ValueError(
                                "selected view has no keypoints at this time"
                            )
                        continue
                    raw = archive["keypoints2d"][index, view_index]
                    score = archive["confidence"][index, view_index]
                    if archive["layout"] != model.layout:
                        raw = to_coco(raw, archive["layout"])
                        score = to_coco(score[:, None], archive["layout"])[:, 0]
                else:
                    if view["kind"] == "keypoints":
                        continue
                    if view["kind"] == "image":
                        image = cv2.imread(str(directory / view["file"]))
                    else:
                        if view_index not in captures:
                            captures[view_index] = cv2.VideoCapture(
                                str(directory / view["file"])
                            )
                        capture = captures[view_index]
                        capture.set(cv2.CAP_PROP_POS_MSEC, source_time * 1000)
                        ok, image = capture.read()
                        if not ok:
                            if not selected:
                                continue
                            raise ValueError(
                                f"could not decode {view['name']} at {source_time:.3f}s"
                            )
                    if image is None:
                        if not selected:
                            continue
                        raise ValueError("image could not be decoded")
                    poses, confidences = detector(image)
                    if len(poses):
                        subject = int(np.argmax(np.mean(confidences, axis=1)))
                        raw, score = poses[subject], confidences[subject]
                    else:
                        raw, score = np.full((17, 2), np.nan), np.zeros(17)
                source_layout = (
                    archive["layout"] if options["source"] == "keypoints" else "coco17"
                )
                input_valid = (
                    np.isfinite(raw).all(-1)
                    & (score >= options["confidence"])
                    & (score > 0)
                )
                observed = input_valid & coco_observed_joints(source_layout)
                all_points[view_index] = np.where(np.isfinite(raw), raw, 0).tolist()
                all_masks[view_index] = observed.tolist()
                if selected:
                    filled, fraction = states[view_index].update(
                        raw, score, options["confidence"]
                    )
                    selected_points[view_index] = filled
                    selected_scores[view_index] = fraction
                    selected_anchors[view_index] = bool(input_valid[0])
                    observed_scores[view_index] = np.where(
                        observed, np.clip(score, 0, 1), 0
                    )
            points = [selected_points[index] for index in chosen]
            scores = [selected_scores[index] for index in chosen]
            detected_at = time.perf_counter()
            frame = {
                "index": number,
                "time": float(timestamp),
                "keypoints": all_points,
                "keypoint_mask": all_masks,
                "valid": False,
                "imputed_fraction": float(np.mean(scores)),
            }
            if any(
                value is None
                or np.linalg.norm(value - value[:1], axis=-1).mean() < 1e-6
                for value in points
            ):
                failures += 1
                frame["reason"] = "Missing or degenerate 2D pose"
            else:
                result = (
                    model.lift(points[0])
                    if options["mode"] == "single"
                    else model.lift_multiview(np.stack(points))
                )
                if options["device"] == "cuda":
                    torch.cuda.synchronize()
                frame.update(
                    pose_fields(
                        result,
                        timestamp,
                        archive,
                        comparison,
                        smoother
                        if options["smooth"] and meta.get("temporal", True)
                        else None,
                    )
                )
                if "error_mm" in frame:
                    errors.append(frame["error_mm"])
                if options.get("optimize"):
                    fitting_indices.append(number)
                    fitting_points.append(np.stack(points))
                    fitting_scores.append(
                        np.stack([observed_scores[index] for index in chosen])
                    )
                    fitting_anchors.append(
                        [selected_anchors[index] for index in chosen]
                    )
            finished = time.perf_counter()
            times.append((finished - frame_started) * 1000)
            detection_times.append((detected_at - frame_started) * 1000)
            lift_times.append((finished - detected_at) * 1000)
            with job.lock:
                job.frames.append(frame)
                job.progress = (
                    (number + 1)
                    / len(timestamps)
                    * (0.45 if options.get("optimize") else 1)
                )
                job.message = f"{number + 1} / {len(timestamps)} frames"
                job.metrics = {
                    "frames": number + 1,
                    "valid_frames": number + 1 - failures,
                    "failed_frames": failures,
                    "mean_ms": float(np.mean(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                    "processing_fps": float(1000 / np.mean(times)),
                    "input_ms": float(np.mean(detection_times)),
                    "lift_ms": float(np.mean(lift_times)),
                    "pmpjpe_mm": float(np.mean(errors)) if errors else None,
                    "model_load_ms": load_ms,
                    "source": options["source"],
                    "device": options["device"],
                    "input_device": options["device"]
                    if options["source"] == "rgb"
                    else "saved-keypoints",
                    "sample_fps": sample_fps,
                    "model": model_meta["label"],
                    "initialization_views": model_meta["trained_views"],
                    "selected_views": len(chosen),
                }
        if options.get("optimize") and not job.cancelled.is_set():
            self._fit(
                job,
                model,
                fitting_points,
                fitting_scores,
                fitting_anchors,
                fitting_indices,
                archive,
                comparison,
                meta,
                directory,
                model_meta,
            )
        with job.lock:
            if job.cancelled.is_set():
                job.status, job.message = "cancelled", "Cancelled"
                if (
                    options.get("optimize")
                    and job.optimization.get("status") != "complete"
                ):
                    job.optimization["status"] = "cancelled"
            elif job.status != "cancelled":
                job.status, job.message, job.progress = "complete", "Complete", 1.0
            job.phase = job.status
            job.finished_at = time.monotonic()
        output = {"session": meta, **job.snapshot()}
        (directory / "result.json").write_text(json.dumps(output))

    def _fit(
        self,
        job,
        model,
        points,
        scores,
        anchors,
        indices,
        archive,
        comparison,
        meta,
        directory,
        model_meta,
    ):
        import torch

        if not points:
            raise ValueError(
                "no reconstructed 2D observations available for offline fitting"
            )

        def progress(epoch, total, initial, best):
            with job.lock:
                job.progress = 0.45 + 0.4 * epoch / total
                job.message = f"Offline 2D fit {epoch} / {total}"
                job.optimization = {
                    "status": "fitting",
                    "epoch": epoch,
                    "epochs": total,
                    "initial_loss": initial,
                    "final_loss": best,
                }

        with job.lock:
            job.message = "Preparing offline 2D fit"
            job.phase = "fitting"
            job.optimization = {"status": "fitting"}
        fitted, report = fit_sequence(
            model.net,
            np.stack(points),
            np.stack(scores),
            anchor_valid=np.asarray(anchors, dtype=bool),
            epochs=job.options.get("fit_epochs", 100),
            learning_rate=job.options.get("fit_learning_rate", 5e-4),
            cancelled=job.cancelled.is_set,
            progress=progress,
        )
        lifter = PoseLifter(fitted, device=job.options["device"], layout=model.layout)
        smoother = (
            OneEuroFilter()
            if job.options["smooth"] and meta.get("temporal", True)
            else None
        )
        lookup = {index: value for index, value in zip(indices, points)}
        durations, errors = [], []
        with job.lock:
            job.phase = "reconstructing"
        for number, original in enumerate(job.frames):
            if job.cancelled.is_set():
                raise FittingCancelled()
            frame = dict(original)
            if original["valid"]:
                started = time.perf_counter()
                observations = lookup[original["index"]]
                result = (
                    lifter.lift(observations[0])
                    if job.options["mode"] == "single"
                    else lifter.lift_multiview(observations)
                )
                if job.options["device"] == "cuda":
                    torch.cuda.synchronize()
                frame.update(
                    pose_fields(result, original["time"], archive, comparison, smoother)
                )
                durations.append((time.perf_counter() - started) * 1000)
                if "error_mm" in frame:
                    errors.append(frame["error_mm"])
            with job.lock:
                job.optimized_frames.append(frame)
                job.progress = 0.85 + 0.15 * (number + 1) / len(job.frames)
                job.message = (
                    f"Reconstructing fitted pose {number + 1} / {len(job.frames)}"
                )
        if job.cancelled.is_set():
            raise FittingCancelled()
        checkpoint = directory / f"fitted_{job.id}.pt"
        torch.save(
            {
                "layout": model.layout,
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in fitted.state_dict().items()
                },
            },
            checkpoint,
        )
        observations = directory / f"fitting_observations_{job.id}.npz"
        np.savez_compressed(
            observations,
            keypoints2d=np.stack(points),
            confidence=np.stack(scores),
            anchor_valid=np.asarray(anchors, dtype=bool),
            timestamps=[job.frames[index]["time"] for index in indices],
            layout=model.layout,
        )
        report.update(
            {
                "checkpoint": checkpoint.name,
                "observations": observations.name,
                "initialization": model_meta["id"],
                "initialization_sha256": model_meta["sha256"],
                "initialization_views": model_meta["trained_views"],
                "selected_views": job.options["views"],
                "device": job.options["device"],
                "pmpjpe_mm": float(np.mean(errors)) if errors else None,
                "reference3d_used_for_fitting": False,
                "reference3d_used_for_evaluation": bool(errors),
                "mean_ms": float(np.mean(durations)),
                "p95_ms": float(np.percentile(durations, 95)),
            }
        )
        checkpoint.with_suffix(".json").write_text(json.dumps(report, indent=2))
        with job.lock:
            job.optimization = report
