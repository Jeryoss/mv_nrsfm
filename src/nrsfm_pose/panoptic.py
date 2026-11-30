"""Reproduce one six-camera demo from hash-pinned, official Panoptic sources."""

from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from .checkpoints import data_home, sha256
from .datasets import load_archive

SAMPLE_ID = "panoptic-pose1-6v"
SEQUENCE = "171204_pose1_sample"
CAMERAS = ("00_13", "00_10", "00_28", "00_01", "00_07", "00_17")
ENDPOINTS = (
    "http://domedb.perception.cs.cmu.edu",
    "http://vcl.snu.ac.kr/panoptic",
)
SOURCES = {
    "hd_00_13.mp4": "84fc9736b67805148d84a3a35de2232c58b1a9adeb7bcb44c10c6e7f029ed7f7",
    "hd_00_10.mp4": "b5ca13bd55d1c7bca399c25273bce82d4c93e098542572042161a09c1f38e58b",
    "hd_00_28.mp4": "93a154d061ae4ff2218f9cda3ee6abc54738d19e1e7fdd16fa44d5aca1dc8fe2",
    "hd_00_01.mp4": "ad5bf2bbc0172c42d4b8d7ad79d09828ac0b8257898d9c2668ecbe926589e6bc",
    "hd_00_07.mp4": "4d0f99ac882cd9862ee49ca6bc716e4ae91db61d8144af0c4154ae3f9c208699",
    "hd_00_17.mp4": "43c041b54b934c2bc0ea2beb64f707b43524762cb4b2a92b171fc5cc36bd2abc",
    "hdPose3d_stage1_coco19.tar": "1c38ba02a17b048490992649a76a7a26986b65753f2066dda447882c32d2facf",
}
PANOPTIC_TO_COCO = [1, 15, 17, 16, 18, 3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14]
RECIPE_VERSION = 1


def _source(cache, name, *, offline=False):
    destination = cache / name
    if destination.exists():
        if sha256(destination) != SOURCES[name]:
            raise ValueError(
                f"cached source checksum mismatch: {name}; remove it and retry"
            )
        return destination
    if offline:
        raise ValueError(f"source is not cached: {name}")
    relative = f"videos/hd_shared_crf20/{name}" if name.endswith(".mp4") else name
    errors = []
    for endpoint in ENDPOINTS:
        url = f"{endpoint}/webdata/dataset/{SEQUENCE}/{relative}"
        print(f"Downloading {name} from {endpoint}", flush=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            with urlopen(url, timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            if sha256(partial) != SOURCES[name]:
                raise ValueError(f"downloaded source checksum mismatch: {name}")
            partial.replace(destination)
            return destination
        except (URLError, OSError, ValueError) as error:
            partial.unlink(missing_ok=True)
            errors.append(str(error))
    raise ValueError(f"could not download {name}: {'; '.join(errors)}")


def _reference(source, frame_ids):
    result = np.full((len(frame_ids), 17, 3), np.nan, np.float32)
    with tarfile.open(source) as archive:
        for index, frame in enumerate(frame_ids):
            name = f"hdPose3d_stage1_coco19/body3DScene_{frame:08d}.json"
            member = archive.getmember(name)
            if not member.isfile() or member.size > 1_000_000:
                raise ValueError(f"invalid reference annotation: {name}")
            with archive.extractfile(member) as stream:
                bodies = json.load(stream)["bodies"]
            person = next((body for body in bodies if body["id"] == 0), None)
            if person is None:
                continue
            joints = np.asarray(person["joints19"], np.float32).reshape(19, 4)
            joints = joints[PANOPTIC_TO_COCO]
            result[index] = joints[:, :3] / 100.0
            result[index, joints[:, 3] < 0.1] = np.nan
    if not np.isfinite(result[:, 5:]).all():
        raise ValueError("the demo reference is missing body joints")
    return result


def _validate_sample(target):
    meta = json.loads((target / "session.json").read_text())
    if meta.get("provenance", {}).get("recipe_version") != RECIPE_VERSION:
        raise ValueError(
            "existing sample uses another recipe; keep it or use a new NRSFM_HOME"
        )
    for name, expected in meta["provenance"]["files"].items():
        if Path(name).name != name or sha256(target / name) != expected:
            raise ValueError(f"installed sample checksum mismatch: {name}")
    data = load_archive(target / meta["archive"])
    if data["keypoints2d"].shape != (34, 6, 17, 2):
        raise ValueError("installed sample does not match the six-camera recipe")
    return {"sample": str(target), "frames": 34, "views": 6}


def prepare_demo(
    *, accept_terms=False, home=None, device="cpu", cache=None, offline=False
):
    """Download sources locally and predict 2D; never project reference 3D."""
    if not accept_terms:
        raise ValueError(
            "accept the Panoptic non-commercial research terms before downloading"
        )
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    root = Path(home) if home else data_home()
    target = root / "samples" / SAMPLE_ID
    if target.exists():
        return _validate_sample(target)
    cache = Path(cache) if cache else root / "cache" / f"panoptic-{SEQUENCE}"
    cache.mkdir(parents=True, exist_ok=True)
    sources = {name: _source(cache, name, offline=offline) for name in SOURCES}
    # Reference annotations are read independently; the detector receives only RGB.
    frame_ids = np.arange(0, 101, 3)
    reference = _reference(sources["hdPose3d_stage1_coco19.tar"], frame_ids)
    from .studio.runtime import create_detector
    from .studio.storage import probe_video
    import cv2

    import os

    os.environ.setdefault("XDG_CACHE_HOME", str(root / "cache"))
    detector = create_detector(device)
    points = np.full((len(frame_ids), 6, 17, 2), np.nan, np.float32)
    scores = np.zeros(points.shape[:-1], np.float32)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".panoptic-", dir=target.parent) as temporary:
        stage = Path(temporary) / SAMPLE_ID
        stage.mkdir()
        views = []
        for view, camera in enumerate(CAMERAS):
            source = sources[f"hd_{camera}.mp4"]
            info = probe_video(source)
            if info["frames"] != 101 or not np.isclose(info["fps"], 30000 / 1001):
                raise ValueError(
                    f"source does not match the pinned synchronized clip: {camera}"
                )
            capture = cv2.VideoCapture(str(source))
            try:
                for index, frame in enumerate(frame_ids):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f"cannot decode {camera} frame {frame}")
                    poses, confidence = detector(image)
                    if len(poses):
                        person = int(np.argmax(np.mean(confidence, axis=1)))
                        points[index, view] = poses[person]
                        scores[index, view] = confidence[person]
            finally:
                capture.release()
            filename = f"view_{view}.mp4"
            shutil.copyfile(source, stage / filename)
            views.append(
                {
                    "id": camera,
                    "name": f"HD {camera}",
                    "file": filename,
                    "kind": "video",
                    "offset": 0.0,
                    **info,
                }
            )
            print(f"Prepared camera {view + 1}/6: {camera}", flush=True)
        fps = views[0]["fps"] / 3
        np.savez_compressed(
            stage / "keypoints.npz",
            keypoints2d=points,
            confidence=scores,
            reference3d=reference,
            reference_layout="coco17",
            reference_units="m",
            fps=fps,
            layout="coco17",
            source_frame_indices=frame_ids,
        )
        files = {path.name: sha256(path) for path in stage.iterdir()}
        meta = {
            "title": "Panoptic / real synchronized six-view motion",
            "source": "CMU Panoptic / real cameras",
            "input_kind": "Saved RTMPose / real RGB",
            "views": views,
            "fps": fps,
            "duration": views[0]["duration"],
            "temporal": True,
            "archive": "keypoints.npz",
            "keypoint_duration": (len(frame_ids) - 1) / fps,
            "reference_up": "-y",
            "provenance": {
                "recipe_version": RECIPE_VERSION,
                "dataset": "CMU Panoptic Studio",
                "sequence": SEQUENCE,
                "cameras": list(CAMERAS),
                "source_sha256": SOURCES,
                "files": files,
                "detector": "RTMPose balanced / ONNX Runtime",
                "rtmlib_version": version("rtmlib"),
                "detector_device": device,
                "observations": "Predicted from RGB every third source frame",
                "person_selection": "Highest mean 2D confidence, independently per view",
                "reference": "Official body id 0; cm converted to m; evaluation only",
                "calibration_used_for_lifting": False,
                "license": "Panoptic non-commercial research terms; not MIT",
                "terms": "https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox#license",
                "citation": "Joo et al., Panoptic Studio, ICCV 2015",
            },
        }
        (stage / "session.json").write_text(json.dumps(meta, indent=2) + "\n")
        report = _validate_sample(stage)
        stage.rename(target)
    return {**report, "sample": str(target)}
