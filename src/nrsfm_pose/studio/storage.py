import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from ..datasets import load_archive


class SessionStore:
    def __init__(self, home):
        self.home = Path(home)
        self.root = self.home / "sessions"
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, session_id):
        if not re.fullmatch(r"[a-f0-9]{32}", session_id):
            raise ValueError("invalid session identifier")
        return self.root / session_id

    def create(self, title, source="Local recordings"):
        session_id = uuid.uuid4().hex
        directory = self.directory(session_id)
        directory.mkdir()
        meta = {
            "id": session_id,
            "title": title,
            "source": source,
            "views": [],
            "fps": 30.0,
            "duration": 0.0,
            "temporal": True,
        }
        self.save(meta)
        return meta

    def save(self, meta):
        path = self.directory(meta["id"]) / "session.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta, indent=2))
        temporary.replace(path)

    def get(self, session_id):
        path = self.directory(session_id) / "session.json"
        if not path.is_file():
            raise ValueError("session not found")
        return json.loads(path.read_text())

    def samples(self):
        rows = []
        for path in sorted((self.home / "samples").glob("*/session.json")):
            meta = json.loads(path.read_text())
            rows.append(
                {
                    "id": path.parent.name,
                    "title": meta["title"],
                    "source": meta["source"],
                }
            )
        return rows

    def open_sample(self, sample_id):
        if not re.fullmatch(r"[a-z0-9_-]+", sample_id):
            raise ValueError("invalid sample identifier")
        source = self.home / "samples" / sample_id
        if not (source / "session.json").is_file():
            raise ValueError("sample is not installed")
        meta = json.loads((source / "session.json").read_text())
        new = self.create(meta["title"], meta["source"])
        for entry in source.iterdir():
            if entry.is_file() and entry.name != "session.json":
                shutil.copy2(entry, self.directory(new["id"]) / entry.name)
        meta["id"] = new["id"]
        meta["sample_id"] = sample_id
        if meta.get("archive"):
            archive = load_archive(source / meta["archive"])
            meta["has_reference"] = "reference3d" in archive
        self.save(meta)
        return meta

    def attach_archive(self, meta, path):
        data = load_archive(path)
        meta["archive"] = "keypoints.npz"
        meta["has_reference"] = "reference3d" in data
        meta["fps"] = data["fps"]
        meta["duration"] = (len(data["keypoints2d"]) - 1) / data["fps"]
        meta["keypoint_duration"] = meta["duration"]
        if not meta["views"]:
            for index in range(data["keypoints2d"].shape[1]):
                meta["views"].append(
                    {
                        "id": str(index),
                        "name": f"View {index + 1:02d}",
                        "kind": "keypoints",
                        "width": 1000,
                        "height": 1000,
                        "duration": meta["duration"],
                        "fps": data["fps"],
                        "offset": 0.0,
                    }
                )
        self.save(meta)


def probe_video(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("video could not be opened")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if not 0 < fps <= 240 or frames < 1 or max(width, height) > 8192:
            raise ValueError("unsupported video frame rate, dimensions, or duration")
        return {
            "fps": fps,
            "duration": (frames - 1) / fps,
            "width": width,
            "height": height,
            "frames": frames,
        }
    finally:
        capture.release()


def normalize_video(source, destination):
    """Convert uploaded media to a muted, browser-compatible H.264 MP4."""
    import imageio_ffmpeg

    original = probe_video(source)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=300,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError(
            "video conversion timed out; use a shorter recording"
        ) from error
    except (subprocess.CalledProcessError, OSError) as error:
        raise ValueError(
            "video could not be converted to browser-compatible MP4"
        ) from error
    normalized = probe_video(destination)
    if normalized["frames"] != original["frames"]:
        raise ValueError("video conversion changed the frame count")
    return normalized
