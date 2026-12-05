import numpy as np
import pytest

from nrsfm_pose.studio.export import render_video


@pytest.fixture
def rendered(monkeypatch):
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    class Axis:
        def __init__(self, dimension):
            self.dimension = dimension

        def plot(self, *args, **kwargs):
            writer.plots[self.dimension] += 1

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class Canvas:
        def draw(self):
            pass

        def buffer_rgba(self):
            return np.zeros((2, 2, 4), np.uint8)

    class Figure:
        canvas = Canvas()

        def add_subplot(self, *args, **kwargs):
            return Axis(3 if kwargs.get("projection") == "3d" else 2)

    class Writer:
        count = 0
        options = None
        plots = None

        def append_data(self, frame):
            self.count += 1

        def close(self):
            pass

    writer = Writer()
    writer.plots = {2: 0, 3: 0}

    def get_writer(path, **options):
        writer.options = options
        return writer

    monkeypatch.setattr(imageio, "get_writer", get_writer)
    monkeypatch.setattr(plt, "figure", lambda **kwargs: Figure())
    monkeypatch.setattr(plt, "close", lambda figure: None)
    return writer


@pytest.mark.parametrize("count", [605, 6000])
def test_mp4_export_keeps_all_frames(tmp_path, rendered, count):
    frame = {
        "valid": True,
        "time": 0,
        "pose": np.zeros((17, 3)).tolist(),
        "keypoints": [None],
    }
    meta = {
        "source": "Test",
        "views": [{"kind": "keypoints", "name": "View 01", "width": 64, "height": 64}],
    }
    render_video(tmp_path / "long.mp4", [frame] * count, meta, tmp_path, 0, 15, "mp4")
    assert rendered.count == count
    assert rendered.options["fps"] == 15


@pytest.mark.parametrize("count,fps", [(605, 15), (6000, 15), (607, 60), (23, 20)])
def test_gif_sampling_preserves_full_clip_duration(tmp_path, rendered, count, fps):
    frame = {
        "valid": True,
        "time": 0,
        "pose": np.zeros((17, 3)).tolist(),
        "keypoints": [None],
    }
    meta = {
        "source": "Test",
        "views": [{"kind": "keypoints", "name": "View 01", "width": 64, "height": 64}],
    }
    render_video(tmp_path / "long.gif", [frame] * count, meta, tmp_path, 0, fps, "gif")
    assert rendered.count <= 600
    assert len(rendered.options["duration"]) == rendered.count
    assert abs(sum(rendered.options["duration"]) - count * 1000 / fps) <= 5.01
    assert all(duration > 0 for duration in rendered.options["duration"])


def test_video_export_does_not_draw_synthetic_or_missing_face(tmp_path, rendered):
    mask = [False] * 5 + [True] * 12
    frame = {
        "valid": True,
        "time": 0,
        "pose": np.zeros((17, 3)).tolist(),
        "reference": np.zeros((17, 3)).tolist(),
        "reference_mask": mask,
        "keypoints": [np.zeros((17, 2)).tolist()],
        "keypoint_mask": [mask],
    }
    meta = {
        "source": "Test",
        "views": [
            {
                "kind": "keypoints",
                "name": "Body-only annotations",
                "width": 64,
                "height": 64,
            }
        ],
    }
    render_video(tmp_path / "masked.mp4", [frame], meta, tmp_path, 0, 15, "mp4")
    assert rendered.plots[2] == 12
    # 3D splits the shoulder bar at the derived neck; no facial crossbar.
    assert rendered.plots[3] == 18 + 13
