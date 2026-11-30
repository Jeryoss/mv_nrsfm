import numpy as np
import pytest

from nrsfm_pose.studio.export import render_video


@pytest.fixture
def rendered(monkeypatch):
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    class Axis:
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
            return Axis()

    class Writer:
        count = 0
        options = None

        def append_data(self, frame):
            self.count += 1

        def close(self):
            pass

    writer = Writer()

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
