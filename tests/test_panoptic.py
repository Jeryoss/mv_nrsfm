import io
import json
from pathlib import Path
import tarfile
from urllib.error import URLError

import imageio.v2 as imageio
import numpy as np
import pytest

from nrsfm_pose import panoptic
from nrsfm_pose.checkpoints import sha256
from nrsfm_pose.datasets import load_archive


@pytest.fixture
def demo_sources(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    video = cache / "source.mp4"
    with imageio.get_writer(
        video, fps=30000 / 1001, codec="libx264", macro_block_size=1
    ) as writer:
        for frame in range(101):
            writer.append_data(np.full((32, 32, 3), frame, np.uint8))
    sources = {}
    for camera in panoptic.CAMERAS:
        path = cache / f"hd_{camera}.mp4"
        path.write_bytes(video.read_bytes())
        sources[path.name] = sha256(path)
    reference = cache / "hdPose3d_stage1_coco19.tar"
    joints = np.column_stack([np.arange(57).reshape(19, 3), np.ones(19)]).tolist()
    with tarfile.open(reference, "w") as archive:
        for frame in range(0, 101, 3):
            content = json.dumps(
                {"bodies": [{"id": 0, "joints19": np.ravel(joints).tolist()}]}
            ).encode()
            info = tarfile.TarInfo(
                f"hdPose3d_stage1_coco19/body3DScene_{frame:08d}.json"
            )
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    sources[reference.name] = sha256(reference)
    monkeypatch.setattr(panoptic, "SOURCES", sources)
    calls = []

    def detector(image):
        calls.append(image.shape)
        return np.arange(34, dtype=np.float32).reshape(1, 17, 2), np.ones(
            (1, 17), np.float32
        )

    monkeypatch.setattr(
        "nrsfm_pose.studio.runtime.create_detector", lambda device: detector
    )
    return cache, calls


def test_demo_requires_dataset_terms_before_touching_disk(tmp_path):
    home = tmp_path / "not-created"
    with pytest.raises(ValueError, match="accept"):
        panoptic.prepare_demo(home=home)
    assert not home.exists()


def test_six_camera_demo_works_without_any_existing_sample(tmp_path, demo_sources):
    cache, calls = demo_sources
    home = tmp_path / "fresh"
    report = panoptic.prepare_demo(
        home=home, cache=cache, offline=True, accept_terms=True
    )
    assert report["frames"] == 34 and report["views"] == 6
    target = Path(report["sample"])
    assert len(calls) == 34 * 6
    assert all(shape == (32, 32, 3) for shape in calls)
    archive = load_archive(target / "keypoints.npz")
    assert archive["keypoints2d"].shape == (34, 6, 17, 2)
    assert np.array_equal(archive["keypoints2d"][0, 0], np.arange(34).reshape(17, 2))
    assert np.allclose(archive["reference3d"][0, 0], [0.03, 0.04, 0.05])
    meta = json.loads((target / "session.json").read_text())
    assert [view["id"] for view in meta["views"]] == list(panoptic.CAMERAS)
    assert meta["provenance"]["calibration_used_for_lifting"] is False
    assert "not MIT" in meta["provenance"]["license"]
    assert not (home / "samples/panoptic-pose1-3v").exists()
    again = panoptic.prepare_demo(home=home, offline=True, accept_terms=True)
    assert again == report
    assert len(calls) == 34 * 6
    (target / "view_0.mp4").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        panoptic.prepare_demo(home=home, offline=True, accept_terms=True)


def test_detector_failure_does_not_publish_a_partial_sample(
    tmp_path, demo_sources, monkeypatch
):
    cache, _ = demo_sources

    def reject(device):
        def detector(image):
            raise RuntimeError("detector failed")

        return detector

    monkeypatch.setattr("nrsfm_pose.studio.runtime.create_detector", reject)
    home = tmp_path / "fresh"
    with pytest.raises(RuntimeError, match="detector failed"):
        panoptic.prepare_demo(home=home, cache=cache, offline=True, accept_terms=True)
    assert not (home / "samples" / panoptic.SAMPLE_ID).exists()
    assert not list((home / "samples").glob(".panoptic-*"))
    assert len(list(cache.glob("hd_*.mp4"))) == 6


def test_cache_corruption_is_not_silently_replaced(tmp_path, demo_sources):
    cache, calls = demo_sources
    source = cache / "hd_00_13.mp4"
    source.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        panoptic.prepare_demo(
            home=tmp_path / "fresh", cache=cache, offline=True, accept_terms=True
        )
    assert source.read_bytes() == b"corrupt"
    assert not calls


def test_source_download_uses_official_mirror_and_checks_hash(tmp_path, monkeypatch):
    payload = b"pinned sample"
    source = tmp_path / "hash-source"
    source.write_bytes(payload)
    monkeypatch.setattr(panoptic, "SOURCES", {"clip.mp4": sha256(source)})
    calls = []

    def download(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise URLError("CMU unavailable")
        return io.BytesIO(payload)

    monkeypatch.setattr(panoptic, "urlopen", download)
    assert panoptic._source(tmp_path, "clip.mp4").read_bytes() == payload
    assert calls[0].startswith(panoptic.ENDPOINTS[0])
    assert calls[1].startswith(panoptic.ENDPOINTS[1])
    assert not list(tmp_path.glob("*.part"))


def test_offline_missing_source_does_not_download(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("offline preparation attempted a dataset download")

    monkeypatch.setattr(panoptic, "urlopen", reject)
    with pytest.raises(ValueError, match="not cached"):
        panoptic._source(tmp_path, "hd_00_13.mp4", offline=True)
