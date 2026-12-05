import io
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest


def upload(client, raw):
    response = client.post(
        "/api/sessions/upload",
        files=[("files", ("clip.npz", raw, "application/octet-stream"))],
    )
    assert response.status_code == 200, response.text
    return response.json()


def infer(client, session, **options):
    payload = {"model": "test-single", "views": [0], **options}
    response = client.post(f"/api/sessions/{session['id']}/infer", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = client.get(f"/api/jobs/{job_id}").json()
        if result["status"] in {"complete", "failed", "cancelled"}:
            return result
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_health_and_static_assets(app):
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert "NRSfM Studio" in client.get("/").text
        assert client.get("/static/vendor/three.module.js").status_code == 200
        assert client.get("/").headers["cache-control"] == "no-cache"
        assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
        assert len(client.get("/api/config").json()["models"]) == 2


def test_habitat_demo_checkpoint_is_archived_not_offered_or_run(app, archive_bytes):
    import json

    manifest = app.state.store.home / "models/manifest.json"
    models = json.loads(manifest.read_text())
    models.append({**models[0], "id": "single-habitat", "label": "Habitat demo"})
    models.append({**models[0], "id": "archived", "scope": "habitat-demo"})
    manifest.write_text(json.dumps(models))
    with TestClient(app) as client:
        offered = client.get("/api/config").json()["models"]
        assert {model["id"] for model in offered} == {"test-single", "test-multi"}
        session = upload(client, archive_bytes)
        for model in ("single-habitat", "archived"):
            rejected = client.post(
                f"/api/sessions/{session['id']}/infer",
                json={"model": model, "views": [0]},
            )
            assert rejected.status_code == 400
        assert (app.state.store.home / "models/test.pt").is_file()


def test_upload_infer_and_export(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        result = infer(client, session)
        assert result["status"] == "complete", result
        assert result["phase"] == "complete"
        assert result["elapsed_seconds"] >= 0
        assert result["metrics"]["valid_frames"] == 6
        assert result["metrics"]["p95_ms"] > 0
        assert len(result["frames"][0]["pose"]) == 17
        archive = client.get(f"/api/jobs/{result['id']}/export/npz")
        assert archive.status_code == 200
        with np.load(io.BytesIO(archive.content), allow_pickle=False) as data:
            assert data["pose3d"].shape == (6, 17, 3)
        assert (
            client.get(f"/api/jobs/{result['id']}/export/json").json()["metrics"][
                "frames"
            ]
            == 6
        )


def test_multiview_inference(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        result = infer(
            client, session, mode="multiview", model="test-multi", views=[0, 1, 2]
        )
        assert result["status"] == "complete", result


def test_h36m_proxy_faces_are_masked_in_all_views_and_exports(app, archive_bytes):
    import json

    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    data.update(layout="h36m17", reference_layout="h36m17")
    stream = io.BytesIO()
    np.savez(stream, **data)
    with TestClient(app) as client:
        result = infer(client, upload(client, stream.getvalue()))
        assert result["status"] == "complete", result
        for frame in result["frames"]:
            assert frame["keypoint_mask"] == [[False] * 5 + [True] * 12] * 3
            assert frame["reference_mask"] == [False] * 5 + [True] * 12
        exported = client.get(f"/api/jobs/{result['id']}/export/json").json()
        assert exported["layout"] == "coco17"
        assert exported["joint_names"][:3] == ["nose", "left_eye", "right_eye"]
        with np.load(
            io.BytesIO(client.get(f"/api/jobs/{result['id']}/export/npz").content)
        ) as archive:
            assert json.loads(str(archive["metadata"]))["layout"] == "coco17"


def test_missing_face_does_not_disable_reference_metrics(app, archive_bytes):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    data["reference3d"][:, :5] = np.nan
    stream = io.BytesIO()
    np.savez(stream, **data)
    with TestClient(app) as client:
        result = infer(client, upload(client, stream.getvalue()))
        assert result["status"] == "complete", result
        assert all(
            "error_mm" in frame and "reference_space" in frame
            for frame in result["frames"]
        )


def test_reference_change_does_not_change_prediction(app, archive_bytes):
    with TestClient(app) as client:
        first = infer(client, upload(client, archive_bytes))
        with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
            data = dict(original)
        data["reference3d"] = data["reference3d"] * 4 + 100
        stream = io.BytesIO()
        np.savez(stream, **data)
        second = infer(client, upload(client, stream.getvalue()))
        assert np.array_equal(
            np.array([f["canonical"] for f in first["frames"]]),
            np.array([f["canonical"] for f in second["frames"]]),
        )
        for field in ["pose", "camera"]:
            assert np.array_equal(
                [frame[field] for frame in first["frames"]],
                [frame[field] for frame in second["frames"]],
            )
        assert "reference_space" in first["frames"][0]
        assert (
            first["frames"][0]["reference_space"]["floor_source"] == "reference ankles"
        )


def test_ground_truth_controls_match_reference_availability(app, archive_bytes):
    with TestClient(app) as client:
        present = upload(client, archive_bytes)
        assert present["has_reference"] is True
        with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
            data = {
                key: original[key]
                for key in original.files
                if not key.startswith("reference")
            }
        stream = io.BytesIO()
        np.savez(stream, **data)
        absent = upload(client, stream.getvalue())
        assert absent["has_reference"] is False
        result = infer(client, absent)
        assert all("reference_space" not in frame for frame in result["frames"])


def test_open_sample_retains_sample_id(app, archive_bytes):
    import json

    source = app.state.store.home / "samples/real-example"
    source.mkdir(parents=True)
    (source / "keypoints.npz").write_bytes(archive_bytes)
    (source / "session.json").write_text(
        json.dumps(
            {
                "title": "Real example",
                "source": "Test",
                "archive": "keypoints.npz",
                "views": [],
            }
        )
    )
    with TestClient(app) as client:
        response = client.post("/api/samples/real-example")
    assert response.status_code == 200
    assert response.json()["sample_id"] == "real-example"
    assert response.json()["has_reference"] is True


def test_sampled_offsets_limit_common_time(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        result = infer(client, session, offsets=[0.2, 0, 0], fps=10)
        assert result["status"] == "complete"
        assert result["frames"][-1]["time"] <= 0.3 + 1e-6


def test_negative_offset_preserves_every_selected_frame(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        baseline = infer(client, session, fps=10)
        result = infer(client, session, offsets=[-0.2, 0, 0], fps=10)
    assert result["status"] == "complete", result
    assert result["metrics"]["valid_frames"] == 6
    assert np.allclose(
        [frame["time"] for frame in result["frames"]], np.arange(6) / 10 + 0.2
    )
    assert np.allclose(
        [frame["canonical"] for frame in result["frames"]],
        [frame["canonical"] for frame in baseline["frames"]],
    )
    assert all(
        "reference" not in frame and "error_mm" not in frame
        for frame in result["frames"][-2:]
    )


@pytest.mark.parametrize("multiview", [False, True])
def test_degenerate_frame_is_skipped_without_aborting(app, archive_bytes, multiview):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    data["keypoints2d"][2, 0] = 0
    stream = io.BytesIO()
    np.savez(stream, **data)
    options = (
        {"model": "test-multi", "mode": "multiview", "views": [0, 1, 2]}
        if multiview
        else {}
    )
    with TestClient(app) as client:
        result = infer(client, upload(client, stream.getvalue()), **options)
        assert result["status"] == "complete", result
        assert result["metrics"]["valid_frames"] == 5
        assert result["metrics"]["failed_frames"] == 1
        assert not result["frames"][2]["valid"]
        assert "degenerate" in result["frames"][2]["reason"]
        assert result["frames"][-1]["valid"]
        exported = client.get(f"/api/jobs/{result['id']}/export/npz")
    with np.load(io.BytesIO(exported.content), allow_pickle=False) as output:
        assert output["pose3d"].shape == (6, 17, 3)
        assert np.isnan(output["pose3d"][2]).all()
        assert output["valid"].tolist() == [True, True, False, True, True, True]


def camera_video(tmp_path):
    import cv2

    path = tmp_path / "upload.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    try:
        assert writer.isOpened()
        for index in range(6):
            writer.write(np.full((64, 64, 3), index * 25, np.uint8))
    finally:
        writer.release()
    return path


def test_avi_upload_becomes_browser_compatible_mp4(app, tmp_path):
    import cv2

    source = camera_video(tmp_path)
    before = source.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/api/sessions/upload",
            files=[("files", ("clip.avi", before, "video/x-msvideo"))],
        )
        assert response.status_code == 200, response.text
        meta = response.json()
        view = meta["views"][0]
        assert view["file"] == "view_0.mp4"
        assert view["frames"] == 6 and view["fps"] == 10
        assert (
            client.get(f"/api/sessions/{meta['id']}/media/{view['file']}").headers[
                "content-type"
            ]
            == "video/mp4"
        )
    assert source.read_bytes() == before
    directory = app.state.store.directory(meta["id"])
    assert not list(directory.glob("upload_*"))
    capture = cv2.VideoCapture(str(directory / view["file"]))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        assert "".join(chr((fourcc >> (8 * index)) & 255) for index in range(4)) in {
            "avc1",
            "h264",
        }
        assert capture.read()[0]
    finally:
        capture.release()


def test_conversion_failure_removes_only_incomplete_upload(app, monkeypatch):
    from nrsfm_pose.studio import app as studio_app

    def reject(*args):
        raise ValueError("video conversion failed")

    existing = app.state.store.create("Keep this session")
    monkeypatch.setattr(studio_app, "normalize_video", reject)
    with TestClient(app) as client:
        response = client.post(
            "/api/sessions/upload", files=[("files", ("clip.avi", b"data"))]
        )
    assert response.status_code == 400
    assert [path.name for path in app.state.store.root.iterdir()] == [existing["id"]]


def test_video_conversion_timeout_is_a_clear_error(tmp_path, monkeypatch):
    import subprocess
    from nrsfm_pose.studio.storage import normalize_video

    video = camera_video(tmp_path)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ValueError, match="conversion timed out"):
        normalize_video(video, tmp_path / "converted.mp4")


@pytest.mark.parametrize("archive_fps", [1, 10])
def test_rgb_timing_is_not_limited_by_optional_keypoints(
    app, archive_bytes, tmp_path, archive_fps
):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    data["keypoints2d"] = data["keypoints2d"][:2, :1]
    data["confidence"] = data["confidence"][:2, :1]
    data["reference3d"] = data["reference3d"][:2]
    data["fps"] = archive_fps
    stream = io.BytesIO()
    np.savez(stream, **data)
    video = camera_video(tmp_path)
    app.state.manager.detectors["cpu"] = lambda image: (
        np.arange(34, dtype=np.float32).reshape(1, 17, 2),
        np.ones((1, 17), np.float32),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/sessions/upload",
            files=[
                ("files", ("video.avi", video.read_bytes())),
                ("files", ("keypoints.npz", stream.getvalue())),
            ],
        )
        assert response.status_code == 200, response.text
        result = infer(client, response.json(), source="rgb", fps=10)
    assert result["status"] == "complete", result
    assert result["metrics"]["valid_frames"] == 6
    assert result["metrics"]["sample_fps"] == 10


def test_all_camera_poses_are_returned_for_single_view_inference(app, archive_bytes):
    with TestClient(app) as client:
        result = infer(client, upload(client, archive_bytes))
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as data:
        assert np.allclose(
            [frame["keypoints"] for frame in result["frames"]], data["keypoints2d"]
        )


def test_unselected_observations_do_not_change_reconstruction(app, archive_bytes):
    with TestClient(app) as client:
        first = infer(client, upload(client, archive_bytes))
        with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
            data = dict(original)
        data["keypoints2d"][:, 1:] *= 3
        data["confidence"][:, 1:] = 0
        stream = io.BytesIO()
        np.savez(stream, **data)
        second = infer(client, upload(client, stream.getvalue()))
    assert np.array_equal(
        [frame["canonical"] for frame in first["frames"]],
        [frame["canonical"] for frame in second["frames"]],
    )
    assert [frame["imputed_fraction"] for frame in first["frames"]] == [
        frame["imputed_fraction"] for frame in second["frames"]
    ]
    assert first["frames"][0]["keypoints"][1] != second["frames"][0]["keypoints"][1]


def test_out_of_range_preview_cameras_do_not_limit_reconstruction(app, archive_bytes):
    with TestClient(app) as client:
        result = infer(
            client, upload(client, archive_bytes), offsets=[0, -1, 1], fps=10
        )
    assert result["status"] == "complete", result
    assert result["metrics"]["valid_frames"] == 6
    assert all(frame["keypoints"][0] is not None for frame in result["frames"])
    assert all(frame["keypoints"][1:] == [None, None] for frame in result["frames"])


def test_rgb_detector_runs_on_all_available_camera_images(app):
    import cv2

    store = app.state.store
    session = store.create("Camera overlay test")
    session["temporal"] = False
    calls = []

    def detector(image):
        marker = int(image[0, 0, 0])
        calls.append(marker)
        points = np.arange(34, dtype=np.float32).reshape(1, 17, 2) + marker
        return points, np.ones((1, 17), dtype=np.float32)

    app.state.manager.detectors["cpu"] = detector
    for index in range(3):
        filename = f"camera-{index}.png"
        cv2.imwrite(
            str(store.directory(session["id"]) / filename),
            np.full((64, 64, 3), index + 10, dtype=np.uint8),
        )
        session["views"].append(
            {
                "name": f"Camera {index}",
                "kind": "image",
                "file": filename,
                "duration": 0,
            }
        )
    # A preview-only camera with no decoded frame must not fail the 3D job.
    session["views"].append(
        {"name": "Unavailable", "kind": "image", "file": "missing.png", "duration": 0}
    )
    store.save(session)
    with TestClient(app) as client:
        result = infer(client, session, source="rgb", max_frames=1)
    assert result["status"] == "complete", result
    assert calls == [10, 11, 12]
    assert all(len(points) == 17 for points in result["frames"][0]["keypoints"][:3])
    assert result["frames"][0]["keypoints"][3] is None


def test_malformed_upload_and_external_origin(app):
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/sessions/upload", files=[("files", ("x.npz", b"bad"))]
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/sessions/upload", files=[("files", ("x.py", b"bad"))]
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/samples/x", headers={"Origin": "https://external.invalid"}
            ).status_code
            == 403
        )
        assert client.get("/api/sessions/not-valid").status_code == 400


@pytest.mark.parametrize("training_views", [1, 3, 4, 5])
@pytest.mark.parametrize("input_views", [1, 2, 3, 4, 5, 6])
def test_training_and_input_view_counts_are_independent(
    app, archive_bytes, training_views, input_views
):
    import json

    from nrsfm_pose.lifter import PoseLifter

    manifest = app.state.store.home / "models/manifest.json"
    model = json.loads(manifest.read_text())[0]
    model.update(
        id="cross-view",
        mode="single" if training_views == 1 else "multiview",
        trained_views=training_views,
    )
    manifest.write_text(json.dumps([model]))
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    for key in ("keypoints2d", "confidence"):
        data[key] = np.concatenate([data[key], data[key]], axis=1)
    stream = io.BytesIO()
    np.savez(stream, **data)
    with TestClient(app) as client:
        session = upload(client, stream.getvalue())
        result = infer(
            client,
            session,
            model="cross-view",
            mode="single" if input_views == 1 else "multiview",
            views=list(range(input_views)),
            smooth=False,
        )
    assert result["status"] == "complete", result
    assert result["metrics"]["valid_frames"] == 6
    assert result["metrics"]["initialization_views"] == training_views
    assert result["metrics"]["selected_views"] == input_views
    lifter = PoseLifter.from_checkpoint(app.state.store.home / "models/test.pt")
    inputs = data["keypoints2d"][0, :input_views]
    expected = (
        lifter.lift(inputs[0]) if input_views == 1 else lifter.lift_multiview(inputs)
    )
    assert np.allclose(result["frames"][0]["canonical"], expected.shape3d)


@pytest.mark.parametrize(
    "mode, views", [("single", [0, 1]), ("multiview", [0]), ("single", [])]
)
def test_input_mode_still_requires_a_valid_camera_selection(
    app, archive_bytes, mode, views
):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        response = client.post(
            f"/api/sessions/{session['id']}/infer",
            json={"model": "test-multi", "mode": mode, "views": views},
        )
    assert response.status_code in {400, 422}


def test_cursor_does_not_repeat_frames(app, archive_bytes):
    with TestClient(app) as client:
        result = infer(client, upload(client, archive_bytes))
        assert client.get(f"/api/jobs/{result['id']}?after=6").json()["frames"] == []


def test_video_and_gif_exports(app, archive_bytes, tmp_path):
    import cv2
    from PIL import Image

    with TestClient(app) as client:
        result = infer(client, upload(client, archive_bytes), max_frames=3, fps=15)
        for kind in ("mp4", "gif"):
            response = client.get(f"/api/jobs/{result['id']}/export/{kind}")
            assert response.status_code == 200, response.text
            path = tmp_path / f"demo.{kind}"
            path.write_bytes(response.content)
            if kind == "gif":
                with Image.open(path) as image:
                    assert image.n_frames == 3
                    duration = 0
                    for index in range(image.n_frames):
                        image.seek(index)
                        duration += image.info["duration"]
                    assert duration == 300
            else:
                capture = cv2.VideoCapture(str(path))
                try:
                    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
                    assert capture.read()[0]
                finally:
                    capture.release()


def test_export_uses_reconstruction_offsets(app, archive_bytes, monkeypatch):
    from nrsfm_pose.studio import export

    recorded = []

    def render(path, *args):
        recorded.append(args[-1])
        path.write_bytes(b"test")

    monkeypatch.setattr(export, "render_video", render)
    with TestClient(app) as client:
        result = infer(client, upload(client, archive_bytes), offsets=[0.2, 0, 0])
        assert client.get(f"/api/jobs/{result['id']}/export/mp4").status_code == 200
    assert recorded == [0.2]
