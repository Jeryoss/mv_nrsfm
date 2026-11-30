import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from nrsfm_pose.fitting import FittingCancelled, fit_sequence
from nrsfm_pose.model import NRSfMNet
from test_service import infer, upload


def observations(views=3):
    points = np.random.default_rng(42).normal(size=(6, views, 17, 2)).astype(np.float32)
    return points, np.ones(points.shape[:-1], np.float32)


@pytest.mark.parametrize("views", [1, 2, 3, 6])
def test_fitting_uses_a_copy_and_keeps_best_2d_objective(tiny_net, views):
    points, scores = observations(views)
    before = {key: value.clone() for key, value in tiny_net.state_dict().items()}
    progress = []
    fitted, report = fit_sequence(
        tiny_net, points, scores, epochs=4, progress=lambda *args: progress.append(args)
    )
    assert report["final_loss"] <= report["initial_loss"]
    assert report["final_loss"] < report["initial_loss"]
    assert report["reference3d_used"] is False
    assert report["views"] == views
    assert len(progress) == 4
    assert fitted is not tiny_net
    assert all(
        torch.equal(before[key], value) for key, value in tiny_net.state_dict().items()
    )


def test_zero_confidence_and_missing_anchor_are_not_trainable(tiny_net):
    points, scores = observations()
    for confidence in [
        np.zeros_like(scores),
        np.concatenate([np.zeros_like(scores[..., :1]), scores[..., 1:]], axis=-1),
    ]:
        with pytest.raises(ValueError, match="no usable observed 2D"):
            fit_sequence(tiny_net, points, confidence, epochs=1)


def test_offline_fit_cancellation_does_not_change_source(tiny_net):
    before = {key: value.clone() for key, value in tiny_net.state_dict().items()}
    points, scores = observations()
    with pytest.raises(FittingCancelled):
        fit_sequence(tiny_net, points, scores, epochs=100, cancelled=lambda: True)
    assert all(
        torch.equal(before[key], value) for key, value in tiny_net.state_dict().items()
    )


def test_fit_metadata_and_fitted_exports_preserve_original(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        baseline = infer(client, session)
        result = infer(client, session, optimize=True, fit_epochs=2)
        assert result["status"] == "complete", result
        assert len(result["optimized_frames"]) == 6
        assert np.array_equal(
            [frame["canonical"] for frame in baseline["frames"]],
            [frame["canonical"] for frame in result["frames"]],
        )
        report = result["optimization"]
        assert report["final_loss"] <= report["initial_loss"]
        assert report["reference3d_used"] is False
        checkpoint = app.state.store.directory(session["id"]) / report["checkpoint"]
        assert NRSfMNet.from_checkpoint(checkpoint).cfg.num_atoms == 32
        with np.load(
            checkpoint.parent / report["observations"], allow_pickle=False
        ) as data:
            assert "reference3d" not in data
        original = client.get(f"/api/jobs/{result['id']}/export/npz")
        fitted = client.get(f"/api/jobs/{result['id']}/export/npz?variant=optimized")
        for response, expected in [(original, "original"), (fitted, "optimized")]:
            assert response.status_code == 200, response.text
            with np.load(io.BytesIO(response.content), allow_pickle=False) as data:
                assert data["pose3d"].shape == (6, 17, 3)
                metadata = json.loads(str(data["metadata"]))
                assert metadata["variant"] == expected
                if expected == "optimized":
                    assert metadata["metrics"]["processing_fps"] is None
                    assert metadata["metrics"]["offline_fit_seconds"] >= 0
        assert (
            original.headers["content-disposition"]
            != fitted.headers["content-disposition"]
        )
        drained = client.get(
            f"/api/jobs/{result['id']}?after=6&optimized_after=6"
        ).json()
        assert drained["frames"] == [] and drained["optimized_frames"] == []
        assert len(client.get("/api/config").json()["models"]) == 2


def test_ground_truth_is_not_used_for_fitting(app, archive_bytes):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    data["reference3d"] = data["reference3d"] * 4 + 100
    stream = io.BytesIO()
    np.savez(stream, **data)
    with TestClient(app) as client:
        first = infer(
            client, upload(client, archive_bytes), optimize=True, fit_epochs=2
        )
        second = infer(
            client, upload(client, stream.getvalue()), optimize=True, fit_epochs=2
        )
    assert first["status"] == second["status"] == "complete"
    assert first["optimization"]["history"] == second["optimization"]["history"]
    assert np.array_equal(
        [frame["canonical"] for frame in first["optimized_frames"]],
        [frame["canonical"] for frame in second["optimized_frames"]],
    )


def test_six_views_allow_inference_and_optional_offline_fit(app, archive_bytes):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as original:
        data = dict(original)
    for key in ["keypoints2d", "confidence"]:
        data[key] = np.concatenate([data[key], data[key]], axis=1)
    stream = io.BytesIO()
    np.savez(stream, **data)
    with TestClient(app) as client:
        session = upload(client, stream.getvalue())
        options = {"mode": "multiview", "model": "test-multi", "views": list(range(6))}
        original = infer(client, session, **options)
        assert original["status"] == "complete", original
        assert original["metrics"]["valid_frames"] == 6
        result = infer(client, session, **options, optimize=True, fit_epochs=1)
        assert result["status"] == "complete", result
        assert result["optimization"]["views"] == 6
        assert result["optimization"]["initialization_views"] == 3
        assert result["optimization"]["selected_views"] == list(range(6))
        assert result["metrics"]["valid_frames"] == 6


def test_cancelled_offline_job_keeps_baseline_without_publishing_weights(
    app, archive_bytes, monkeypatch
):
    import threading
    import time
    from nrsfm_pose.studio import inference as implementation

    started = threading.Event()

    def cancelled_fit(*args, cancelled, progress, **kwargs):
        progress(1, 100, 1.0, 0.9)
        started.set()
        deadline = time.monotonic() + 5
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        raise FittingCancelled()

    monkeypatch.setattr(implementation, "fit_sequence", cancelled_fit)
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        response = client.post(
            f"/api/sessions/{session['id']}/infer",
            json={"model": "test-single", "views": [0], "optimize": True},
        )
        job_id = response.json()["id"]
        assert started.wait(5)
        running = client.get(f"/api/jobs/{job_id}").json()
        assert running["phase"] == "fitting"
        assert running["optimization"]["epoch"] == 1
        assert running["elapsed_seconds"] > 0
        client.post(f"/api/jobs/{job_id}/cancel")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = client.get(f"/api/jobs/{job_id}").json()
            if result["status"] == "cancelled":
                break
            time.sleep(0.01)
        assert result["status"] == "cancelled"
        assert len(result["frames"]) == 6
        assert result["optimized_frames"] == []
        assert not list(
            Path(app.state.store.directory(session["id"])).glob("fitted_*.pt")
        )


def test_cancel_after_last_original_frame_does_not_report_fit_complete(
    app, archive_bytes, monkeypatch
):
    from nrsfm_pose.studio import inference as implementation

    original = implementation.pose_fields
    calls = 0

    def cancel_at_end(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 6:
            next(iter(app.state.manager.jobs.values())).cancelled.set()
        return result

    monkeypatch.setattr(implementation, "pose_fields", cancel_at_end)
    with TestClient(app) as client:
        result = infer(client, upload(client, archive_bytes), optimize=True)
    assert result["status"] == "cancelled"
    assert result["optimization"]["status"] == "cancelled"
    assert len(result["frames"]) == 6
    assert not result["optimized_frames"]


def test_failed_fit_keeps_original_export_available(app, archive_bytes, monkeypatch):
    from nrsfm_pose.studio import inference as implementation

    def failed_fit(*args, **kwargs):
        raise ValueError("unusable 2D observations for fitting")

    monkeypatch.setattr(implementation, "fit_sequence", failed_fit)
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        result = infer(client, session, optimize=True)
        assert result["status"] == "failed"
        assert len(result["frames"]) == 6
        assert client.get(f"/api/jobs/{result['id']}/export/npz").status_code == 200
        assert (
            client.get(
                f"/api/jobs/{result['id']}/export/npz?variant=optimized"
            ).status_code
            == 400
        )


def test_api_rejects_more_than_six_reconstruction_inputs(app, archive_bytes):
    with TestClient(app) as client:
        session = upload(client, archive_bytes)
        response = client.post(
            f"/api/sessions/{session['id']}/infer",
            json={"model": "test-single", "views": list(range(7)), "optimize": True},
        )
        assert response.status_code == 422
