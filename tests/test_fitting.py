import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_service import infer, upload

from nrsfm_pose.fitting import FittingCancelled, _reprojection, fit_sequence
from nrsfm_pose.model import NRSfMNet


def observations(views=3):
    points = np.random.default_rng(42).normal(size=(6, views, 17, 2)).astype(np.float32)
    return points, np.ones(points.shape[:-1], np.float32)


def test_reprojection_matches_original_per_pose_loss(tiny_net):
    points = torch.from_numpy(observations()[0])
    shape, cameras = tiny_net([points[:, view] for view in range(points.shape[1])])
    expected_error = sum(
        torch.linalg.vector_norm(shape @ camera - points[:, view], dim=(-2, -1)).sum()
        for view, camera in enumerate(cameras)
    )
    expected_target = sum(
        torch.linalg.vector_norm(points[:, view], dim=(-2, -1)).sum()
        for view in range(points.shape[1])
    )
    numerator, denominator = _reprojection(
        tiny_net, points, torch.ones(points.shape[:-1])
    )
    torch.testing.assert_close(
        numerator / denominator, expected_error / expected_target
    )


def test_reprojection_reduction_is_additive_across_batches(tiny_net):
    points, scores = map(torch.from_numpy, observations())
    scores[0, 0, 3] = 0
    scores[1, 1, 5] = 0.25
    whole = _reprojection(tiny_net, points, scores)
    parts = [
        _reprojection(tiny_net, points[i : i + 2], scores[i : i + 2])
        for i in range(0, len(points), 2)
    ]
    for index in range(2):
        torch.testing.assert_close(whole[index], sum(part[index] for part in parts))


def test_fitting_loss_does_not_depend_on_view_order(tiny_net):
    points, scores = map(torch.from_numpy, observations())
    scores[:, 0, 5] = 0.25
    permutation = [2, 0, 1]
    expected = _reprojection(tiny_net, points, scores)
    actual = _reprojection(tiny_net, points[:, permutation], scores[:, permutation])
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right)


def test_reprojection_zero_weight_has_no_loss_or_gradient():
    class FixedProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shape = torch.nn.Parameter(torch.ones(1, 17, 3))

        def forward(self, views):
            return self.shape, [torch.eye(3, 2)] * len(views)

    model = FixedProjection()
    points = torch.ones(1, 2, 17, 2)
    points[..., 5, :] = 1000
    weights = torch.ones(1, 2, 17)
    weights[..., 5] = 0
    numerator, denominator = _reprojection(model, points, weights)
    assert numerator == 0
    (numerator / denominator).backward()
    assert torch.isfinite(model.shape.grad).all()
    assert torch.count_nonzero(model.shape.grad) == 0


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


def test_proxy_anchor_allows_body_only_fitting_without_facial_loss(
    tiny_net, monkeypatch
):
    from nrsfm_pose import fitting

    points, scores = observations()
    scores[..., :5] = 0
    weights_seen = []
    original = fitting._reprojection

    def checked_reprojection(model, batch, weights):
        weights_seen.append(weights.detach().clone())
        return original(model, batch, weights)

    monkeypatch.setattr(fitting, "_reprojection", checked_reprojection)
    fitted, report = fit_sequence(
        tiny_net,
        points,
        scores,
        anchor_valid=np.ones(points.shape[:2], dtype=bool),
        epochs=2,
    )
    assert fitted is not tiny_net
    assert report["fitting_frames"] == len(points)
    assert report["final_loss"] <= report["initial_loss"]
    assert weights_seen
    assert all(torch.count_nonzero(weights[..., :5]) == 0 for weights in weights_seen)
    assert all(torch.all(weights[..., 5:] == 1) for weights in weights_seen)


def test_proxy_anchor_requires_valid_input_in_every_view(tiny_net):
    points, scores = observations()
    scores[..., :5] = 0
    anchors = np.ones(points.shape[:2], dtype=bool)
    anchors[0, 1] = False
    _, report = fit_sequence(
        tiny_net,
        points,
        scores,
        anchor_valid=anchors,
        epochs=1,
    )
    assert report["fitting_frames"] == len(points) - 1
    assert report["excluded_frames"] == 1
    with pytest.raises(ValueError, match="no usable observed 2D"):
        fit_sequence(
            tiny_net, points, scores, anchor_valid=np.zeros_like(anchors), epochs=1
        )


def test_valid_anchor_does_not_make_unobserved_body_trainable(tiny_net):
    points, scores = observations()
    with pytest.raises(ValueError, match="no usable observed 2D"):
        fit_sequence(
            tiny_net,
            points,
            np.zeros_like(scores),
            anchor_valid=np.ones(points.shape[:2], dtype=bool),
            epochs=1,
        )


@pytest.mark.parametrize(
    "anchors",
    [
        np.ones((6, 3), dtype=float),
        np.full((6, 3), np.nan),
        np.ones((6, 3, 1), dtype=bool),
        np.ones((5, 3), dtype=bool),
    ],
)
def test_proxy_anchor_mask_must_be_boolean_and_match_frames_and_views(
    tiny_net, anchors
):
    points, scores = observations()
    with pytest.raises(ValueError, match="anchor_valid"):
        fit_sequence(tiny_net, points, scores, anchor_valid=anchors, epochs=1)


@pytest.mark.parametrize("views", [[0], [0, 1, 2]])
@pytest.mark.parametrize("anchor_gap", [False, True])
def test_h36m_proxy_fitting_works_without_reference_3d(
    app, archive_bytes, views, anchor_gap
):
    with np.load(io.BytesIO(archive_bytes), allow_pickle=False) as archive:
        data = {
            key: archive[key]
            for key in archive.files
            if not key.startswith("reference")
        }
    data["layout"] = "h36m17"
    if anchor_gap:
        data["confidence"][1, 0, 9] = 0  # H36M neck, the COCO normalization proxy.
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    with TestClient(app) as client:
        result = infer(
            client,
            upload(client, stream.getvalue()),
            views=views,
            model="test-single" if len(views) == 1 else "test-multi",
            mode="single" if len(views) == 1 else "multiview",
            optimize=True,
            fit_epochs=2,
        )
    assert result["status"] == "complete", result["message"]
    assert result["metrics"]["valid_frames"] == 6
    assert len(result["optimized_frames"]) == 6
    assert result["optimization"]["fitting_frames"] == 6 - int(anchor_gap)
    assert result["optimization"]["excluded_frames"] == int(anchor_gap)
    assert result["optimization"]["reference3d_used_for_fitting"] is False
    assert result["optimization"]["reference3d_used_for_evaluation"] is False
    assert result["optimization"]["pmpjpe_mm"] is None
    for frame in result["optimized_frames"]:
        assert frame["keypoint_mask"] == [[False] * 5 + [True] * 12] * 3
        assert np.isfinite(frame["canonical"]).all()
    directory = app.state.store.directory(result["session_id"])
    with np.load(
        directory / result["optimization"]["observations"], allow_pickle=False
    ) as archive:
        assert "reference3d" not in archive
        assert np.count_nonzero(archive["confidence"][..., :5]) == 0
        assert archive["anchor_valid"].shape == (6, len(views))
        assert archive["anchor_valid"].sum() == 6 * len(views) - int(anchor_gap)
        assert bool(archive["anchor_valid"][1, 0]) != anchor_gap
        initial = NRSfMNet.from_checkpoint(app.state.store.home / "models/test.pt")
        _, replay = fit_sequence(
            initial,
            archive["keypoints2d"],
            archive["confidence"],
            anchor_valid=archive["anchor_valid"],
            epochs=2,
        )
    assert replay["history"] == result["optimization"]["history"]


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
