"""Verify an existing completed local fitting job and its exported variants."""

import argparse
import io
import json
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np
from PIL import Image

from nrsfm_pose.checkpoints import model_path
from nrsfm_pose.model import NRSfMNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--home", type=Path, default=Path(".local"))
    parser.add_argument(
        "--output", type=Path, default=Path(".local/offline-fit-review/exports")
    )
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("verification only connects to a local Studio server")
    args.output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.url, timeout=300) as client:

        def get(path):
            response = client.get(path)
            response.raise_for_status()
            return response

        job = get(f"/api/jobs/{args.job}").json()
        assert job["status"] == "complete"
        fit = job["optimization"]
        assert fit["status"] == "complete"
        assert 1 <= fit["views"] <= 6
        assert 0 <= fit["final_loss"] <= fit["initial_loss"]
        assert fit["reference3d_used_for_fitting"] is False
        assert len(job["frames"]) == len(job["optimized_frames"])
        exports = []
        for variant, frames in [
            ("original", job["frames"]),
            ("optimized", job["optimized_frames"]),
        ]:
            for kind in ("json", "npz"):
                response = get(f"/api/jobs/{args.job}/export/{kind}?variant={variant}")
                name = f"{variant}.{kind}"
                (args.output / name).write_bytes(response.content)
                if kind == "json":
                    data = response.json()
                    assert data["variant"] == variant
                    assert data["frames"] == frames
                else:
                    with np.load(
                        io.BytesIO(response.content), allow_pickle=False
                    ) as data:
                        expected = np.array([frame["canonical"] for frame in frames])
                        np.testing.assert_allclose(data["pose3d"], expected, rtol=1e-6)
                        metadata = json.loads(str(data["metadata"]))
                        assert metadata["variant"] == variant
                        if variant == "optimized":
                            assert metadata["metrics"]["processing_fps"] is None
                exports.append(name)
        for kind in ("gif", "mp4"):
            response = get(f"/api/jobs/{args.job}/export/{kind}?variant=optimized")
            path = args.output / f"optimized.{kind}"
            path.write_bytes(response.content)
            if kind == "mp4":
                capture = cv2.VideoCapture(str(path))
                try:
                    assert round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(
                        job["frames"]
                    )
                    ok, first = capture.read()
                    assert ok and np.std(first) > 10
                finally:
                    capture.release()
            else:
                with Image.open(path) as animation:
                    assert animation.n_frames > 1
            exports.append(path.name)
        directory = args.home / "sessions" / job["session_id"]
        assert NRSfMNet.from_checkpoint(directory / fit["checkpoint"])
        with np.load(directory / fit["observations"], allow_pickle=False) as data:
            assert "reference3d" not in data
            assert data["keypoints2d"].shape[1] == fit["views"]
        # model_path verifies the current file against its registered checksum.
        _, initialization = model_path(fit["initialization"], args.home)
        assert initialization["sha256"] == fit["initialization_sha256"]
        report = {
            "status": "passed",
            "purpose": "Local integration check, not a held-out benchmark",
            "job": args.job,
            "original_metrics": job["metrics"],
            "optimization": fit,
            "exports": exports,
            "initialization_checksum_verified": True,
        }
        (args.output.parent / "verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps({key: report[key] for key in ("status", "job", "exports")}))


if __name__ == "__main__":
    main()
