"""Check captured browser pixels and the generated local demo timing."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence


def main():
    root = Path(".local")
    bounds = json.loads((root / "screenshots/bounds.json").read_text())
    results = {}

    def canvas(name, viewport):
        rect = bounds[viewport]["viewer"]
        box = (
            round(rect["x"]),
            round(rect["y"] + 40),
            round(rect["x"] + rect["width"]),
            round(rect["y"] + rect["height"] - 30),
        )
        with Image.open(root / f"screenshots/{name}.jpg") as image:
            pixels = np.asarray(image.convert("RGB").crop(box), dtype=float)
        foreground = (pixels[..., 1] > 130) & (pixels[..., 1] > pixels[..., 0] * 1.07)
        assert int(foreground.sum()) > 100, f"blank or unframed skeleton: {name}"
        return pixels, int(foreground.sum())

    start, results["desktop_skeleton_pixels"] = canvas("desktop", "desktop")
    motion, _ = canvas("desktop-motion", "desktop")
    orbit, _ = canvas("desktop-orbit", "desktop")
    _, results["mobile_skeleton_pixels"] = canvas("mobile", "mobile")
    results["motion_pixel_difference"] = float(np.abs(start - motion).mean())
    results["orbit_pixel_difference"] = float(np.abs(motion - orbit).mean())
    assert results["motion_pixel_difference"] > 0.2
    assert results["orbit_pixel_difference"] > 0.2
    assert not bounds["desktop"]["overflow"] and not bounds["mobile"]["overflow"]
    assert bounds["mobile"]["transportBelowViewer"]
    assert bounds["mobile"]["metricsBelowViewer"]

    with Image.open(root / "exports/habitat_squat.gif") as image:
        results["gif_frames"] = image.n_frames
        results["gif_duration_ms"] = sum(
            frame.info["duration"] for frame in ImageSequence.Iterator(image)
        )
    capture = cv2.VideoCapture(str(root / "exports/habitat_squat.mp4"))
    try:
        results["mp4_frames"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        results["mp4_fps"] = capture.get(cv2.CAP_PROP_FPS)
        assert capture.read()[0]
    finally:
        capture.release()
    assert results["gif_frames"] == results["mp4_frames"] == 60
    assert abs(results["gif_duration_ms"] - 4000) <= 10
    assert results["mp4_fps"] == 15
    results["status"] = "passed"
    (root / "artifact-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
