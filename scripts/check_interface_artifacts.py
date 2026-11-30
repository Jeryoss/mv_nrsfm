"""Check responsive browser captures saved during the local interface review."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def pixels(path, rect, inset=0):
    box = (
        round(rect["x"] + inset),
        round(rect["y"] + inset),
        round(rect["x"] + rect["width"] - inset),
        round(rect["y"] + rect["height"] - inset),
    )
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").crop(box), dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".local/ui-review"))
    root = parser.parse_args().directory
    layouts = json.loads((root / "after-layouts.json").read_text())
    results = []
    for layout in layouts:
        size = layout["viewport"]
        name = f"after-{size['width']}x{size['height']}.jpg"
        assert not layout["horizontalOverflow"] and not layout["headerOverlap"]
        assert all(
            camera["labelInside"]
            and camera["noteInside"]
            and not camera["captionsOverlap"]
            and camera["joints"] == "17"
            and camera["media"] == "true"
            for camera in layout["cameras"]
        )
        capture = layout.get("pose_capture", {"file": name, "rect": layout["pose"]})
        rgb = pixels(root / capture["file"], capture["rect"], inset=3)
        # Select the mint skeleton, not slightly cool-gray floor/status text.
        foreground = (rgb[..., 1] > 150) & (rgb[..., 1] > rgb[..., 0] * 1.15)
        foreground[:35, :180] = False
        foreground[-100:, -105:] = False
        count = int(foreground.sum())
        assert count > 30, f"blank 3D canvas: {name}"
        ys, xs = np.where(foreground)
        assert xs.min() > 2 and xs.max() < rgb.shape[1] - 3, name
        assert ys.min() > 2 and ys.max() < rgb.shape[0] - 3, name
        results.append({"viewport": size, "skeleton_pixels": count})

    desktop = next(row for row in layouts if row["viewport"]["width"] == 1440)
    camera_checks = []
    for camera in desktop["cameras"]:
        source = pixels(root / "overlays-off.jpg", camera["tile"], inset=30)
        overlay = pixels(root / "after-1440x900.jpg", camera["tile"], inset=30)
        visible = int((source.max(axis=2) > 45).sum())
        difference = float(np.abs(source - overlay).mean())
        assert visible > 50, "blank RGB preview"
        assert difference > 0.1, "missing camera pose overlay"
        camera_checks.append({"rgb_pixels": visible, "overlay_difference": difference})
    output = {"status": "passed", "layouts": results, "cameras": camera_checks}
    (root / "pixel-checks.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
