# GUI Preview Media

These short previews show the actual NRSfM Studio interface, including CMU
Panoptic Studio video excerpts and derived pose visualizations. They are
documentation for a non-commercial research implementation, not runtime data.

## Dataset Terms

The previews are **not covered by the repository's MIT license**. Panoptic
Studio's published terms limit dataset use to non-commercial research and
require a dataset citation. Those terms do not explicitly discuss public
redistribution of GUI excerpts. This notice does not grant additional rights;
check the provider's terms or obtain permission before public redistribution.

- [Official dataset and terms](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox#license)
- Joo et al., *Panoptic Studio: A Massively Multiview System for Social Motion
  Capture*, ICCV 2015.

Original recordings and reference annotations remain separately downloaded,
ignored local data. These previews are excluded from the wheel, source
distribution, and Docker build context.

## Capture Details

- Dataset sequence: `171204_pose1_sample`.
- Input cameras, in order: `00_13`, `00_10`, `00_28`, `00_01`, `00_07`.
- Model: bundled `multiview-5`, trained on five views; all five inputs selected.
- Input: the prepared demo's predicted RTMPose 2D landmarks, unchanged.
- Result: original checkpoint output, without per-sequence fitting.
- Ground truth: comparison and display alignment only, not inference input.
- Previews: 34 GUI frames each, 1280 x 800, approximately 3.4 seconds, looping.
- Timing: frame-stepped inspection playback, not a processing-speed benchmark.
- No changes to the reconstructed poses were made for the previews.

| File | View |
| --- | --- |
| `panoptic-5view-overview.gif` | Five camera overlays and 3D comparison |
| `panoptic-5view-camera-focus.gif` | One camera enlarged, five inputs retained |
| `panoptic-5view-pose-inspection.gif` | 3D-only inspection with orbit and reference overlay |
