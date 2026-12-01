# Data and Models

## Included Checkpoints

`src/nrsfm_pose/weights/` contains three unchanged general tensor checkpoints,
about 12 MB each, with a SHA-256 manifest. They are included in Git, the wheel,
source distribution, and Docker image. No Git LFS or external model account is
needed. The Habitat-tuned checkpoint is not included.

Studio installs them automatically on startup. To install without launching it:

```bash
uv run --frozen nrsfm-pose install-models
```

Installation verifies bundled hashes, preserves unrelated user models, and
rejects conflicting model IDs. Register another compatible tensor-only COCO17
checkpoint with its actual training view count:

```bash
uv run nrsfm-pose register-model model.pt --id custom --mode multiview --views 3
```

## Six-Camera Panoptic Demo

```bash
uv run --frozen --extra studio nrsfm-pose prepare-demo --accept-dataset-terms
```

This command works without Habitat or a previously prepared three-camera
sample. The recipe in `nrsfm_pose/panoptic.py` fixes:

- Sequence: `171204_pose1_sample`.
- Cameras, in order: `00_13`, `00_10`, `00_28`, `00_01`, `00_07`, `00_17`.
- Sources: six official HD MP4 files and the COCO19 reference annotation tar,
  each checked against an expected SHA-256 hash. The official SNU mirror is a
  fallback if the CMU endpoint is unavailable.
- Inputs: balanced RTMPose predictions from RGB at source frames 0, 3, ..., 99.
  Highest mean 2D confidence selects one detection independently in each view.
- Reference: official body ID 0 mapped to COCO17, centimeters converted to
  meters. Reference 3D is used for comparison only, not 2D projection or fitting.

There are 101 source frames per camera and 34 sampled 2D poses. The manifest
records source/output hashes, camera identities, detector version/device, and
the sampling convention. CPU and GPU inference can have numerical differences;
the recipe does not promise bit-identical detector output across hardware.

Source files are cached before processing. Failed preparation never publishes
a partial sample; rerunning can reuse verified downloads. A corrupt cache or
existing incompatible sample is reported rather than overwritten. For an
offline retry after all source and detector weights have been downloaded:

```bash
uv run --frozen --extra studio nrsfm-pose prepare-demo --accept-dataset-terms --offline
```

`--cache /path/to/cache` reuses a separate source cache. `--offline` forbids
dataset downloads; the RTMPose detector weights must already be cached too.
`scripts/prepare_panoptic_6view.py` forwards to the same command for compatibility.

## Local Storage

`NRSFM_HOME` selects the runtime directory, defaulting to `.local/` in the
working directory:

| Directory | Contents |
| --- | --- |
| `models/` | Installed checkpoints and registry |
| `samples/panoptic-pose1-6v/` | Six MP4s, `keypoints.npz`, and `session.json` |
| `cache/` | Source downloads and detector weights |
| `sessions/<id>/` | Uploaded/working recordings, fitted checkpoints, and exports |

All of this runtime storage is ignored by Git. Original Panoptic recordings
and reference annotations are not bundled. The README's short GUI previews
contain dataset excerpts and remain subject to the separate
[media notice](media/README.md), not the code's MIT license. These previews are
excluded from Python distributions and Docker. Review the dataset provider's
terms before downloading or sharing derivatives.

## Portable Archives

An NPZ archive contains no pickled objects:

| Array | Shape or meaning |
| --- | --- |
| `keypoints2d` | `(T,V,17,2)` pixel coordinates |
| `confidence` | Optional `(T,V,17)` |
| `fps` | Scalar sampling frequency |
| `layout` | `coco17` or `h36m17` |
| `reference3d` | Optional `(T,17,3)`, evaluation only |
| `reference_layout` | Reference joint order |
| `reference_units` | `m` or `mm` |

Upload matching videos with the archive. Negative camera offsets preserve
available frames; reference comparisons are omitted outside the reference time
range. MP4 exports retain every processed frame. GIF exports sample at most
600 images while preserving recording duration.

## Optional Human3.6M Fixtures

```bash
uv run --extra studio nrsfm-pose fetch-h36m-fixture
```

This downloads four independent annotated images from the official MMPose test
fixtures, pinned to commit `759b39c13fea6ba094afc1fa932f51dc1b11cbf9`. They are
not synchronized views or a motion sequence. Human3.6M's original terms apply.
Its head-to-COCO mapping is approximate; comparisons use the body joints.

Original CDF conversion is available with `nrsfm-pose convert-h36m --poses
FILE.cdf --camera camera.json --output clip.npz`. Camera JSON contains `R`,
`C` in millimeters, and `K`. Projected annotations are diagnostic 2D data,
not detector predictions. The optional `prepare-local --workspace PATH`
command remains for importing older local Habitat captures only; it is not
part of the standalone setup.
