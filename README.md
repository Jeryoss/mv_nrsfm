# NRSfM Pose

Single-person deep non-rigid structure from motion, with a local viewer for
synchronized camera recordings. Reconstruct relative 3D motion from predicted
2D landmarks, inspect every camera, and optionally fit the model to a sequence.
Camera calibration and a Habitat installation are not required.

The repository includes the three-, four-, and five-view-trained checkpoints.
Each can take one to six input views; model choice and camera selection are
independent. This package does not include the multi-body extension.

## Studio Preview

Five synchronized CMU Panoptic cameras reconstructed with the bundled
**five-view-trained model**. Every camera shows its predicted RTMPose landmarks;
the 3D view includes the ground-truth comparison overlay.

![Five-camera playback and 3D reconstruction in NRSfM Studio](docs/media/panoptic-5view-overview.gif)

<details>
<summary>Camera inspection and 3D comparison</summary>

**Inspect a camera while retaining all five reconstruction views.**

![Focused camera and its 2D overlay alongside the five-view reconstruction](docs/media/panoptic-5view-camera-focus.gif)

**Orbit the reconstructed motion and compare it with ground truth.**

![3D pose inspection with orbit controls and the ground-truth overlay](docs/media/panoptic-5view-pose-inspection.gif)

</details>

These are frame-stepped GUI previews, not recordings of processing throughput.
They use `171204_pose1_sample`, cameras `00_13`, `00_10`, `00_28`, `00_01`, and
`00_07`. Ground truth is used only for evaluation and display alignment; no
sequence fitting was applied. Source: Joo et al., *Panoptic Studio*, ICCV 2015.
The previews are **not MIT-licensed**; see the [media notice](docs/media/README.md)
and [Panoptic research-use terms](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox#license).

## Quickstart

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/Jeryoss/mv_nrsfm.git
cd mv_nrsfm
uv sync --frozen --extra studio
uv run --frozen --extra studio nrsfm-pose prepare-demo --accept-dataset-terms
uv run --frozen --extra studio nrsfm-pose serve
```

Open [Studio](http://127.0.0.1:8770). The demo has six real synchronized cameras
from CMU Panoptic's `171204_pose1_sample`, about 3.3 seconds of video, and 34
RTMPose observations per camera. Three cameras are initially selected; choose
up to six for reconstruction. The viewer prefers this six-camera example on
first use and remembers subsequent sample choices.

`--accept-dataset-terms` confirms you reviewed the
[Panoptic non-commercial research terms](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox#license).
Recordings and reference annotations are downloaded from the dataset provider,
not shipped in Git. Preparation verifies the pinned source hashes and generates
2D landmarks from RGB. Downloads and detection run once; rerunning the command
validates and reuses a complete demo. Internet is needed for the initial source
and detector-model downloads. See [data and models](docs/data.md).

### NVIDIA GPU

The separate Linux CUDA environment uses Python 3.12, PyTorch 2.11 with CUDA
12.8, and ONNX Runtime GPU 1.26. It leaves the CPU environment unchanged:

```bash
uv sync --frozen --project environments/cuda
uv run --frozen --project environments/cuda nrsfm-pose prepare-demo --accept-dataset-terms --device cuda
uv run --frozen --project environments/cuda nrsfm-pose serve
```

Studio selects GPU when available for RGB detection, lifting, and fitting;
CPU remains selectable. A requested GPU detector must initialize CUDA rather
than silently fall back to CPU. The first RGB run can take longer to initialize.
Docker below uses the separate CPU reference environment.

## Using Studio

- Load the six-camera example or upload synchronized videos with an optional
  keypoint archive. Set per-camera time offsets when needed.
- Select reconstruction cameras on their tiles and choose a pretrained model.
  Every displayed camera has its own 2D overlay, including unselected views.
- **Reconstruct** runs the selected model. **Fit 2D landmarks** first preserves
  the original result, then optimizes a private model copy on selected 2D data.
- Follow preparation, fitting, and reconstruction progress above the views.
  Stop processing keeps the completed original reconstruction available.
- Compare **Original** and **2D fitted**, inspect the 3D view, scrub or loop
  playback, and export JSON, NPZ, GIF, or MP4.

Fitting minimizes confidence-weighted 2D reprojection loss, with Frobenius norms
computed per pose and view before summation; no reference 3D or
camera calibration is used. The default is 100 Adam epochs at learning rate
0.0005. Model selection uses 2D loss, including the initial weights. A lower
2D loss does not necessarily mean a lower 3D error.

**Align to GT** is enabled when reference poses exist. It changes display
coordinates only, not predictions or reported errors. The floor is estimated
from reference ankles, not measured from the room. Without reference data,
the viewer displays the original relative pose. Error is body-only,
similarity-aligned P-MPJPE with reflection allowed.

RGB input assumes one person. Videos are converted locally to muted H.264 MP4
without changing the source files. Synchronization uses timestamps and user
offsets, not automatic clock alignment. Lifting is frame-by-frame; full RGB
processing speed also depends on the detector and number of displayed cameras.

## Python API

```python
from nrsfm_pose import PoseLifter
from nrsfm_pose.checkpoints import install_bundled_models, model_path

install_bundled_models()
checkpoint, _ = model_path("multiview-3")
lifter = PoseLifter.from_checkpoint(checkpoint, layout="coco17")

result = lifter.lift(points2d)             # (17, 2) or (B, 17, 2)
multi = lifter.lift_multiview(views2d)     # (V, 17, 2)
shape = multi.shape3d                     # relative 3D, not world position
```

Joint order and normalization belong to the checkpoint metadata. The included
models use COCO17 observations and summed view codes. Single-camera input uses
one code from the same network, not a separately trained single-view model.
The three released checkpoint files use a legacy facial order (nose, left ear,
left eye, right ear, right eye). The loader recognizes their exact checksums and
reindexes the tied input/output weights to COCO17 once, without changing the
files. Inputs, returned poses, and newly saved checkpoints remain COCO17;
unrelated checkpoints are not reordered. The manifest's `checkpoint_joint_order`
lists the COCO index for each native checkpoint slot.

Landmark conversions and drawing connections are defined in
`nrsfm_pose.skeleton`. COCO17 starts with nose, left/right eye, and left/right ear;
the 68 dense facial landmarks in COCO-WholeBody are not substituted for those five
points. Panoptic COCO19 is reordered explicitly. Human3.6M lacks these measured
facial landmarks: its legacy head proxies can supply diagnostic model inputs,
but are masked from observed overlays and fitting losses. Reference comparisons
use body joints only and remain available when facial annotations are missing.
For fitting, the mapped H36M neck can anchor normalization without being treated
as an observed COCO nose. The Python fitting API accepts a separate boolean
`anchor_valid` mask for this purpose; without it, positive joint-0 confidence is
required as before. Studio saves this mask with the fitting observations.
2D overlays retain the COCO annotation graph. The 3D viewers and video exports use
a separate head display: a shoulder-midpoint neck connects to the nose, with
nose-eye-ear branches on each side, without ear-to-shoulder lines or an eye
crossbar. The added neck is only for drawing; saved poses and metrics stay COCO17.
New training/fitting checkpoints retain layout metadata; mismatched layouts are
rejected. Legacy weights without metadata still require the caller's correct
layout declaration. Studio uses COCO17 checkpoints; native H36M inference uses
the Python API with `layout="h36m17"`.

For multiple independent bodies, the tensor API keeps results on the selected
device and sums view codes separately for each body:

```python
batch = lifter.lift_multiview_batch(people2d)  # (B, V, 17, 2), V >= 2
shapes = batch.shape3d                      # (B, 17, 3), torch.Tensor
cameras = batch.cameras                     # (B, V, 3, 2)
```

Rows must already refer to the same body across views. Cross-person matching and
tracking belong to the separate multi-body package, not this model library.
`encode_views(detections2d)` encodes `(N,17,2)` observations once; matching callers
can gather the returned `structure_codes` into `(B,V,atoms,1,1)` and call
`lifter.net.decode_multiview(...)` without re-encoding each hypothesis. These are
inference tensors; the existing model/training APIs remain unchanged.

## Docker Compose

On Linux, copy `.env.example` to `.env` and set `LOCAL_UID` and `LOCAL_GID` to
your user and group IDs. Then:

```bash
docker compose build
docker compose run --rm web nrsfm-pose prepare-demo --accept-dataset-terms
docker compose up web
```

The non-root web service binds to localhost. Set `NRSFM_PORT` to change port
8770. Models are included in the image; `.local/` is the runtime volume.
Dataset downloads are not part of the image or build context.

Test and training services use the same image:

```bash
docker compose --profile test run --rm test
docker compose --profile test run --rm smoke
TRAIN_DATA=/state/training/train.npz TRAIN_EPOCHS=100 \
  docker compose --profile train run --rm train
```

Training uses a separate 2D archive and writes a reloadable tensor checkpoint
with a JSON report. The trainer does not use reference 3D. Offline fitting in
Studio instead optimizes a copy of an existing model for the active recording.

## Development

```bash
uv run --frozen --extra studio pytest -q
node --test tests/browser/*.test.mjs
uv run --frozen nrsfm-pose smoke
uv build
```

CI runs the Python and JavaScript unit tests, smoke check, and package build.
Node is needed only for frontend tests, not to use Studio. Optional Playwright
checks are in `tests/browser/workbench.spec.mjs`; the six-camera viewer and
fitting checks use the prepared Panoptic demo. Historical local review reports
and recordings are not release documentation and are ignored by Git.

The supported code is in `src/nrsfm_pose/`. Existing normalization, decoder
layout, and camera-SVD behavior are retained for released weights.
Checkpoints load as tensors only; data archives disable pickle.

## Citation and License

Code and the three bundled checkpoints use the [MIT license](LICENSE).
Retain the copyright and license notice when redistributing them.

### Original Deep NRSfM

The underlying deep sparse-dictionary method was introduced by Chen Kong and
Simon Lucey. For research using this method, please cite:

Chen Kong and Simon Lucey. *Deep Non-Rigid Structure from Motion.*
Proceedings of the IEEE/CVF International Conference on Computer Vision
(ICCV), 2019. [Paper](https://arxiv.org/abs/1908.00052).

```bibtex
@inproceedings{kong2019deepnrsfm,
  author = {Kong, Chen and Lucey, Simon},
  title = {Deep Non-Rigid Structure from Motion},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year = {2019},
  url = {https://arxiv.org/abs/1908.00052}
}
```

### Multi-View Extension

For the multi-view extension used by this implementation, please also cite:

Fothi, Skaf, Lu, and Fenech. *Deep NRSFM for multi-view multi-body pose
estimation.* Pattern Recognition Letters 185 (2024), 218-224.
Machine-readable citation: [CITATION.cff](CITATION.cff).

Panoptic and Human3.6M data have separate terms and are not covered by MIT.
Panoptic requires a dataset citation; see [third-party notices](THIRD_PARTY_NOTICES.md).
Original dataset recordings and reference annotations are not included.
The GUI previews above contain attributed excerpts subject to the separate
[Panoptic media notice](docs/media/README.md).
