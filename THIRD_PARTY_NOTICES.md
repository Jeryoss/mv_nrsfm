# Third-Party Components

- Three.js 0.170.0 and OrbitControls: MIT, copyright the Three.js authors.
- Lucide 0.468.0: ISC, with Feather-derived icons under MIT. Upstream licenses
  are supplied beside the distributed bundles.
- Human3.6M: original dataset terms apply. Public MMPose test fixtures are used
  only as ignored, local test data, not relicensed as repository assets.
- CMU Panoptic Studio: recordings and reference annotations are downloaded
  directly from the official dataset sources into ignored local storage.
  Original recordings and annotations are not distributed in this repository,
  wheel, or Docker image. The documentation's short GUI previews contain
  dataset excerpts, are excluded from Python distributions and Docker, and
  are not covered by this repository's MIT license. See `docs/media/README.md`
  for their provenance and separate usage notice. The dataset is available
  for non-commercial research only. Retain attribution to Joo et al.,
  *Panoptic Studio: A Massively Multiview System for Social Motion Capture*,
  ICCV 2015. See https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox#license.
- Original Deep NRSfM: Chen Kong and Simon Lucey, *Deep Non-Rigid Structure
  from Motion*, ICCV 2019. The underlying method uses a deep sparse-dictionary
  formulation. Paper: https://arxiv.org/abs/1908.00052.
- Multi-view NRSfM: Fothi, Skaf, Lu, and Fenech, Pattern Recognition Letters 2024.
  The three general checkpoints under `src/nrsfm_pose/weights/` are included
  under this repository's MIT license. Their manifest records the original
  model identities, normalization, and SHA-256 hashes. The simulator-tuned
  checkpoint is not included.

The MIT license applies to this repository's code and bundled checkpoints,
not to separately downloaded datasets, detector models, or vendored libraries.
No dataset footage, reference annotations, or private credential is included
in the source package or Docker build context.
