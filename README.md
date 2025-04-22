# Real-time Multi-View Deep Non-Rigid Structure from Motion

This repository contains a modular pipeline for performing multi-view non-rigid structure-from-motion (MV-NRSfM)
with support for multiple benchmark datasets including **Panoptic Studio**, **Human3.6M**, and **EgoHumans**.
The project includes preprocessing, data normalization, projection models, and visualization tools.

---

## Installation

Create a clean environment:
```bash
conda create --name nrsfm python==3.12.0 -y
conda activate nrsfm
```

Install dependencies (CUDA 11.8):
```bash 
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
conda install nvidia/label/cuda-11.8.0::cuda-toolkit -y
```

Install Python packages:
```bash
pip install numpy scikit-image scikit-learn pandas matplotlib plotly tensorboard
```

Optional: Enable Jupyter and IPyKernel
```bash
conda install jupyterlab -y
python3 -m ipykernel install --sys-prefix --name HPC_NRSFM_PYTORCH_ENV_IPYPARALLEL_CUDA \
  --display-name HPC_NRSFM_PYTORCH_ENV_IPYPARALLEL_CUDA
```

---

## Running the Code

Run the Panoptic pipeline with training and evaluation:
```bash
python main.py \
  --n_cams 5 \
  --batch_size 64 \
  --num_epochs 150 \
  --cache_path ../data/panoptic_cache/ \
  --checkpoint_path ../checkpoints/5_cams_random.pt
```

Customize inputs:
- `--train_subjects`, `--test_subjects`: Subset specific Panoptic sequences.
- `--cameras`: Specific camera IDs.
- `--num_points`: Number of landmarks (17 or 19).
- `--load_checkpoint`: Resume training.

---

## Datasets

Supported:
- **Panoptic Studio**: Multi-camera human motion sequences with 19-joint skeletons.
- **Human3.6M**: Widely used benchmark for 3D pose estimation (17 joints).

Each dataset loader:
- Projects 3D joints into 2D views.
- Normalizes data.
- Supports caching to avoid recomputation.

---


