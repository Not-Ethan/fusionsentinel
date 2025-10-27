# FusionSentinel — Implementation Plan

## Task 1: Environment Setup + Package Scaffold
**Depends on:** None
**Description:** Create virtual environment, install all Python dependencies, and lay out the package skeleton. Initialize `fusionsentinel/` as a proper Python package with placeholder modules, add `configs/train.yaml` with hyperparameter defaults and W&B flag, and write a bare `README.md`.
**Deliverables:**
- `requirements.txt` (pinned versions from SPEC)
- `fusionsentinel/__init__.py`
- `configs/train.yaml`
- `README.md`

---

## Task 2: Early Fusion Encoder + Dataset Loader
**Depends on:** Task 1
**Description:** Implement LiDAR-to-camera projection and 6-channel tensor assembly in `fusion.py` (voxelization, depth + intensity projection into camera frustum, concatenation with RGB). Implement `dataset.py` as a synchronized camera/LiDAR `torch.utils.data.Dataset` that returns the 6-channel fused input along with ground-truth segmentation masks.
**Deliverables:**
- `fusionsentinel/fusion.py`
- `fusionsentinel/dataset.py`

---

## Task 3: Multitask Model + Cross-Modal Consistency Loss
**Depends on:** Task 2
**Description:** Build the EfficientNet-style shared backbone with a U-Net segmentation head (per-pixel class logits) and an anomaly scoring head (scalar uncertainty map) in `model.py`. Implement the cross-modal consistency loss in `loss.py` that penalizes disagreement between segmentation-predicted surface normals and LiDAR-derived normals.
**Deliverables:**
- `fusionsentinel/model.py`
- `fusionsentinel/loss.py`

---

## Task 4: Training Loop + Evaluation Suite
**Depends on:** Task 3
**Description:** Write the training loop in `train.py` with config-driven hyperparameters, optional W&B integration, checkpointing, and CLI entry point (`python -m fusionsentinel.train --config`). Implement `evaluate.py` reporting mIoU, false-negative rate on rare classes, per-class ECE, and redundancy score. Add pytest tests for the loss module and TorchScript export.
**Deliverables:**
- `fusionsentinel/train.py`
- `fusionsentinel/evaluate.py`
- `tests/test_loss.py`
- `tests/test_export.py`

---

## Task 5: C++ Inference Wrapper + Docker + CI
**Depends on:** Task 4
**Description:** Export the trained model via `torch.jit.trace` and build the minimal LibTorch C++ executable in `inference/main.cpp` that reads a binary point cloud + image pair from stdin and writes class masks and anomaly scores to stdout. Write `CMakeLists.txt` targeting CMake ≥ 3.20 with automatic LibTorch discovery. Add a CUDA-based `Dockerfile` and GitHub Actions `ci.yml` workflow that runs `pytest tests/`.
**Deliverables:**
- `inference/main.cpp`
- `inference/CMakeLists.txt`
- `Dockerfile`
- `.github/workflows/ci.yml`
