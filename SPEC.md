# FusionSentinel — Technical Specification

## Tech Stack

| Layer | Choice |
|---|---|
| Primary language | Python 3.11 |
| Deep learning framework | PyTorch 2.2 |
| Point cloud I/O | Open3D |
| Numerical compute | NumPy |
| Experiment tracking | Weights & Biases (optional, via config flag) |
| Inference runtime | LibTorch (C++) |
| Build system (C++) | CMake 3.20+ |
| Containerization | Docker (CUDA base image) |
| CI | GitHub Actions |

---

## Feature List

1. **Early Fusion Input Encoder** — Voxelizes LiDAR point clouds and projects depth + intensity into the camera frustum. Concatenates with RGB to form a 6-channel input tensor.

2. **Multitask Decoder** — Shared EfficientNet-style backbone with two heads:
   - U-Net segmentation head → per-pixel class logits
   - Anomaly scoring head → scalar uncertainty map

3. **Cross-Modal Consistency Loss** — Custom PyTorch loss module penalizing disagreement between segmentation-predicted surface normals and LiDAR-derived normals.

4. **Evaluation Suite** — Reports mIoU, false-negative rate on rare classes, per-class ECE, and redundancy score (anomaly head activation under suppressed segmentation confidence).

5. **C++ TorchScript Inference Wrapper** — Exports model via `torch.jit.trace`; minimal LibTorch executable reads binary point cloud + image pair from stdin, writes class masks and anomaly scores to stdout.

---

## File / Folder Structure

```
FusionSentinel/
├── fusionsentinel/               # Python package (source files)
│   ├── __init__.py
│   ├── model.py                  # Backbone + decoder heads
│   ├── fusion.py                 # LiDAR projection & 6-channel assembly
│   ├── loss.py                   # Cross-modal consistency loss
│   ├── dataset.py                # Synchronized camera/LiDAR dataset loader
│   ├── train.py                  # Training loop
│   └── evaluate.py               # Safety-aware evaluation metrics
├── inference/                    # C++ LibTorch wrapper
│   ├── main.cpp
│   └── CMakeLists.txt
├── configs/
│   └── train.yaml                # Hyperparameters, W&B flag, dataset paths
├── docs/
│   └── decisions/
│       ├── ADR-001-radar-exclusion.md
│       ├── ADR-002-early-vs-late-fusion.md
│       ├── ADR-003-transformer-latency.md
│       ├── ADR-004-pointnet-vs-voxel.md
│       └── ADR-005-onnx-vs-torchscript.md
├── tests/
│   ├── test_loss.py
│   └── test_export.py
├── Dockerfile
├── .github/
│   └── workflows/
│       └── ci.yml
├── requirements.txt
└── README.md
```

**Source file count: 7** (within ML/AI limit of 6–10)

---

## Dependencies

**`requirements.txt`**
```
torch>=2.2.0
torchvision>=0.17.0
open3d>=0.18.0
numpy>=1.26.0
pyyaml>=6.0
wandb>=0.17.0
pytest>=8.0.0
```

**C++ (via CMake)**
- LibTorch (downloaded automatically or pointed to via `TORCH_PATH`)
- CMake ≥ 3.20

---

## How to Run

### Training (Docker)

```bash
docker build -t fusionsentinel .
docker run --gpus all -v $(pwd)/data:/data fusionsentinel \
  python -m fusionsentinel.train --config configs/train.yaml
```

### Training (local)

```bash
pip install -r requirements.txt
python -m fusionsentinel.train --config configs/train.yaml
```

### Evaluation

```bash
python -m fusionsentinel.evaluate --checkpoint checkpoints/best.pt --config configs/train.yaml
```

### Build C++ Inference Wrapper

```bash
mkdir -p inference/build && cd inference/build
cmake .. -DTORCH_PATH=/path/to/libtorch
make -j4
```

### Run Inference

```bash
cat frame.bin | ./inference/build/fusionsentinel_infer > output.bin
```

### Tests (CI)

```bash
pytest tests/
```
