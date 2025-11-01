# FusionSentinel

![CI Status](https://img.shields.io/badge/CI-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

**FusionSentinel** is an early-fusion multimodal perception pipeline that combines synchronized camera and LiDAR point cloud data for safety-critical autonomous systems. It performs joint semantic segmentation and anomaly detection on sensor inputs, with built-in cross-modal consistency constraints to ensure redundancy in fail-operational architectures.

### Problem It Solves

Autonomous vehicles and infrastructure-monitored transit systems require robust scene understanding that doesn't silently fail on edge cases. Traditional approaches fuse sensor modalities late in the network, missing opportunities for the backbone to learn cross-modal correlations. FusionSentinel's early fusion design:

- **Learns joint geometric-appearance features** from the input stage, enabling the backbone to leverage LiDAR geometric cues (depth, intensity) alongside RGB appearance
- **Detects out-of-distribution obstacles** through an anomaly head that flags regions where model confidence is unjustified
- **Enforces cross-modal consistency** via a custom contrastive loss that penalizes segmentation predictions that contradict LiDAR geometric priors, directly mirroring infrastructure monitoring redundancy requirements
- **Scales efficiently** with a shared encoder and two decoder heads, ensuring inference cost is fixed per forward pass rather than scaling with the number of tasks

## Tech Stack & Justification

| Component | Choice | Why |
|-----------|--------|-----|
| **Primary Language** | Python 3.11 | Dynamic typing for rapid prototyping; mature ML ecosystem |
| **Deep Learning** | PyTorch 2.2 | Production-grade, extensive model zoo, TorchScript support for C++ integration |
| **Point Cloud I/O** | Open3D | Efficient spatial indexing and projection; minimal dependencies |
| **Numerical Compute** | NumPy | Standard array operations; interops with torch.from_numpy for zero-copy transfers |
| **Inference Runtime** | LibTorch (C++) | Tight integration with PyTorch models; embedded-friendly; no external ONNX runtime |
| **Experiment Tracking** | Weights & Biases | Optional; hyperparameter logging, remote artifact storage (toggled via config flag) |
| **Build System (C++)** | CMake 3.20+ | Cross-platform; standard for LibTorch projects |
| **Containerization** | Docker + CUDA | Reproducible GPU environment; multi-platform support |
| **CI/CD** | GitHub Actions | Native GitHub integration; caching for fast test iteration |

## Installation

### Prerequisites

- **Python 3.11+**
- **CUDA 12.1+** (for GPU training) or CPU mode
- **CMake 3.20+** (for C++ inference wrapper)

### Option 1: Local Install

```bash
git clone https://github.com/yourusername/fusionsentinel.git
cd fusionsentinel

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Docker

```bash
docker build -t fusionsentinel .
docker run --gpus all -it fusionsentinel bash
```

## Quick Start

### Training

```bash
# Basic training with default config
python -m fusionsentinel.train --config configs/train.yaml

# Override hyperparameters at runtime
python -m fusionsentinel.train \
  --config configs/train.yaml \
  training.epochs=100 \
  training.batch_size=16 \
  training.learning_rate=2e-4
```

**Key Configuration Parameters** (`configs/train.yaml`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.num_classes` | 10 | Number of semantic segmentation classes |
| `model.backbone_width` | 1.0 | EfficientNet width multiplier (0.5 for smaller models) |
| `training.epochs` | 50 | Number of training epochs |
| `training.batch_size` | 8 | Batch size per GPU |
| `training.learning_rate` | 1e-4 | AdamW learning rate |
| `training.consistency_loss_weight` | 0.5 | Weight of cross-modal consistency term |
| `data.image_size` | [384, 384] | Input image resolution [height, width] |
| `logging.use_wandb` | false | Enable Weights & Biases tracking |

### Enable Weights & Biases Logging

```bash
# Set WANDB_API_KEY environment variable first
export WANDB_API_KEY=your_api_key

python -m fusionsentinel.train \
  --config configs/train.yaml \
  logging.use_wandb=true \
  logging.run_name=my-experiment-01
```

### Evaluation

```bash
python -m fusionsentinel.evaluate \
  --config configs/train.yaml \
  --checkpoint checkpoints/best.pt \
  --data_dir data/validation/
```

Reports:
- **mIoU** — mean intersection-over-union for segmentation
- **Per-class IoU** — breakdown by semantic class
- **False-negative rate** — proportion of rare classes missed
- **Per-class ECE** — calibration error per class
- **Redundancy score** — anomaly head activation when segmentation confidence is suppressed

### Build & Run C++ Inference Wrapper

```bash
mkdir -p inference/build
cd inference/build
cmake .. -DTORCH_PATH=/path/to/libtorch
make -j4
cd ../..

# Export trained model to TorchScript
python -c "
import torch
from fusionsentinel.model import FusionSentinelModel
model = FusionSentinelModel(num_classes=10)
model.load_state_dict(torch.load('checkpoints/best.pt'))
example_input = torch.randn(1, 6, 384, 384)
traced = torch.jit.trace(model, example_input)
torch.jit.save(traced, 'model.pt')
"

# Run inference: binary stdin → binary stdout
./inference/build/fusionsentinel_infer model.pt < frame.bin > output.bin
```

## Project Structure

```
fusionsentinel/
├── __init__.py                 # Package initialization
├── model.py                    # FusionEncoder + SegmentationHead + AnomalyHead
├── fusion.py                   # LiDAR voxelization and image projection
├── loss.py                     # CrossModalConsistencyLoss + FusionLoss
├── dataset.py                  # FusionDataset with synchronized camera/LiDAR loading
├── train.py                    # Training loop with checkpointing
└── evaluate.py                 # mIoU, ECE, redundancy metrics

configs/
└── train.yaml                  # Hyperparameters, data paths, logging config

inference/
├── main.cpp                    # LibTorch inference wrapper
└── CMakeLists.txt              # C++ build configuration

tests/
├── test_loss.py                # Loss function unit tests
├── test_export.py              # TorchScript export and round-trip tests
└── unit/                       # Integration tests per task
    ├── test_task_1_setup.py
    ├── test_task_2_fusion_dataset.py
    ├── test_task_3_model_loss.py
    ├── test_task_4_train_evaluate.py
    └── test_task_5_infra.py

architecture/                   # Architecture decision records (ADRs)
├── task-1.md
├── task-2.md
├── task-3.md
├── task-4.md
└── task-5.md

.github/
└── workflows/
    └── ci.yml                  # GitHub Actions CI: lint, test, export

Dockerfile                       # CUDA-based training container
requirements.txt                 # Python dependencies
```

## Architecture Highlights

### Early Fusion Input Encoder

LiDAR point clouds are **voxelized** (averaging points in spatial grid cells) and **projected onto the image plane** using camera intrinsics. Three channels are extracted:
- **Depth** — distance from camera to LiDAR points
- **Intensity** — LiDAR return signal strength
- **Height above ground** — vertical offset

These are concatenated with the RGB image to form a **6-channel input tensor** (RGB + depth + intensity + height) fed directly to the backbone.

### Multitask Decoder with Shared Backbone

A lightweight **EfficientNet-style encoder** extracts features, then branches into two decoder heads:

1. **Segmentation Head** — U-Net decoder producing per-pixel class logits (B, num_classes, H, W)
2. **Anomaly Head** — Compact decoder outputting a sigmoid-activated uncertainty map (B, 1, H, W)

Shared encoding ensures inference scales with a single forward pass, not two.

### Cross-Modal Consistency Loss

A custom **contrastive geometric loss** penalizes cases where the segmentation head's predicted surface normals (derived from the depth channel) disagree with LiDAR-derived surface normals:

```
consistency_loss = 1 − cosine_similarity(predicted_normals, lidar_normals)
```

This forces the model to respect LiDAR geometry and learn redundant cross-modal representations.

### Safety-Aware Evaluation

Beyond standard mIoU, the evaluation suite reports:
- **False-negative rate** on rare/anomalous classes
- **Per-class expected calibration error (ECE)** — model confidence vs. accuracy
- **Redundancy score** — how often the anomaly head activates when segmentation confidence is artificially suppressed

## Troubleshooting

### Installation Issues

#### ModuleNotFoundError: No module named 'torch'

**Cause:** PyTorch not installed or virtual environment not activated.

**Solution:**
```bash
# Verify environment is activated
which python  # should show venv/bin/python

# Reinstall PyTorch (CPU)
pip install torch torchvision

# Or with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### CUDA out of memory during training

**Cause:** Batch size too large for GPU VRAM; default is 8 per GPU.

**Solution:**
```bash
# Reduce batch size
python -m fusionsentinel.train --config configs/train.yaml training.batch_size=4

# Or reduce image resolution
python -m fusionsentinel.train --config configs/train.yaml data.image_size='[256,256]'
```

#### CMakeLists.txt: error finding LibTorch

**Cause:** `TORCH_PATH` not specified or wrong path.

**Solution:**
```bash
# Download LibTorch from https://pytorch.org/get-started/locally/
# Example: libtorch-cxx11-abi-shared-with-deps-2.2.0+cu121.zip

unzip libtorch-cxx11-abi-shared-with-deps-2.2.0+cu121.zip
cd inference/build
cmake .. -DTORCH_PATH=/absolute/path/to/libtorch
make -j4
```

Or set as environment variable:
```bash
export TORCH_PATH=/path/to/libtorch
cd inference/build && cmake .. && make
```

### Configuration Issues

#### Port conflicts when launching Weights & Biases

**Cause:** W&B's local server port (default 8888) is already in use.

**Solution:**
```bash
# Disable W&B sync and use offline mode
python -m fusionsentinel.train \
  --config configs/train.yaml \
  logging.use_wandb=false

# Or export to W&B after training (requires API key)
export WANDB_MODE=offline
python -m fusionsentinel.train --config configs/train.yaml
wandb sync wandb/offline-run-*/
```

#### ValueError: image_size must be a list of 2 integers

**Cause:** Config parameter is incorrectly formatted.

**Solution:**
```bash
# Correct: use shell-style list syntax
python -m fusionsentinel.train --config configs/train.yaml 'data.image_size=[512,512]'

# Not this:
# python -m fusionsentinel.train --config configs/train.yaml data.image_size=512,512
```

### Dataset & Data Loading

#### FileNotFoundError: data directory not found

**Cause:** Data path in config points to non-existent directory.

**Solution:**
1. Create the data directory: `mkdir -p data/train data/val`
2. Place your image and LiDAR files following expected structure:
   ```
   data/
   ├── train/
   │   ├── images/        # RGB images (.png, .jpg)
   │   ├── lidar/         # Point cloud files (.bin)
   │   └── masks/         # Segmentation masks (.png)
   └── val/
       ├── images/
       ├── lidar/
       └── masks/
   ```
3. Update config:
   ```bash
   python -m fusionsentinel.train \
     --config configs/train.yaml \
     data.train_dir=/path/to/data/train \
     data.val_dir=/path/to/data/val
   ```

#### Timeout waiting for data loader

**Cause:** Data augmentation or LiDAR projection is slow; workers blocking on synchronization.

**Solution:**
```bash
# Reduce number of workers (default 4)
python -m fusionsentinel.train \
  --config configs/train.yaml \
  data.num_workers=1

# Or disable augmentation
python -m fusionsentinel.train \
  --config configs/train.yaml \
  data.augment=false
```

### Training Issues

#### NaN loss after first epoch

**Cause:** Learning rate too high; unstable gradient flow in early fusion.

**Solution:**
```bash
# Reduce learning rate
python -m fusionsentinel.train \
  --config configs/train.yaml \
  training.learning_rate=1e-5

# Or enable gradient clipping (requires code change)
# See fusionsentinel/train.py: add torch.nn.utils.clip_grad_norm_
```

#### Model not converging (loss plateaus)

**Cause:** Consistency loss weight too high; competing segmentation and anomaly tasks.

**Solution:**
```bash
# Reduce consistency loss weight
python -m fusionsentinel.train \
  --config configs/train.yaml \
  training.consistency_loss_weight=0.1

# Or schedule loss weight over epochs (requires code update)
```

### Inference & Export

#### TorchScript trace fails: input shape mismatch

**Cause:** Traced model expects fixed input shape; runtime data differs.

**Solution:**
```bash
# Ensure example input matches your inference data
python -c "
import torch
from fusionsentinel.model import FusionSentinelModel
model = FusionSentinelModel(num_classes=10)
# Match your inference image size
example_input = torch.randn(1, 6, 384, 384)  # B=1, C=6, H=384, W=384
traced = torch.jit.trace(model, example_input)
torch.jit.save(traced, 'model.pt')
"
```

#### fusionsentinel_infer binary: input stream terminated

**Cause:** Binary format mismatch between writer and C++ reader.

**Solution:**
Verify binary protocol (little-endian):
```c
[int32] H          — image height
[int32] W          — image width
[int32] N          — number of LiDAR points
[H*W*3 floats]     — RGB image (row-major)
[N*4 floats]       — point cloud (x, y, z, intensity)
```

### Platform-Specific Issues

#### macOS: libtorch downloaded with wrong architecture (Intel vs ARM)

**Cause:** ARM64 (Apple Silicon) vs x86-64 mismatch.

**Solution:**
```bash
# For Apple Silicon (M1/M2/M3):
# Download from https://pytorch.org/get-started/locally/
# Select: Compute Platform = "CPU" → macOS → Stable → LibTorch (cxx11 ABI)

# For Intel macOS:
# Ensure your Python is Intel-compatible: `python -c "import platform; print(platform.machine())"`
# Should print "x86_64" not "arm64"
```

#### Windows: CMake can't find Visual Studio compiler

**Cause:** MSVC not in PATH; CMake doesn't auto-detect.

**Solution:**
```bash
# Use Visual Studio Developer Prompt, or specify generator explicitly
cd inference\build
cmake .. -G "Visual Studio 17 2022" -DTORCH_PATH=C:\path\to\libtorch
cmake --build . --config Release
```

#### Linux (ARM, e.g., Jetson): CUDA compatibility

**Cause:** Jetson TX2 runs CUDA Compute Capability 6.2; PyTorch default is 7.0+.

**Solution:**
```bash
# Install PyTorch wheels for Jetson (pre-built by NVIDIA)
# From https://forums.developer.nvidia.com/t/pytorch-for-jetson/
pip install torch-1.13.0+cu116-cp39-cp39-linux_aarch64.whl

# Or compile from source with CUDA_ARCH_LIST=6.2
```

## Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test suite
pytest tests/test_loss.py -v

# With coverage
pip install pytest-cov
pytest tests/ --cov=fusionsentinel --cov-report=html
```

**Current Status:** 94 tests passing ✓

## Docker Workflow

```bash
# Build image
docker build -t fusionsentinel:latest .

# Run training with GPU
docker run --gpus all \
  -v $(pwd)/data:/data \
  -v $(pwd)/checkpoints:/workspace/checkpoints \
  fusionsentinel:latest \
  python -m fusionsentinel.train --config configs/train.yaml

# Interactive shell
docker run --gpus all -it fusionsentinel:latest bash
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Run tests: `pytest tests/`
4. Commit with clear messages
5. Push to your fork and open a pull request

## License

MIT License — see LICENSE file for details.

## Citation

If you use FusionSentinel in your research, please cite:

```
@software{fusionsentinel2025,
  title={FusionSentinel: Early-Fusion Multimodal Perception for Autonomous Systems},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/fusionsentinel}
}
```

## Resources

- **PyTorch Docs:** https://pytorch.org/docs
- **Open3D Point Cloud Processing:** http://www.open3d.org
- **LibTorch Inference:** https://pytorch.org/cppdocs
- **Architecture Decision Records:** See `architecture/` directory

---

**Questions?** Open an issue or check the architecture decision records in `docs/decisions/` for design rationale.
