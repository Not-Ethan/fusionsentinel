# FusionSentinel

## Concept

FusionSentinel is an early-fusion multimodal perception pipeline that ingests synchronized camera and LiDAR point cloud data to perform joint semantic segmentation and anomaly detection for safety-critical autonomous transit environments. Rather than fusing features late in the network, the system projects LiDAR depth and intensity into the image plane at the input stage, feeding a shared encoder with task-specific decoder heads for both dense semantic segmentation and out-of-distribution obstacle scoring. A custom contrastive anomaly loss penalizes the model when high-confidence segmentation predictions conflict with LiDAR geometric priors, enforcing cross-modal consistency as a redundancy signal — directly mirroring the fail-operational philosophy of infrastructure-monitored autonomous vehicle fleets.

## Why This Fits the Role

Glydways' perception team explicitly requires multimodal sensor fusion (camera, LiDAR, radar), early fusion architectures, semantic segmentation, and anomaly detection for safety-critical operation. FusionSentinel directly exercises all four areas in a single cohesive system. The multitask design mirrors the team's mandate to deliver redundancy and robustness: segmentation provides scene understanding while the anomaly head flags edge cases that a purely classification-based model would silently mishandle. The pipeline is implemented in PyTorch with a clean Python training harness and a C++ inference wrapper, matching the team's dual-language requirement.

## Key Features

1. **Early Fusion Input Encoder** — LiDAR point clouds are voxelized and projected into the camera frustum; depth, intensity, and RGB channels are concatenated into a 6-channel tensor before the first convolutional layer, enabling the backbone to learn joint geometric-appearance features from scratch rather than merging independent streams post-hoc.

2. **Multitask Decoder with Shared Backbone** — A lightweight EfficientNet-style encoder feeds two decoder heads simultaneously: a U-Net segmentation head producing per-pixel class logits, and a compact anomaly scoring head that outputs a scalar uncertainty map. Shared feature extraction ensures inference cost scales with one forward pass, not two.

3. **Cross-Modal Consistency Loss** — A custom PyTorch loss module computes a penalty when the segmentation head's predicted surface normals (derived from the depth channel) contradict LiDAR-derived surface normals in the same spatial region. This geometry-consistency term forces the model to learn sensor-redundant representations rather than relying on a single modality.

4. **Evaluation Suite with Safety Metrics** — Beyond standard mIoU, the evaluation script reports false-negative rate on rare/anomalous classes, per-class calibration error (ECE), and a redundancy score measuring how often the anomaly head correctly fires when segmentation confidence is artificially suppressed — quantifying the model's fail-operational margin.

5. **C++ TorchScript Inference Wrapper** — The trained model is exported via `torch.jit.trace` and wrapped in a minimal C++ executable using LibTorch that reads a binary point cloud + image pair from stdin and writes class masks and anomaly scores to stdout, demonstrating production-path deployment on embedded hardware.

## Keyword Coverage Report

### Tier 1 — Core Architecture
| Keyword | Justification |
|---|---|
| Python | Primary language for training pipeline, data loading, loss functions, evaluation scripts |
| PyTorch | Deep learning framework driving the entire model definition, training loop, and export |
| Multimodal sensor fusion | Core architectural decision: early fusion of camera RGB and LiDAR depth/intensity |
| Semantic segmentation | Primary task head; drives dataset design and mIoU evaluation |
| Anomaly detection | Second task head; motivates custom consistency loss and safety metric suite |
| Early fusion | Explicit architectural choice at the input layer, contrasted with late fusion in ADR |
| C++ | LibTorch inference wrapper demonstrates deployment-path C++ integration |

### Tier 2 — Surface Integration
| Keyword | File / Artifact |
|---|---|
| Docker | `Dockerfile` — reproducible training environment with CUDA base image |
| CI/CD | `.github/workflows/ci.yml` — lint, unit tests for loss modules, export smoke test |
| requirements.txt | `requirements.txt` — pins torch, numpy, open3d for point cloud I/O |
| CMakeLists.txt | `inference/CMakeLists.txt` — C++ build config linking LibTorch |
| Weights & Biases | `configs/train.yaml` — optional W&B run tracking via config flag |

### Tier 3 — Documentation Only (Architecture Decision Records)
| Keyword | ADR Topic |
|---|---|
| RADAR | ADR-001: Why radar was excluded from v1 (Doppler velocity useful for tracking, but sparse spatial resolution adds complexity without clear segmentation benefit at low speeds; deferred to v2) |
| Late fusion | ADR-002: Early vs. late fusion trade-off — late fusion allows independent modality pre-training but prevents the backbone from learning cross-modal correlations needed for anomaly detection |
| Transformers / attention | ADR-003: Considered BEVFormer-style transformer for 3D spatial reasoning; rejected due to inference latency budget on embedded hardware; revisit when hardware gen improves |
| PointNet++ | ADR-004: Pure point cloud backbone considered as LiDAR branch; voxel projection chosen instead for simpler integration with image encoders and existing segmentation head designs |
| ONNX | ADR-005: ONNX export considered as cross-platform alternative to TorchScript; TorchScript chosen for tighter C++ LibTorch integration without external ONNX runtime dependency |

### Not Covered
| Keyword | Reason |
|---|---|
| Ultra-wide-band radio | UWB is used for vehicle localization/ranging, not perception model inputs; outside scope of a perception ML project |
| Multitask learning (RADAR) | RADAR branch excluded from v1 per ADR-001; UWB similarly excluded |
| Distributed training | Single-GPU training sufficient for prototype scale; adds infrastructure complexity without demonstrating perception ML depth |
