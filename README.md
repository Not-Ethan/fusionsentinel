# FusionSentinel

![CI Status](https://img.shields.io/badge/CI-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

FusionSentinel is a multimodal perception pipeline that fuses camera imagery and LiDAR point clouds for real-time semantic segmentation, object detection, and anomaly detection.

## Overview

FusionSentinel combines:
- **Camera (RGB)** — EfficientNet backbone for appearance features
- **LiDAR** — point cloud encoding for depth and intensity features
- **Fusion Encoder** — cross-modal attention for joint feature representation
- **Multitask Heads** — simultaneous segmentation, detection, and anomaly scoring

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python -m fusionsentinel.train --config configs/train.yaml
```

Override config values at runtime:

```bash
python -m fusionsentinel.train \
  --config configs/train.yaml \
  training.epochs=100 \
  training.batch_size=16 \
  data.train_dir=/mnt/data/train/
```

Enable Weights & Biases logging:

```bash
python -m fusionsentinel.train \
  --config configs/train.yaml \
  logging.use_wandb=true \
  logging.run_name=experiment-01
```

## Evaluation

```bash
python -m fusionsentinel.eval \
  --config configs/train.yaml \
  --checkpoint checkpoints/best.pt \
  --data_dir data/val/
```

## Inference

```bash
python -m fusionsentinel.infer \
  --checkpoint checkpoints/best.pt \
  --image path/to/image.png \
  --lidar path/to/scan.bin
```

## Configuration

All training hyperparameters are defined in `configs/train.yaml`. Key fields:

| Key | Default | Description |
|-----|---------|-------------|
| `model.num_classes` | 10 | Number of semantic segmentation classes |
| `model.backbone_width` | 1.0 | EfficientNet width multiplier |
| `training.epochs` | 50 | Number of training epochs |
| `training.batch_size` | 8 | Batch size |
| `training.learning_rate` | 1e-4 | Initial learning rate |
| `training.consistency_loss_weight` | 0.5 | Cross-modal consistency loss weight |
| `data.image_size` | [384, 384] | Input image resolution [H, W] |
| `logging.use_wandb` | false | Enable W&B experiment tracking |

## Architecture Decisions

See the `architecture/` directory for per-task ADR documents:

- `architecture/task-1.md` — Environment setup and scaffold
- `architecture/task-2.md` — Fusion encoder design
- `architecture/task-3.md` — Multitask decoder heads
- `architecture/task-4.md` — Loss functions
- `architecture/task-5.md` — LibTorch inference layer

## Project Structure

```
fusionsentinel/        # Python package
configs/               # YAML configuration files
architecture/          # Architecture decision records
tests/                 # Unit and integration tests
checkpoints/           # Saved model weights (gitignored)
data/                  # Dataset directory (gitignored)
```

## License

MIT
