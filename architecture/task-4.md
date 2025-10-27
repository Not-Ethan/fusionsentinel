# Task 4: Training Loop + Evaluation Suite

## System Overview

Task 4 wires together the data pipeline (Task 2) and the model+loss (Task 3) into a complete training loop and evaluation harness. `train.py` provides a CLI entry point (`python -m fusionsentinel.train --config configs/train.yaml`) that drives gradient updates, optional W&B logging, and checkpointing. `evaluate.py` reports the four safety-aware metrics defined in the spec: mIoU, false-negative rate on rare classes, per-class ECE, and redundancy score. Task 4 also authors the two test files (`tests/test_loss.py`, `tests/test_export.py`) that CI will exercise.

## Files to Implement

### fusionsentinel/train.py

**Responsibilities:**
- Parse `--config` CLI argument and load `configs/train.yaml`
- Construct `FusionDataset` for train and val splits, wrap in `DataLoader`
- Instantiate `FusionSentinelModel` and `FusionLoss` from config values
- Run the training loop: forward pass → `FusionLoss` → backward → optimizer step → LR scheduler step
- Log per-step and per-epoch metrics to stdout; optionally log to W&B when `use_wandb: true`
- Save best-val-loss checkpoint to `checkpoint_dir/best.pt` and latest to `checkpoint_dir/last.pt`
- Expose `train_one_epoch` and `val_one_epoch` as importable functions for testing

**Public Interface:**
```python
from pathlib import Path
from typing import Any
import torch
from torch.utils.data import DataLoader

def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config and return as nested dict."""
    ...

def build_optimizer(
    model: torch.nn.Module,
    cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Return AdamW optimizer from config learning_rate and weight_decay."""
    ...

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run one training epoch. Return dict with 'loss', 'seg_loss', 'anomaly_loss', 'consistency_loss'."""
    ...

def val_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run one validation epoch. Return same metric dict as train_one_epoch."""
    ...

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str | Path,
) -> None:
    """Serialize model state dict + optimizer state + metadata to path."""
    ...

def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Parses --config, runs full training loop."""
    ...
```

**Dependencies:**
- `fusionsentinel.model.FusionSentinelModel`, `fusionsentinel.model.ModelOutput`
- `fusionsentinel.loss.FusionLoss`
- `fusionsentinel.dataset.FusionDataset`
- `torch`, `yaml`, `wandb` (optional import guarded by config flag), `argparse`

**Example Usage:**
```python
# CLI
python -m fusionsentinel.train --config configs/train.yaml

# Programmatic
from fusionsentinel.train import load_config, train_one_epoch
cfg = load_config("configs/train.yaml")
assert cfg["training"]["epochs"] == 50
```

---

### fusionsentinel/evaluate.py

**Responsibilities:**
- Implement `compute_miou(pred, target, num_classes)` → per-class IoU array and mean IoU scalar
- Implement `compute_false_negative_rate(pred, target, rare_class_ids)` → FNR per rare class
- Implement `compute_ece(probs, target, n_bins)` → per-class expected calibration error
- Implement `compute_redundancy_score(model, loader, device, suppression_factor)` → fraction of frames where anomaly head fires when segmentation confidence is artificially suppressed
- Expose `evaluate_checkpoint(checkpoint_path, config_path)` as top-level function and CLI entry (`python -m fusionsentinel.evaluate --checkpoint ... --config ...`)

**Public Interface:**
```python
import numpy as np
import torch
from torch.utils.data import DataLoader

def compute_miou(
    pred: torch.Tensor,    # (B, H, W) int64 predicted class labels
    target: torch.Tensor,  # (B, H, W) int64 ground truth
    num_classes: int,
    ignore_index: int = 255,
) -> dict[str, float | np.ndarray]:
    """Return {'miou': float, 'per_class_iou': np.ndarray (num_classes,)}."""
    ...

def compute_false_negative_rate(
    pred: torch.Tensor,          # (B, H, W) int64
    target: torch.Tensor,        # (B, H, W) int64
    rare_class_ids: list[int],
) -> dict[int, float]:
    """Return {class_id: fnr} for each class in rare_class_ids."""
    ...

def compute_ece(
    probs: torch.Tensor,   # (B, num_classes, H, W) softmax probabilities
    target: torch.Tensor,  # (B, H, W) int64 ground truth
    n_bins: int = 15,
) -> dict[str, float | np.ndarray]:
    """Return {'mean_ece': float, 'per_class_ece': np.ndarray (num_classes,)}."""
    ...

def compute_redundancy_score(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    suppression_factor: float = 0.1,   # multiply seg logit scale by this
    anomaly_threshold: float = 0.5,
) -> float:
    """Return fraction of frames where anomaly_map.mean() > anomaly_threshold under suppressed seg."""
    ...

def evaluate_checkpoint(
    checkpoint_path: str,
    config_path: str,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load checkpoint, run full evaluation, return metrics dict."""
    ...

def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Parses --checkpoint and --config."""
    ...
```

**Dependencies:**
- `fusionsentinel.model.FusionSentinelModel`
- `fusionsentinel.dataset.FusionDataset`
- `fusionsentinel.train.load_config`
- `torch`, `numpy`

**Example Usage:**
```python
from fusionsentinel.evaluate import compute_miou
import torch

pred = torch.tensor([[[0, 1, 2], [0, 1, 2]]])   # (1, 2, 3)
target = torch.tensor([[[0, 1, 1], [0, 2, 2]]])
result = compute_miou(pred, target, num_classes=3)
assert 0.0 <= result["miou"] <= 1.0
assert result["per_class_iou"].shape == (3,)
```

---

### tests/test_loss.py

**Responsibilities:**
- Directly test `fusionsentinel.loss` module (FusionLoss, CrossModalConsistencyLoss, compute_surface_normals)
- All tests use CPU, small tensors (B=2, H=32, W=32)

*(See Test Expectations section for the full list of cases)*

---

### tests/test_export.py

**Responsibilities:**
- Test that `FusionSentinelModel` can be exported via `torch.jit.trace`
- Verify the traced model produces identical outputs to the eager model on the same input
- Verify the traced model can be saved to disk and reloaded cleanly

*(See Test Expectations section)*

---

## Dependency Contracts (Read-Only)

### From task-2: fusionsentinel/dataset.py

```python
class FusionDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, image_size=(384,384), augment=False, intrinsics=None): ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    # Returns: (fused_tensor (6,H,W) float32, seg_mask (H,W) int64)
```

### From task-3: fusionsentinel/model.py

```python
@dataclass
class ModelOutput:
    seg_logits: torch.Tensor    # (B, num_classes, H, W)
    anomaly_map: torch.Tensor   # (B, 1, H, W) in [0,1]

class FusionSentinelModel(nn.Module):
    def __init__(self, num_classes=10, backbone_width=1.0, anomaly_head_channels=64): ...
    def forward(self, x: torch.Tensor) -> ModelOutput: ...
```

### From task-3: fusionsentinel/loss.py

```python
class FusionLoss(nn.Module):
    def __init__(self, num_classes, lambda_consistency=0.5, ignore_index=255): ...
    def forward(self, seg_logits, anomaly_map, seg_targets, anomaly_targets, lidar_depth) -> dict[str, torch.Tensor]: ...
    # Returns: {"total", "seg", "anomaly", "consistency"}
```

---

## Test Expectations

### Unit Tests — train.py

- [ ] `test_load_config_returns_dict`: `load_config("configs/train.yaml")` returns a dict with `training`, `model`, `data`, `logging` keys
- [ ] `test_build_optimizer_type`: `build_optimizer(model, cfg)` returns an `AdamW` instance
- [ ] `test_build_optimizer_lr`: Optimizer param group learning rate matches `cfg["training"]["learning_rate"]`
- [ ] `test_train_one_epoch_returns_metrics`: Returns dict containing `loss`, `seg_loss`, `anomaly_loss`, `consistency_loss` as floats
- [ ] `test_train_one_epoch_loss_decreases`: After two epochs on a tiny synthetic dataset, total loss is finite and non-NaN
- [ ] `test_val_one_epoch_no_gradient`: After `val_one_epoch`, model parameters `.grad` are all `None` (no gradient accumulation)
- [ ] `test_save_checkpoint_creates_file`: After calling `save_checkpoint(...)`, the target path exists and `torch.load(path)` returns a dict with `model_state_dict` key

### Unit Tests — evaluate.py

- [ ] `test_compute_miou_perfect`: `pred == target` → `miou == 1.0`, all per-class IoU == 1.0
- [ ] `test_compute_miou_zero`: `pred` all class 0, `target` all class 1 → `miou == 0.0`
- [ ] `test_compute_miou_ignore_index`: Pixels with `target == 255` excluded from IoU computation
- [ ] `test_compute_fnr_rare_class`: For a class where all GT pixels are misclassified, FNR == 1.0
- [ ] `test_compute_fnr_correct_class`: For a class where all GT pixels are correctly classified, FNR == 0.0
- [ ] `test_compute_ece_perfect_calibration`: Perfectly calibrated probs → mean ECE near 0.0
- [ ] `test_compute_ece_output_shape`: `per_class_ece.shape == (num_classes,)`
- [ ] `test_redundancy_score_range`: `compute_redundancy_score(...)` returns float in `[0.0, 1.0]`

### Unit Tests — test_export.py

- [ ] `test_torchscript_trace_succeeds`: `torch.jit.trace(model, example_input)` completes without exception
- [ ] `test_torchscript_output_matches_eager`: Traced model output `seg_logits` matches eager output within `atol=1e-4`
- [ ] `test_torchscript_save_load`: Traced model saved with `torch.jit.save` and reloaded with `torch.jit.load` produces same outputs
- [ ] `test_torchscript_anomaly_map_range`: Reloaded traced model's `anomaly_map` output is in `[0, 1]`

### Test Data Requirements
- Synthetic `DataLoader` yielding `(torch.randn(2, 6, 64, 64), torch.randint(0, 10, (2, 64, 64)))` for train/eval loop tests
- Tiny model config: `num_classes=4, image_size=(64,64)` for fast forward passes
- Checkpoint temp directory: use `tmp_path` pytest fixture

### Mocking Requirements
- W&B (`wandb.init`, `wandb.log`) must be mocked in training tests to avoid network calls; use `unittest.mock.patch`
- Dataset filesystem I/O should be replaced with `torch.utils.data.TensorDataset` for train/eval loop unit tests
- No mocking needed for export tests (pure tensor operations)
