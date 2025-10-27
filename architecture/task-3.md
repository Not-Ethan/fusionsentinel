# Task 3: Multitask Model + Cross-Modal Consistency Loss

## System Overview

Task 3 implements the learnable core of FusionSentinel. `model.py` defines an EfficientNet-style shared encoder with two decoder heads: a U-Net segmentation head that produces per-pixel class logits and a compact anomaly scoring head that outputs a scalar uncertainty map. `loss.py` implements the cross-modal consistency loss that penalizes misalignment between surface normals predicted from the segmentation depth channel and LiDAR-derived surface normals in the same spatial region. Both modules are pure `nn.Module` subclasses with no I/O side effects; they receive tensors and return tensors.

## Files to Implement

### fusionsentinel/model.py

**Responsibilities:**
- Implement `FusionEncoder`: a lightweight EfficientNet-style CNN encoder that accepts `(B, 6, H, W)` input and emits a list of feature maps at 4 downsampling scales
- Implement `SegmentationHead`: U-Net decoder consuming encoder feature pyramid and producing `(B, num_classes, H, W)` logits
- Implement `AnomalyHead`: lightweight decoder producing `(B, 1, H, W)` scalar uncertainty map (sigmoid-activated)
- Implement `FusionSentinelModel`: top-level `nn.Module` composing encoder + both heads, returning a `ModelOutput` dataclass

**Public Interface:**
```python
import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class ModelOutput:
    seg_logits: torch.Tensor    # (B, num_classes, H, W) — raw logits, no softmax
    anomaly_map: torch.Tensor   # (B, 1, H, W) — sigmoid-activated uncertainty in [0,1]

class FusionEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        width_mult: float = 1.0,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return [f1, f2, f3, f4] feature maps at strides [2, 4, 8, 16]."""
        ...

class SegmentationHead(nn.Module):
    def __init__(
        self,
        encoder_channels: list[int],  # channels at each encoder stride
        num_classes: int,
    ) -> None: ...

    def forward(
        self,
        features: list[torch.Tensor],  # [f1, f2, f3, f4]
        input_size: tuple[int, int],   # (H, W) of original input
    ) -> torch.Tensor:
        """Return (B, num_classes, H, W) logits at full input resolution."""
        ...

class AnomalyHead(nn.Module):
    def __init__(
        self,
        in_channels: int,              # channels of deepest encoder feature
        hidden_channels: int = 64,
    ) -> None: ...

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Return (B, 1, H, W) anomaly map in [0, 1]."""
        ...

class FusionSentinelModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        backbone_width: float = 1.0,
        anomaly_head_channels: int = 64,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> ModelOutput:
        """x: (B, 6, H, W) fused tensor → ModelOutput."""
        ...
```

**Dependencies:**
- `torch`, `torch.nn`, `dataclasses`
- No imports from other fusionsentinel modules

**Example Usage:**
```python
import torch
from fusionsentinel.model import FusionSentinelModel

model = FusionSentinelModel(num_classes=10)
x = torch.randn(2, 6, 384, 384)
out = model(x)
assert out.seg_logits.shape == (2, 10, 384, 384)
assert out.anomaly_map.shape == (2, 1, 384, 384)
assert out.anomaly_map.min() >= 0.0 and out.anomaly_map.max() <= 1.0
```

---

### fusionsentinel/loss.py

**Responsibilities:**
- Implement `CrossModalConsistencyLoss(nn.Module)`: computes surface normals from the depth channel of the segmentation logits and from the LiDAR depth map; returns a scalar consistency penalty
- Implement `FusionLoss(nn.Module)`: aggregate loss combining cross-entropy segmentation loss, anomaly binary cross-entropy, and the consistency term weighted by `lambda_consistency`
- Expose a `compute_surface_normals` helper for use in evaluation

**Public Interface:**
```python
import torch
import torch.nn as nn

def compute_surface_normals(depth_map: torch.Tensor) -> torch.Tensor:
    """
    Compute surface normals from a depth map using finite differences.

    Args:
        depth_map: (B, 1, H, W) depth values

    Returns:
        normals: (B, 3, H, W) unit normal vectors
    """
    ...

class CrossModalConsistencyLoss(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None: ...

    def forward(
        self,
        pred_depth: torch.Tensor,   # (B, 1, H, W) depth predicted from seg head
        lidar_depth: torch.Tensor,  # (B, 1, H, W) LiDAR depth channel from input
        seg_confidence: torch.Tensor,  # (B, H, W) max softmax probability
    ) -> torch.Tensor:
        """Return scalar consistency loss tensor."""
        ...

class FusionLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        lambda_consistency: float = 0.5,
        ignore_index: int = 255,
    ) -> None: ...

    def forward(
        self,
        seg_logits: torch.Tensor,    # (B, num_classes, H, W)
        anomaly_map: torch.Tensor,   # (B, 1, H, W)
        seg_targets: torch.Tensor,   # (B, H, W) int64 class labels
        anomaly_targets: torch.Tensor,  # (B, H, W) binary anomaly ground truth
        lidar_depth: torch.Tensor,   # (B, 1, H, W) raw LiDAR depth channel
    ) -> dict[str, torch.Tensor]:
        """Return dict with keys: total, seg, anomaly, consistency."""
        ...
```

**Dependencies:**
- `torch`, `torch.nn`, `torch.nn.functional`
- No imports from other fusionsentinel modules

**Example Usage:**
```python
import torch
from fusionsentinel.loss import FusionLoss

loss_fn = FusionLoss(num_classes=10, lambda_consistency=0.5)
B, H, W = 2, 384, 384
losses = loss_fn(
    seg_logits=torch.randn(B, 10, H, W),
    anomaly_map=torch.sigmoid(torch.randn(B, 1, H, W)),
    seg_targets=torch.randint(0, 10, (B, H, W)),
    anomaly_targets=torch.randint(0, 2, (B, H, W)).float(),
    lidar_depth=torch.rand(B, 1, H, W),
)
assert "total" in losses
assert losses["total"].item() > 0
```

---

## Dependency Contracts (Read-Only)

### From task-1: fusionsentinel/__init__.py

```python
__version__: str
```

### From task-2: fusionsentinel/fusion.py

```python
def build_fusion_tensor(rgb_image: np.ndarray, lidar_map: np.ndarray) -> torch.Tensor:
    """Returns (6, H, W) float32 tensor."""
    ...
```

*(model.py and loss.py do not import fusion.py directly — listed here for context only)*

---

## Test Expectations

### Unit Tests

**model.py tests:**
- [ ] `test_model_forward_output_shapes`: `FusionSentinelModel(num_classes=10).forward(torch.randn(2, 6, 384, 384))` produces `seg_logits.shape == (2, 10, 384, 384)` and `anomaly_map.shape == (2, 1, 384, 384)`
- [ ] `test_model_anomaly_map_range`: `anomaly_map` values are all in `[0.0, 1.0]` (sigmoid output)
- [ ] `test_model_seg_logits_unbounded`: `seg_logits` may contain values outside `[0, 1]` (raw logits, no softmax applied inside forward)
- [ ] `test_model_different_num_classes`: `FusionSentinelModel(num_classes=5)` produces `seg_logits.shape[1] == 5`
- [ ] `test_encoder_feature_pyramid_count`: `FusionEncoder().forward(x)` returns a list of exactly 4 tensors
- [ ] `test_encoder_feature_pyramid_strides`: Feature map spatial dims are `[H/2, H/4, H/8, H/16]` for input `(B, 6, H, W)` with `H=W=384`
- [ ] `test_model_batch_size_one`: Model forward pass with `batch_size=1` does not raise (BatchNorm edge case)
- [ ] `test_model_gradient_flow`: `loss.backward()` on output does not raise; `model.parameters()` have `.grad` set

**loss.py tests:**
- [ ] `test_compute_surface_normals_shape`: Input `(2, 1, 64, 64)` → output `(2, 3, 64, 64)`
- [ ] `test_compute_surface_normals_unit_vectors`: Each spatial location's normal vector has L2 norm ≈ 1.0 (within 1e-5)
- [ ] `test_fusion_loss_returns_all_keys`: `FusionLoss.forward(...)` returns dict with keys `total`, `seg`, `anomaly`, `consistency`
- [ ] `test_fusion_loss_total_is_sum`: `losses["total"] ≈ losses["seg"] + losses["anomaly"] + 0.5 * losses["consistency"]`
- [ ] `test_fusion_loss_positive`: All loss values are non-negative scalars
- [ ] `test_consistency_loss_zero_for_flat_depth`: When both `pred_depth` and `lidar_depth` are constant (flat surface), consistency loss is near zero
- [ ] `test_consistency_loss_penalizes_disagreement`: When pred normals and LiDAR normals point in opposite directions, consistency loss > 0
- [ ] `test_fusion_loss_ignore_index`: `seg_targets` pixels with value `255` are excluded from segmentation loss computation

### Test Data Requirements
- Small tensors: `B=2, H=64, W=64` for speed
- Flat-depth fixture: `torch.ones(2, 1, 64, 64) * 5.0` for consistency loss zero-case
- Conflicting-depth fixture: `pred_depth = ones`, `lidar_depth = -ones` clipped to positive range

### Mocking Requirements
- No external mocks needed; all operations are in-memory tensor arithmetic
- Use CPU tensors throughout unit tests (no CUDA requirement)
