# Task 2: Early Fusion Encoder + Dataset Loader

## System Overview

Task 2 implements the two data-path modules that sit at the pipeline entry point. `fusion.py` converts raw LiDAR point clouds into a camera-aligned depth+intensity map and concatenates it with the RGB image to produce the 6-channel input tensor consumed by the model backbone. `dataset.py` wraps a directory of synchronized camera/LiDAR frame pairs into a `torch.utils.data.Dataset` that returns `(fused_tensor, seg_mask)` tuples ready for DataLoader batching. Both modules are purely data-processing; they contain no learnable parameters.

## Files to Implement

### fusionsentinel/fusion.py

**Responsibilities:**
- Voxelize an input LiDAR point cloud (N×4 array: x, y, z, intensity) into a regular grid
- Project 3-D points into the camera image plane using a calibration extrinsic+intrinsic matrix
- Build a 2-channel LiDAR projection map (depth channel, intensity channel) at image resolution
- Optionally build a 3rd channel (height above ground) for the full 3-channel LiDAR map
- Concatenate the LiDAR map with the 3-channel RGB image to produce a `(6, H, W)` float32 tensor

**Public Interface:**
```python
import numpy as np
import torch

def voxelize_pointcloud(
    points: np.ndarray,          # (N, 4): x, y, z, intensity
    voxel_size: float = 0.1,     # metres per voxel
) -> np.ndarray:
    """Return (M, 4) array of voxel-averaged points."""
    ...

def project_lidar_to_image(
    points: np.ndarray,           # (N, 4): x, y, z, intensity (camera frame)
    intrinsics: np.ndarray,       # (3, 3) camera intrinsic matrix
    image_size: tuple[int, int],  # (H, W)
) -> np.ndarray:
    """Return (3, H, W) float32 array: [depth, intensity, height_above_ground]."""
    ...

def build_fusion_tensor(
    rgb_image: np.ndarray,        # (H, W, 3) uint8 or float32
    lidar_map: np.ndarray,        # (3, H, W) float32
) -> torch.Tensor:
    """Return (6, H, W) float32 tensor normalised to [0, 1]."""
    ...
```

**Dependencies:**
- `numpy`, `torch` (standard; from requirements.txt)
- No imports from other fusionsentinel modules

**Example Usage:**
```python
from fusionsentinel.fusion import voxelize_pointcloud, project_lidar_to_image, build_fusion_tensor
import numpy as np

points = np.random.randn(10000, 4).astype(np.float32)
intrinsics = np.eye(3, dtype=np.float32)
intrinsics[0, 0] = intrinsics[1, 1] = 500.0  # focal length
intrinsics[0, 2], intrinsics[1, 2] = 320.0, 240.0  # principal point

vox = voxelize_pointcloud(points, voxel_size=0.1)
lidar_map = project_lidar_to_image(vox, intrinsics, image_size=(480, 640))
rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
tensor = build_fusion_tensor(rgb, lidar_map)
assert tensor.shape == (6, 480, 640)
```

---

### fusionsentinel/dataset.py

**Responsibilities:**
- Implement `FusionDataset(torch.utils.data.Dataset)` that scans a directory for matched camera/LiDAR/mask triplets
- Load RGB images via PIL/torchvision and LiDAR point clouds via Open3D
- Apply optional image-space augmentations (horizontal flip, crop) consistently across all channels
- Return `(fused_tensor, seg_mask)` where `fused_tensor` is `(6, H, W)` float32 and `seg_mask` is `(H, W)` int64

**Public Interface:**
```python
import torch
from torch.utils.data import Dataset
from pathlib import Path

class FusionDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        image_size: tuple[int, int] = (384, 384),   # (H, W)
        augment: bool = False,
        intrinsics: np.ndarray | None = None,        # (3,3); identity if None
    ) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (fused_tensor (6,H,W) float32, seg_mask (H,W) int64)."""
        ...
```

**Dependencies:**
- `fusionsentinel.fusion` — `build_fusion_tensor`, `project_lidar_to_image`, `voxelize_pointcloud`
- `torch`, `torchvision`, `open3d`, `numpy`, `PIL`

**Example Usage:**
```python
from fusionsentinel.dataset import FusionDataset
from torch.utils.data import DataLoader

ds = FusionDataset("data/train/", image_size=(384, 384), augment=True)
loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2)
images, masks = next(iter(loader))
assert images.shape == (4, 6, 384, 384)
assert masks.shape == (4, 384, 384)
assert masks.dtype == torch.int64
```

---

## Dependency Contracts (Read-Only)

### From task-1: fusionsentinel/__init__.py

```python
__version__: str
```

---

## Test Expectations

### Unit Tests

**fusion.py tests:**
- [ ] `test_voxelize_reduces_point_count`: Input 10 000 random points with `voxel_size=0.5` returns fewer than 10 000 points
- [ ] `test_voxelize_output_shape`: Output array has shape `(M, 4)` with `M >= 1`
- [ ] `test_project_lidar_returns_correct_shape`: `project_lidar_to_image` with `image_size=(480, 640)` returns array of shape `(3, 480, 640)`
- [ ] `test_project_lidar_depth_non_negative`: All values in channel 0 (depth) of the projection map are `>= 0`
- [ ] `test_build_fusion_tensor_shape`: Given `(480, 640, 3)` RGB and `(3, 480, 640)` LiDAR map, output tensor shape is `(6, 480, 640)`
- [ ] `test_build_fusion_tensor_dtype`: Output tensor dtype is `torch.float32`
- [ ] `test_build_fusion_tensor_range`: All values in output tensor are in `[0.0, 1.0]`
- [ ] `test_build_fusion_tensor_empty_lidar`: LiDAR map of all zeros produces a valid tensor (no NaN/Inf)

**dataset.py tests:**
- [ ] `test_dataset_len`: `len(FusionDataset(root))` returns the correct number of samples matching the fixture directory
- [ ] `test_dataset_getitem_shapes`: `ds[0]` returns `(tensor, mask)` where `tensor.shape == (6, H, W)` and `mask.shape == (H, W)`
- [ ] `test_dataset_mask_dtype`: `mask.dtype == torch.int64`
- [ ] `test_dataset_tensor_range`: `tensor` values are in `[0.0, 1.0]`
- [ ] `test_dataset_augment_flag`: Constructing with `augment=True` does not raise; output shapes remain correct

### Test Data Requirements
- Synthetic fixture directory with 3 samples: each sample is a `(384×384)` PNG image, a small `.pcd` file (50 random points), and a `(384×384)` single-channel PNG segmentation mask
- Fixture camera intrinsics: 3×3 identity scaled with `fx=fy=200, cx=192, cy=192`

### Mocking Requirements
- Open3D `read_point_cloud` should be mocked in unit tests to return a synthetic `PointCloud` with 50 random points, avoiding filesystem I/O for fast tests
- PIL `Image.open` can be called on real fixture PNGs (tiny test images)
