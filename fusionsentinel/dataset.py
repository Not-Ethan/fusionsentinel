"""Synchronized camera/LiDAR dataset loader for FusionSentinel."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from fusionsentinel.fusion import build_fusion_tensor, project_lidar_to_image, voxelize_pointcloud


class FusionDataset(Dataset):
    def __init__(
        self,
        root_dir,
        image_size: tuple = (384, 384),  # (H, W)
        augment: bool = False,
        intrinsics=None,                 # (3,3) numpy array; identity-scaled if None
    ) -> None:
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.augment = augment

        if intrinsics is not None:
            self.intrinsics = intrinsics.astype(np.float32)
        else:
            H, W = image_size
            self.intrinsics = np.array([
                [200.0, 0.0, W / 2.0],
                [0.0, 200.0, H / 2.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float32)

        # Discover samples: match image, lidar, mask triplets
        self.samples = self._discover_samples()

    def _discover_samples(self):
        """Find matched (image, lidar, mask) triplets in root_dir."""
        samples = []
        img_dir = self.root_dir / "images"
        lidar_dir = self.root_dir / "lidar"
        mask_dir = self.root_dir / "masks"

        if not img_dir.exists() or not lidar_dir.exists() or not mask_dir.exists():
            # Fallback: scan root for files with matching stem
            img_files = sorted(self.root_dir.glob("*.png"))
            for img_path in img_files:
                stem = img_path.stem
                # Skip mask files (named *_mask.png or mask_*.png)
                if "_mask" in stem or stem.startswith("mask"):
                    continue
                lidar_path = self.root_dir / f"{stem}.pcd"
                mask_path = self.root_dir / f"{stem}_mask.png"
                if lidar_path.exists() and mask_path.exists():
                    samples.append((img_path, lidar_path, mask_path))
        else:
            img_files = sorted(img_dir.glob("*.png"))
            for img_path in img_files:
                stem = img_path.stem
                lidar_path = lidar_dir / f"{stem}.pcd"
                mask_path = mask_dir / f"{stem}.png"
                if lidar_path.exists() and mask_path.exists():
                    samples.append((img_path, lidar_path, mask_path))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """Return (fused_tensor (6,H,W) float32, seg_mask (H,W) int64)."""
        img_path, lidar_path, mask_path = self.samples[idx]
        H, W = self.image_size

        # Load RGB image
        rgb_pil = Image.open(img_path).convert("RGB").resize((W, H), Image.BILINEAR)
        rgb = np.array(rgb_pil, dtype=np.float32)

        # Load mask
        mask_pil = Image.open(mask_path).resize((W, H), Image.NEAREST)
        mask = np.array(mask_pil, dtype=np.int64)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # Load LiDAR point cloud (mocked or real)
        points = self._load_pointcloud(lidar_path)

        # Apply augmentations consistently
        if self.augment:
            rgb, points, mask = self._augment(rgb, points, mask, H, W)

        # Project LiDAR to image plane
        lidar_map = project_lidar_to_image(points, self.intrinsics, (H, W))

        # Build 6-channel fusion tensor
        fused = build_fusion_tensor(rgb, lidar_map)

        seg_mask = torch.from_numpy(mask).long()
        return fused, seg_mask

    def _load_pointcloud(self, lidar_path: Path) -> np.ndarray:
        """Load point cloud from .pcd file, return (N, 4) float32 array."""
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(lidar_path))
            pts = np.asarray(pcd.points, dtype=np.float32)
            if pts.shape[0] == 0:
                return np.zeros((1, 4), dtype=np.float32)
            # open3d points are (N, 3); add intensity column of zeros if not available
            intensity = np.zeros((pts.shape[0], 1), dtype=np.float32)
            if pcd.has_colors():
                # Use mean of color channels as proxy for intensity
                colors = np.asarray(pcd.colors, dtype=np.float32)
                intensity = colors.mean(axis=1, keepdims=True)
            points = np.concatenate([pts, intensity], axis=1)
            return points
        except Exception:
            return np.zeros((1, 4), dtype=np.float32)

    def _augment(self, rgb, points, mask, H, W):
        """Apply consistent augmentations to rgb, points, and mask."""
        # Random horizontal flip
        if random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            mask = np.fliplr(mask).copy()
            if points.shape[0] > 0:
                # Flip x coordinate
                points = points.copy()
                points[:, 0] = -points[:, 0]

        return rgb, points, mask
