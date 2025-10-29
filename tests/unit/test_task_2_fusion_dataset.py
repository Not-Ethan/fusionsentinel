"""Unit tests for fusionsentinel/fusion.py and fusionsentinel/dataset.py."""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def intrinsics():
    """3x3 camera intrinsic matrix."""
    K = np.array([
        [200.0, 0.0, 192.0],
        [0.0, 200.0, 192.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    return K


@pytest.fixture
def random_points():
    """10 000 random (N, 4) points in front of camera (positive z)."""
    rng = np.random.default_rng(42)
    points = rng.standard_normal((10000, 4)).astype(np.float32)
    points[:, 2] = np.abs(points[:, 2]) + 0.1  # ensure z > 0
    return points


@pytest.fixture
def small_points():
    """50 random points in camera frame with positive z."""
    rng = np.random.default_rng(7)
    points = rng.standard_normal((50, 4)).astype(np.float32)
    points[:, 2] = np.abs(points[:, 2]) + 0.5
    return points


@pytest.fixture
def rgb_image():
    """(480, 640, 3) uint8 RGB image."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def lidar_map_480_640():
    """(3, 480, 640) float32 LiDAR map."""
    rng = np.random.default_rng(1)
    return rng.random((3, 480, 640)).astype(np.float32)


@pytest.fixture
def fixture_dataset_dir(tmp_path):
    """
    Create a synthetic fixture directory with 3 samples.
    Each sample: 384x384 PNG image, 50-point .pcd file, 384x384 mask PNG.
    """
    rng = np.random.default_rng(99)

    for i in range(3):
        # RGB image
        img_array = rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)
        img = Image.fromarray(img_array, mode="RGB")
        img.save(tmp_path / f"sample_{i:03d}.png")

        # Segmentation mask (single-channel)
        mask_array = rng.integers(0, 5, (384, 384), dtype=np.uint8)
        mask = Image.fromarray(mask_array, mode="L")
        mask.save(tmp_path / f"sample_{i:03d}_mask.png")

        # Minimal .pcd file (ASCII format)
        pts = rng.standard_normal((50, 3)).astype(np.float32)
        pts[:, 2] = np.abs(pts[:, 2]) + 0.5  # positive z
        pcd_path = tmp_path / f"sample_{i:03d}.pcd"
        _write_pcd(pcd_path, pts)

    return tmp_path


def _write_pcd(path, points):
    """Write a minimal ASCII PCD file."""
    n = len(points)
    with open(path, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z\n")
        f.write("SIZE 4 4 4\n")
        f.write("TYPE F F F\n")
        f.write("COUNT 1 1 1\n")
        f.write(f"WIDTH {n}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {n}\n")
        f.write("DATA ascii\n")
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def _make_mock_pcd(points_np):
    """Create a mock Open3D PointCloud from a (N,3) numpy array."""
    mock_pcd = MagicMock()
    mock_pcd.points = points_np
    mock_pcd.has_colors.return_value = False
    return mock_pcd


# ---------------------------------------------------------------------------
# fusion.py tests
# ---------------------------------------------------------------------------

class TestVoxelizePointcloud:
    def test_voxelize_reduces_point_count(self, random_points):
        from fusionsentinel.fusion import voxelize_pointcloud
        vox = voxelize_pointcloud(random_points, voxel_size=0.5)
        assert vox.shape[0] < random_points.shape[0]

    def test_voxelize_output_shape(self, random_points):
        from fusionsentinel.fusion import voxelize_pointcloud
        vox = voxelize_pointcloud(random_points, voxel_size=0.5)
        assert vox.ndim == 2
        assert vox.shape[1] == 4
        assert vox.shape[0] >= 1


class TestProjectLidarToImage:
    def test_project_lidar_returns_correct_shape(self, small_points, intrinsics):
        from fusionsentinel.fusion import project_lidar_to_image
        lidar_map = project_lidar_to_image(small_points, intrinsics, image_size=(480, 640))
        assert lidar_map.shape == (3, 480, 640)

    def test_project_lidar_depth_non_negative(self, small_points, intrinsics):
        from fusionsentinel.fusion import project_lidar_to_image
        lidar_map = project_lidar_to_image(small_points, intrinsics, image_size=(480, 640))
        assert np.all(lidar_map[0] >= 0.0)


class TestBuildFusionTensor:
    def test_build_fusion_tensor_shape(self, rgb_image, lidar_map_480_640):
        from fusionsentinel.fusion import build_fusion_tensor
        tensor = build_fusion_tensor(rgb_image, lidar_map_480_640)
        assert tensor.shape == (6, 480, 640)

    def test_build_fusion_tensor_dtype(self, rgb_image, lidar_map_480_640):
        from fusionsentinel.fusion import build_fusion_tensor
        tensor = build_fusion_tensor(rgb_image, lidar_map_480_640)
        assert tensor.dtype == torch.float32

    def test_build_fusion_tensor_range(self, rgb_image, lidar_map_480_640):
        from fusionsentinel.fusion import build_fusion_tensor
        tensor = build_fusion_tensor(rgb_image, lidar_map_480_640)
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0

    def test_build_fusion_tensor_empty_lidar(self, rgb_image):
        from fusionsentinel.fusion import build_fusion_tensor
        lidar_zeros = np.zeros((3, 480, 640), dtype=np.float32)
        tensor = build_fusion_tensor(rgb_image, lidar_zeros)
        assert tensor.shape == (6, 480, 640)
        assert not torch.any(torch.isnan(tensor))
        assert not torch.any(torch.isinf(tensor))


# ---------------------------------------------------------------------------
# dataset.py tests
# ---------------------------------------------------------------------------

class TestFusionDataset:
    def _mock_read_pcd(self, path):
        """Return a mock PointCloud with 50 random points."""
        rng = np.random.default_rng(hash(str(path)) % (2**31))
        pts = rng.standard_normal((50, 3)).astype(np.float32)
        pts[:, 2] = np.abs(pts[:, 2]) + 0.5
        return _make_mock_pcd(pts)

    def test_dataset_len(self, fixture_dataset_dir, intrinsics):
        from fusionsentinel.dataset import FusionDataset
        with patch("open3d.io.read_point_cloud", side_effect=self._mock_read_pcd):
            ds = FusionDataset(fixture_dataset_dir, image_size=(384, 384), intrinsics=intrinsics)
        assert len(ds) == 3

    def test_dataset_getitem_shapes(self, fixture_dataset_dir, intrinsics):
        from fusionsentinel.dataset import FusionDataset
        with patch("open3d.io.read_point_cloud", side_effect=self._mock_read_pcd):
            ds = FusionDataset(fixture_dataset_dir, image_size=(384, 384), intrinsics=intrinsics)
            tensor, mask = ds[0]
        assert tensor.shape == (6, 384, 384)
        assert mask.shape == (384, 384)

    def test_dataset_mask_dtype(self, fixture_dataset_dir, intrinsics):
        from fusionsentinel.dataset import FusionDataset
        with patch("open3d.io.read_point_cloud", side_effect=self._mock_read_pcd):
            ds = FusionDataset(fixture_dataset_dir, image_size=(384, 384), intrinsics=intrinsics)
            _, mask = ds[0]
        assert mask.dtype == torch.int64

    def test_dataset_tensor_range(self, fixture_dataset_dir, intrinsics):
        from fusionsentinel.dataset import FusionDataset
        with patch("open3d.io.read_point_cloud", side_effect=self._mock_read_pcd):
            ds = FusionDataset(fixture_dataset_dir, image_size=(384, 384), intrinsics=intrinsics)
            tensor, _ = ds[0]
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0

    def test_dataset_augment_flag(self, fixture_dataset_dir, intrinsics):
        from fusionsentinel.dataset import FusionDataset
        with patch("open3d.io.read_point_cloud", side_effect=self._mock_read_pcd):
            ds = FusionDataset(
                fixture_dataset_dir, image_size=(384, 384), augment=True, intrinsics=intrinsics
            )
            tensor, mask = ds[0]
        assert tensor.shape == (6, 384, 384)
        assert mask.shape == (384, 384)
