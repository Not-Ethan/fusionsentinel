"""Tests for fusionsentinel.loss module."""

import pytest
import torch
import torch.nn.functional as F

from fusionsentinel.loss import (
    compute_surface_normals,
    CrossModalConsistencyLoss,
    FusionLoss,
)


# ---------------------------------------------------------------------------
# compute_surface_normals
# ---------------------------------------------------------------------------

class TestComputeSurfaceNormals:
    def test_output_shape(self):
        depth = torch.randn(2, 1, 64, 64)
        normals = compute_surface_normals(depth)
        assert normals.shape == (2, 3, 64, 64)

    def test_unit_vectors(self):
        depth = torch.randn(2, 1, 64, 64)
        normals = compute_surface_normals(depth)
        norms = normals.norm(p=2, dim=1)  # (B, H, W)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_flat_depth_points_up(self):
        # Flat surface: all depth values identical → normals should point in z direction
        depth = torch.ones(1, 1, 16, 16) * 5.0
        normals = compute_surface_normals(depth)
        # nx and ny should be ~0, nz should be ~1
        assert torch.allclose(normals[:, 0], torch.zeros(1, 16, 16), atol=1e-5)
        assert torch.allclose(normals[:, 1], torch.zeros(1, 16, 16), atol=1e-5)
        assert torch.allclose(normals[:, 2], torch.ones(1, 16, 16), atol=1e-5)


# ---------------------------------------------------------------------------
# FusionLoss
# ---------------------------------------------------------------------------

@pytest.fixture
def small_loss_inputs():
    B, C, H, W = 2, 4, 32, 32
    seg_logits = torch.randn(B, C, H, W)
    anomaly_map = torch.sigmoid(torch.randn(B, 1, H, W))
    seg_targets = torch.randint(0, C, (B, H, W))
    anomaly_targets = torch.randint(0, 2, (B, H, W)).float()
    lidar_depth = torch.rand(B, 1, H, W) + 0.1
    return seg_logits, anomaly_map, seg_targets, anomaly_targets, lidar_depth


class TestFusionLoss:
    def test_returns_all_keys(self, small_loss_inputs):
        loss_fn = FusionLoss(num_classes=4)
        losses = loss_fn(*small_loss_inputs)
        assert set(losses.keys()) == {"total", "seg", "anomaly", "consistency"}

    def test_total_is_weighted_sum(self, small_loss_inputs):
        lam = 0.5
        loss_fn = FusionLoss(num_classes=4, lambda_consistency=lam)
        losses = loss_fn(*small_loss_inputs)
        expected = losses["seg"] + losses["anomaly"] + lam * losses["consistency"]
        assert torch.allclose(losses["total"], expected, atol=1e-5)

    def test_all_losses_positive(self, small_loss_inputs):
        loss_fn = FusionLoss(num_classes=4)
        losses = loss_fn(*small_loss_inputs)
        for key in ("total", "seg", "anomaly", "consistency"):
            assert losses[key].item() >= 0.0, f"{key} loss is negative"

    def test_all_losses_scalar(self, small_loss_inputs):
        loss_fn = FusionLoss(num_classes=4)
        losses = loss_fn(*small_loss_inputs)
        for key in ("total", "seg", "anomaly", "consistency"):
            assert losses[key].shape == (), f"{key} is not a scalar"

    def test_ignore_index_excluded(self):
        """Pixels with seg_target == 255 should not contribute to seg loss."""
        B, C, H, W = 2, 4, 32, 32
        seg_logits = torch.randn(B, C, H, W)
        anomaly_map = torch.sigmoid(torch.randn(B, 1, H, W))
        seg_targets_valid = torch.randint(0, C, (B, H, W))
        seg_targets_all_ignored = torch.full((B, H, W), 255, dtype=torch.long)
        anomaly_targets = torch.zeros(B, H, W)
        lidar_depth = torch.rand(B, 1, H, W) + 0.1

        loss_fn = FusionLoss(num_classes=C, ignore_index=255)
        losses_valid = loss_fn(seg_logits, anomaly_map, seg_targets_valid, anomaly_targets, lidar_depth)
        losses_ignored = loss_fn(seg_logits, anomaly_map, seg_targets_all_ignored, anomaly_targets, lidar_depth)

        # When all targets are ignored, seg loss should be 0
        assert losses_ignored["seg"].item() == pytest.approx(0.0, abs=1e-5)
        # Valid targets should produce nonzero seg loss
        assert losses_valid["seg"].item() > 0.0


# ---------------------------------------------------------------------------
# CrossModalConsistencyLoss
# ---------------------------------------------------------------------------

class TestCrossModalConsistencyLoss:
    def test_zero_for_flat_depth(self):
        """Flat pred and lidar depth → consistency loss near 0."""
        loss_fn = CrossModalConsistencyLoss()
        B, H, W = 2, 32, 32
        flat = torch.ones(B, 1, H, W) * 5.0
        seg_confidence = torch.ones(B, H, W)
        loss = loss_fn(flat, flat, seg_confidence)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_penalizes_disagreement(self):
        """Disagreeing normals → loss > 0."""
        loss_fn = CrossModalConsistencyLoss()
        B, H, W = 2, 32, 32
        # Create depth maps that produce clearly different normals
        x = torch.linspace(0, 1, W).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        pred_depth = x.clone()
        lidar_depth = -x.clone() + 1.0  # opposite slope
        seg_confidence = torch.ones(B, H, W)
        loss = loss_fn(pred_depth, lidar_depth, seg_confidence)
        assert loss.item() > 0.0
