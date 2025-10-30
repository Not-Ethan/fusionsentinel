"""Unit tests for fusionsentinel/model.py and fusionsentinel/loss.py."""

import pytest
import torch

from fusionsentinel.model import (
    FusionEncoder,
    FusionSentinelModel,
    ModelOutput,
)
from fusionsentinel.loss import (
    CrossModalConsistencyLoss,
    FusionLoss,
    compute_surface_normals,
)


# ---------------------------------------------------------------------------
# model.py tests
# ---------------------------------------------------------------------------

class TestFusionSentinelModelForward:
    def setup_method(self):
        self.model = FusionSentinelModel(num_classes=10)
        self.x = torch.randn(2, 6, 384, 384)

    def test_model_forward_output_shapes(self):
        out = self.model(self.x)
        assert isinstance(out, ModelOutput)
        assert out.seg_logits.shape == (2, 10, 384, 384)
        assert out.anomaly_map.shape == (2, 1, 384, 384)

    def test_model_anomaly_map_range(self):
        out = self.model(self.x)
        assert out.anomaly_map.min().item() >= 0.0
        assert out.anomaly_map.max().item() <= 1.0

    def test_model_seg_logits_unbounded(self):
        # Raw logits: must allow values outside [0, 1]
        # Run multiple times to get a variety of activations
        torch.manual_seed(0)
        model = FusionSentinelModel(num_classes=10)
        x = torch.randn(2, 6, 64, 64) * 10  # large input to push logits outside [0,1]
        out = model(x)
        # At least some logit values should be outside [0, 1]
        outside = (out.seg_logits > 1.0) | (out.seg_logits < 0.0)
        assert outside.any(), "seg_logits should be raw logits (not softmax/sigmoid activated)"

    def test_model_different_num_classes(self):
        model = FusionSentinelModel(num_classes=5)
        x = torch.randn(2, 6, 64, 64)
        out = model(x)
        assert out.seg_logits.shape[1] == 5

    def test_model_batch_size_one(self):
        model = FusionSentinelModel(num_classes=10)
        x = torch.randn(1, 6, 64, 64)
        # Should not raise
        out = model(x)
        assert out.seg_logits.shape[0] == 1
        assert out.anomaly_map.shape[0] == 1

    def test_model_gradient_flow(self):
        model = FusionSentinelModel(num_classes=10)
        x = torch.randn(2, 6, 64, 64, requires_grad=False)
        out = model(x)
        loss = out.seg_logits.sum() + out.anomaly_map.sum()
        loss.backward()
        has_grad = [p.grad is not None for p in model.parameters()]
        assert all(has_grad), "All parameters should have gradients after backward"


class TestFusionEncoder:
    def test_encoder_feature_pyramid_count(self):
        encoder = FusionEncoder()
        x = torch.randn(2, 6, 64, 64)
        features = encoder(x)
        assert isinstance(features, list)
        assert len(features) == 4

    def test_encoder_feature_pyramid_strides(self):
        encoder = FusionEncoder()
        H, W = 384, 384
        x = torch.randn(2, 6, H, W)
        features = encoder(x)
        f1, f2, f3, f4 = features
        assert f1.shape[2] == H // 2 and f1.shape[3] == W // 2, f"f1 spatial: {f1.shape}"
        assert f2.shape[2] == H // 4 and f2.shape[3] == W // 4, f"f2 spatial: {f2.shape}"
        assert f3.shape[2] == H // 8 and f3.shape[3] == W // 8, f"f3 spatial: {f3.shape}"
        assert f4.shape[2] == H // 16 and f4.shape[3] == W // 16, f"f4 spatial: {f4.shape}"


# ---------------------------------------------------------------------------
# loss.py tests
# ---------------------------------------------------------------------------

class TestComputeSurfaceNormals:
    def test_compute_surface_normals_shape(self):
        depth = torch.rand(2, 1, 64, 64)
        normals = compute_surface_normals(depth)
        assert normals.shape == (2, 3, 64, 64)

    def test_compute_surface_normals_unit_vectors(self):
        depth = torch.rand(2, 1, 64, 64)
        normals = compute_surface_normals(depth)
        norms = torch.norm(normals, p=2, dim=1)  # (B, H, W)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), \
            f"Normal vectors are not unit: max deviation = {(norms - 1.0).abs().max().item()}"


class TestCrossModalConsistencyLoss:
    def test_consistency_loss_zero_for_flat_depth(self):
        # Flat (constant) depth → normals are all (0, 0, 1) → perfectly aligned
        pred_depth = torch.ones(2, 1, 64, 64) * 5.0
        lidar_depth = torch.ones(2, 1, 64, 64) * 5.0
        seg_confidence = torch.ones(2, 64, 64)

        loss_fn = CrossModalConsistencyLoss()
        loss = loss_fn(pred_depth, lidar_depth, seg_confidence)
        assert loss.item() < 1e-4, f"Flat depth consistency loss should be ~0, got {loss.item()}"

    def test_consistency_loss_penalizes_disagreement(self):
        B, H, W = 2, 64, 64
        # pred_depth: slopes left-to-right (increasing x)
        pred_depth = torch.arange(W, dtype=torch.float32).view(1, 1, 1, W).expand(B, 1, H, W).clone()
        # lidar_depth: slopes right-to-left (decreasing x) — opposite slope
        lidar_depth = torch.arange(W - 1, -1, -1, dtype=torch.float32).view(1, 1, 1, W).expand(B, 1, H, W).clone()
        seg_confidence = torch.ones(B, H, W)

        loss_fn = CrossModalConsistencyLoss()
        loss = loss_fn(pred_depth, lidar_depth, seg_confidence)
        assert loss.item() > 0.0, "Consistency loss should be > 0 when normals disagree"


class TestFusionLoss:
    def _make_inputs(self, B=2, H=64, W=64, num_classes=10):
        seg_logits = torch.randn(B, num_classes, H, W)
        anomaly_map = torch.sigmoid(torch.randn(B, 1, H, W))
        seg_targets = torch.randint(0, num_classes, (B, H, W))
        anomaly_targets = torch.randint(0, 2, (B, H, W)).float()
        lidar_depth = torch.rand(B, 1, H, W)
        return seg_logits, anomaly_map, seg_targets, anomaly_targets, lidar_depth

    def test_fusion_loss_returns_all_keys(self):
        loss_fn = FusionLoss(num_classes=10)
        losses = loss_fn(*self._make_inputs())
        for key in ("total", "seg", "anomaly", "consistency"):
            assert key in losses, f"Missing key: {key}"

    def test_fusion_loss_total_is_sum(self):
        loss_fn = FusionLoss(num_classes=10, lambda_consistency=0.5)
        losses = loss_fn(*self._make_inputs())
        expected_total = losses["seg"] + losses["anomaly"] + 0.5 * losses["consistency"]
        assert torch.allclose(losses["total"], expected_total, atol=1e-5), \
            f"total={losses['total'].item()}, expected={expected_total.item()}"

    def test_fusion_loss_positive(self):
        loss_fn = FusionLoss(num_classes=10)
        losses = loss_fn(*self._make_inputs())
        for key, val in losses.items():
            assert val.item() >= 0.0, f"Loss '{key}' should be non-negative, got {val.item()}"
            assert val.shape == (), f"Loss '{key}' should be a scalar tensor"

    def test_fusion_loss_ignore_index(self):
        B, H, W, num_classes = 2, 64, 64, 10
        seg_logits = torch.randn(B, num_classes, H, W)
        anomaly_map = torch.sigmoid(torch.randn(B, 1, H, W))
        # All pixels are ignore_index
        seg_targets_all_ignored = torch.full((B, H, W), 255, dtype=torch.long)
        anomaly_targets = torch.randint(0, 2, (B, H, W)).float()
        lidar_depth = torch.rand(B, 1, H, W)

        loss_fn = FusionLoss(num_classes=num_classes, ignore_index=255)
        losses = loss_fn(seg_logits, anomaly_map, seg_targets_all_ignored, anomaly_targets, lidar_depth)

        # With all pixels ignored, seg loss should be 0 (or NaN → handle gracefully)
        # At minimum, the forward should not raise
        assert "seg" in losses
        # Seg loss with all ignore pixels should be 0.0 or close to 0.0
        assert losses["seg"].item() == 0.0 or torch.isnan(losses["seg"]), \
            f"Seg loss with all-ignored targets should be 0.0, got {losses['seg'].item()}"
