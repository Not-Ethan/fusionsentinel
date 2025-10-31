"""Unit tests for task-4: training loop and evaluation suite."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fusionsentinel.train import (
    load_config,
    build_optimizer,
    train_one_epoch,
    val_one_epoch,
    save_checkpoint,
)
from fusionsentinel.evaluate import (
    compute_miou,
    compute_false_negative_rate,
    compute_ece,
    compute_redundancy_score,
)
from fusionsentinel.model import FusionSentinelModel
from fusionsentinel.loss import FusionLoss


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

NUM_CLASSES = 4
IMG_H = 64
IMG_W = 64
BATCH_SIZE = 2


@pytest.fixture
def cfg(tmp_path):
    """Minimal config dict matching expected structure."""
    return {
        "model": {
            "num_classes": NUM_CLASSES,
            "backbone_width": 1.0,
            "anomaly_head_channels": 64,
        },
        "training": {
            "epochs": 2,
            "batch_size": BATCH_SIZE,
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "consistency_loss_weight": 0.5,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
        },
        "data": {
            "train_dir": "data/train/",
            "val_dir": "data/val/",
            "image_size": [IMG_H, IMG_W],
            "num_lidar_channels": 3,
        },
        "logging": {
            "use_wandb": False,
            "project_name": "fusionsentinel",
            "run_name": None,
        },
    }


@pytest.fixture
def small_model():
    model = FusionSentinelModel(num_classes=NUM_CLASSES)
    return model


@pytest.fixture
def loss_fn():
    return FusionLoss(num_classes=NUM_CLASSES, lambda_consistency=0.5)


@pytest.fixture
def synthetic_loader():
    """Synthetic DataLoader yielding (B, 6, H, W) fused tensors and (B, H, W) seg masks."""
    fused = torch.randn(4, 6, IMG_H, IMG_W)
    masks = torch.randint(0, NUM_CLASSES, (4, IMG_H, IMG_W))
    dataset = TensorDataset(fused, masks)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


# ---------------------------------------------------------------------------
# Tests — train.py: load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_load_config_returns_dict(self):
        result = load_config("configs/train.yaml")
        assert isinstance(result, dict)

    def test_load_config_has_required_keys(self):
        result = load_config("configs/train.yaml")
        for key in ("training", "model", "data", "logging"):
            assert key in result, f"Missing key: {key}"

    def test_load_config_training_epochs(self):
        result = load_config("configs/train.yaml")
        assert result["training"]["epochs"] == 50


# ---------------------------------------------------------------------------
# Tests — train.py: build_optimizer
# ---------------------------------------------------------------------------

class TestBuildOptimizer:
    def test_build_optimizer_type(self, small_model, cfg):
        optimizer = build_optimizer(small_model, cfg)
        assert isinstance(optimizer, torch.optim.AdamW)

    def test_build_optimizer_lr(self, small_model, cfg):
        optimizer = build_optimizer(small_model, cfg)
        lr = optimizer.param_groups[0]["lr"]
        assert lr == cfg["training"]["learning_rate"]

    def test_build_optimizer_weight_decay(self, small_model, cfg):
        optimizer = build_optimizer(small_model, cfg)
        wd = optimizer.param_groups[0]["weight_decay"]
        assert wd == cfg["training"]["weight_decay"]


# ---------------------------------------------------------------------------
# Tests — train.py: train_one_epoch
# ---------------------------------------------------------------------------

class TestTrainOneEpoch:
    def test_returns_metrics_dict(self, small_model, loss_fn, synthetic_loader):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        metrics = train_one_epoch(
            small_model, synthetic_loader, loss_fn, optimizer, torch.device("cpu")
        )
        assert isinstance(metrics, dict)
        for key in ("loss", "seg_loss", "anomaly_loss", "consistency_loss"):
            assert key in metrics, f"Missing metric: {key}"

    def test_metrics_are_floats(self, small_model, loss_fn, synthetic_loader):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        metrics = train_one_epoch(
            small_model, synthetic_loader, loss_fn, optimizer, torch.device("cpu")
        )
        for key, val in metrics.items():
            assert isinstance(val, float), f"{key} is not float"

    def test_loss_is_finite(self, small_model, loss_fn, synthetic_loader):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        metrics = train_one_epoch(
            small_model, synthetic_loader, loss_fn, optimizer, torch.device("cpu")
        )
        import math
        assert math.isfinite(metrics["loss"]), "Loss is not finite (NaN or inf)"

    def test_loss_after_two_epochs_finite(self, small_model, loss_fn, synthetic_loader):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        import math
        for _ in range(2):
            metrics = train_one_epoch(
                small_model, synthetic_loader, loss_fn, optimizer, torch.device("cpu")
            )
        assert math.isfinite(metrics["loss"])


# ---------------------------------------------------------------------------
# Tests — train.py: val_one_epoch
# ---------------------------------------------------------------------------

class TestValOneEpoch:
    def test_returns_metrics_dict(self, small_model, loss_fn, synthetic_loader):
        metrics = val_one_epoch(
            small_model, synthetic_loader, loss_fn, torch.device("cpu")
        )
        assert isinstance(metrics, dict)
        for key in ("loss", "seg_loss", "anomaly_loss", "consistency_loss"):
            assert key in metrics

    def test_no_gradient_accumulation(self, small_model, loss_fn, synthetic_loader):
        """Gradients should not be set after val_one_epoch."""
        # First zero all grads
        for p in small_model.parameters():
            p.grad = None

        val_one_epoch(
            small_model, synthetic_loader, loss_fn, torch.device("cpu")
        )

        for p in small_model.parameters():
            assert p.grad is None, "val_one_epoch accumulated gradients"


# ---------------------------------------------------------------------------
# Tests — train.py: save_checkpoint
# ---------------------------------------------------------------------------

class TestSaveCheckpoint:
    def test_creates_file(self, small_model, tmp_path):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        path = tmp_path / "test_ckpt.pt"
        save_checkpoint(small_model, optimizer, epoch=1, metrics={"loss": 0.5}, path=path)
        assert path.exists()

    def test_checkpoint_has_model_state_dict(self, small_model, tmp_path):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        path = tmp_path / "test_ckpt.pt"
        save_checkpoint(small_model, optimizer, epoch=1, metrics={"loss": 0.5}, path=path)
        ckpt = torch.load(path, map_location="cpu")
        assert "model_state_dict" in ckpt

    def test_checkpoint_has_optimizer_state(self, small_model, tmp_path):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        path = tmp_path / "test_ckpt.pt"
        save_checkpoint(small_model, optimizer, epoch=1, metrics={"loss": 0.5}, path=path)
        ckpt = torch.load(path, map_location="cpu")
        assert "optimizer_state_dict" in ckpt

    def test_checkpoint_has_epoch(self, small_model, tmp_path):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-4)
        path = tmp_path / "test_ckpt.pt"
        save_checkpoint(small_model, optimizer, epoch=7, metrics={"loss": 0.5}, path=path)
        ckpt = torch.load(path, map_location="cpu")
        assert ckpt["epoch"] == 7


# ---------------------------------------------------------------------------
# Tests — evaluate.py: compute_miou
# ---------------------------------------------------------------------------

class TestComputeMiou:
    def test_perfect_prediction(self):
        pred = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
        target = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
        result = compute_miou(pred, target, num_classes=3)
        assert result["miou"] == pytest.approx(1.0, abs=1e-5)

    def test_per_class_iou_all_ones_on_perfect(self):
        pred = torch.zeros(1, 2, 3, dtype=torch.long)
        target = torch.zeros(1, 2, 3, dtype=torch.long)
        result = compute_miou(pred, target, num_classes=1)
        assert result["per_class_iou"].shape == (1,)
        assert result["per_class_iou"][0] == pytest.approx(1.0, abs=1e-5)

    def test_zero_miou(self):
        pred = torch.zeros(1, 2, 3, dtype=torch.long)
        target = torch.ones(1, 2, 3, dtype=torch.long)
        result = compute_miou(pred, target, num_classes=2)
        assert result["miou"] == pytest.approx(0.0, abs=1e-5)

    def test_ignore_index_excluded(self):
        """Pixels with target == 255 must not affect IoU."""
        pred = torch.tensor([[[0, 0], [255, 1]]])
        target = torch.tensor([[[0, 255], [255, 1]]])
        result = compute_miou(pred, target, num_classes=2, ignore_index=255)
        # Only class 0 at (0,0) and class 1 at (1,1) are valid
        assert result["miou"] == pytest.approx(1.0, abs=1e-5)

    def test_per_class_iou_shape(self):
        pred = torch.randint(0, 5, (2, 8, 8))
        target = torch.randint(0, 5, (2, 8, 8))
        result = compute_miou(pred, target, num_classes=5)
        import numpy as np
        assert isinstance(result["per_class_iou"], np.ndarray)
        assert result["per_class_iou"].shape == (5,)


# ---------------------------------------------------------------------------
# Tests — evaluate.py: compute_false_negative_rate
# ---------------------------------------------------------------------------

class TestComputeFNR:
    def test_fnr_all_misclassified(self):
        """All GT pixels of class 1 predicted as class 0 → FNR == 1.0."""
        target = torch.ones(1, 4, 4, dtype=torch.long)
        pred = torch.zeros(1, 4, 4, dtype=torch.long)
        result = compute_false_negative_rate(pred, target, rare_class_ids=[1])
        assert result[1] == pytest.approx(1.0, abs=1e-5)

    def test_fnr_all_correct(self):
        """All GT pixels of class 1 correctly predicted → FNR == 0.0."""
        target = torch.ones(1, 4, 4, dtype=torch.long)
        pred = torch.ones(1, 4, 4, dtype=torch.long)
        result = compute_false_negative_rate(pred, target, rare_class_ids=[1])
        assert result[1] == pytest.approx(0.0, abs=1e-5)

    def test_fnr_returns_dict_with_class_keys(self):
        target = torch.randint(0, 3, (2, 8, 8))
        pred = torch.randint(0, 3, (2, 8, 8))
        result = compute_false_negative_rate(pred, target, rare_class_ids=[0, 1, 2])
        assert set(result.keys()) == {0, 1, 2}


# ---------------------------------------------------------------------------
# Tests — evaluate.py: compute_ece
# ---------------------------------------------------------------------------

class TestComputeEce:
    def test_output_has_required_keys(self):
        probs = torch.softmax(torch.randn(2, 4, 16, 16), dim=1)
        target = torch.randint(0, 4, (2, 16, 16))
        result = compute_ece(probs, target, n_bins=10)
        assert "mean_ece" in result
        assert "per_class_ece" in result

    def test_per_class_ece_shape(self):
        import numpy as np
        probs = torch.softmax(torch.randn(2, 4, 16, 16), dim=1)
        target = torch.randint(0, 4, (2, 16, 16))
        result = compute_ece(probs, target, n_bins=10)
        assert isinstance(result["per_class_ece"], np.ndarray)
        assert result["per_class_ece"].shape == (4,)

    def test_perfect_calibration_near_zero(self):
        """Perfectly calibrated: predicted prob equals accuracy in each bin → ECE ≈ 0."""
        # Create single-class scenario where confidence == accuracy
        num_pixels = 1000
        # All predictions assign prob 1.0 to the correct class
        probs = torch.zeros(1, 2, 1, num_pixels)
        probs[0, 0, 0, :] = 1.0  # class 0 has probability 1
        target = torch.zeros(1, 1, num_pixels, dtype=torch.long)  # all class 0
        result = compute_ece(probs, target, n_bins=10)
        assert result["mean_ece"] == pytest.approx(0.0, abs=0.05)

    def test_mean_ece_is_float(self):
        probs = torch.softmax(torch.randn(2, 3, 8, 8), dim=1)
        target = torch.randint(0, 3, (2, 8, 8))
        result = compute_ece(probs, target, n_bins=10)
        assert isinstance(result["mean_ece"], float)


# ---------------------------------------------------------------------------
# Tests — evaluate.py: compute_redundancy_score
# ---------------------------------------------------------------------------

class TestComputeRedundancyScore:
    def test_returns_float_in_range(self):
        model = FusionSentinelModel(num_classes=NUM_CLASSES)
        model.eval()
        fused = torch.randn(4, 6, IMG_H, IMG_W)
        masks = torch.randint(0, NUM_CLASSES, (4, IMG_H, IMG_W))
        loader = DataLoader(TensorDataset(fused, masks), batch_size=2)
        score = compute_redundancy_score(model, loader, torch.device("cpu"))
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
