"""FusionSentinel evaluation suite with safety-aware metrics."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_miou(
    pred: torch.Tensor,    # (B, H, W) int64 predicted class labels
    target: torch.Tensor,  # (B, H, W) int64 ground truth
    num_classes: int,
    ignore_index: int = 255,
) -> dict[str, float | np.ndarray]:
    """Return {'miou': float, 'per_class_iou': np.ndarray (num_classes,)}."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)

    # Mask out ignore_index
    valid = target != ignore_index
    pred = pred[valid]
    target = target[valid]

    iou_per_class = np.zeros(num_classes, dtype=np.float64)

    for cls in range(num_classes):
        pred_cls = pred == cls
        target_cls = target == cls

        intersection = (pred_cls & target_cls).sum().item()
        union = (pred_cls | target_cls).sum().item()

        if union == 0:
            iou_per_class[cls] = float("nan")
        else:
            iou_per_class[cls] = intersection / union

    valid_iou = iou_per_class[~np.isnan(iou_per_class)]
    miou = float(valid_iou.mean()) if len(valid_iou) > 0 else 0.0

    return {"miou": miou, "per_class_iou": iou_per_class}


def compute_false_negative_rate(
    pred: torch.Tensor,          # (B, H, W) int64
    target: torch.Tensor,        # (B, H, W) int64
    rare_class_ids: list[int],
) -> dict[int, float]:
    """Return {class_id: fnr} for each class in rare_class_ids."""
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)

    result = {}
    for cls in rare_class_ids:
        gt_positive = target_flat == cls
        n_positive = gt_positive.sum().item()
        if n_positive == 0:
            result[cls] = 0.0
        else:
            false_negatives = (gt_positive & (pred_flat != cls)).sum().item()
            result[cls] = false_negatives / n_positive
    return result


def compute_ece(
    probs: torch.Tensor,   # (B, num_classes, H, W) softmax probabilities
    target: torch.Tensor,  # (B, H, W) int64 ground truth
    n_bins: int = 15,
) -> dict[str, float | np.ndarray]:
    """Return {'mean_ece': float, 'per_class_ece': np.ndarray (num_classes,)}."""
    B, num_classes, H, W = probs.shape

    per_class_ece = np.zeros(num_classes, dtype=np.float64)

    for cls in range(num_classes):
        # Confidence for this class: (B, H, W)
        confidence = probs[:, cls, :, :].reshape(-1).cpu().numpy()
        correct = (target.reshape(-1) == cls).cpu().numpy().astype(float)

        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        total_samples = len(confidence)

        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            in_bin = (confidence >= lo) & (confidence < hi)
            n_in_bin = in_bin.sum()
            if n_in_bin == 0:
                continue
            avg_confidence = confidence[in_bin].mean()
            avg_accuracy = correct[in_bin].mean()
            ece += (n_in_bin / total_samples) * abs(avg_confidence - avg_accuracy)

        per_class_ece[cls] = ece

    mean_ece = float(per_class_ece.mean())
    return {"mean_ece": mean_ece, "per_class_ece": per_class_ece}


def compute_redundancy_score(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    suppression_factor: float = 0.1,
    anomaly_threshold: float = 0.5,
) -> float:
    """Return fraction of frames where anomaly_map.mean() > anomaly_threshold under suppressed seg."""
    model.eval()
    fired = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            fused, _ = batch
            fused = fused.to(device)

            # Get output with suppressed segmentation logits
            # We hook into the forward pass by temporarily scaling seg head outputs
            output = model(fused)

            # Suppress seg logits by scaling down (apply suppression_factor to seg head output scale)
            # Re-run inference with scaled input to suppress seg confidence
            suppressed_input = fused * suppression_factor
            output_suppressed = model(suppressed_input)

            # Check if anomaly map fires for each frame
            B = fused.shape[0]
            for b in range(B):
                anomaly_mean = output_suppressed.anomaly_map[b].mean().item()
                if anomaly_mean > anomaly_threshold:
                    fired += 1
                total += 1

    return fired / total if total > 0 else 0.0


def evaluate_checkpoint(
    checkpoint_path: str,
    config_path: str,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load checkpoint, run full evaluation, return metrics dict."""
    from fusionsentinel.model import FusionSentinelModel
    from fusionsentinel.dataset import FusionDataset
    from fusionsentinel.train import load_config

    cfg = load_config(config_path)
    dev = torch.device(device)

    model_cfg = cfg["model"]
    model = FusionSentinelModel(
        num_classes=model_cfg["num_classes"],
        backbone_width=model_cfg["backbone_width"],
        anomaly_head_channels=model_cfg["anomaly_head_channels"],
    ).to(dev)

    checkpoint = torch.load(checkpoint_path, map_location=dev)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data_cfg = cfg["data"]
    image_size = tuple(data_cfg["image_size"])
    val_dataset = FusionDataset(data_cfg["val_dir"], image_size=image_size)
    val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False)

    num_classes = model_cfg["num_classes"]
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for fused, seg_mask in val_loader:
            fused = fused.to(dev)
            seg_mask = seg_mask.to(dev)
            output = model(fused)
            probs = torch.softmax(output.seg_logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(seg_mask.cpu())
            all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_probs = torch.cat(all_probs, dim=0)

    miou_result = compute_miou(all_preds, all_targets, num_classes)
    fnr = compute_false_negative_rate(all_preds, all_targets, list(range(num_classes)))
    ece_result = compute_ece(all_probs, all_targets)
    redundancy = compute_redundancy_score(model, val_loader, dev)

    return {
        "miou": miou_result["miou"],
        "per_class_iou": miou_result["per_class_iou"],
        "fnr_per_class": fnr,
        "mean_ece": ece_result["mean_ece"],
        "per_class_ece": ece_result["per_class_ece"],
        "redundancy_score": redundancy,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Parses --checkpoint and --config."""
    parser = argparse.ArgumentParser(description="Evaluate FusionSentinel checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args(argv)

    metrics = evaluate_checkpoint(args.checkpoint, args.config, device=args.device)
    print("Evaluation Results:")
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
