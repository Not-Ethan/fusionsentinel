"""FusionSentinel training loop with W&B integration and checkpointing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config and return as nested dict."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_optimizer(
    model: nn.Module,
    cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Return AdamW optimizer from config learning_rate and weight_decay."""
    lr = cfg["training"]["learning_rate"]
    wd = cfg["training"]["weight_decay"]
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run one training epoch. Return dict with 'loss', 'seg_loss', 'anomaly_loss', 'consistency_loss'."""
    model.train()
    total = seg_total = anomaly_total = consistency_total = 0.0
    n = 0

    for fused, seg_mask in loader:
        fused = fused.to(device)        # (B, 6, H, W)
        seg_mask = seg_mask.to(device)  # (B, H, W) int64

        B, _, H, W = fused.shape
        anomaly_targets = torch.zeros(B, H, W, device=device)
        lidar_depth = fused[:, 3:4, :, :]  # use depth channel from fused input

        optimizer.zero_grad()
        output = model(fused)
        losses = loss_fn(
            seg_logits=output.seg_logits,
            anomaly_map=output.anomaly_map,
            seg_targets=seg_mask,
            anomaly_targets=anomaly_targets,
            lidar_depth=lidar_depth,
        )
        losses["total"].backward()
        optimizer.step()

        total += losses["total"].item()
        seg_total += losses["seg"].item()
        anomaly_total += losses["anomaly"].item()
        consistency_total += losses["consistency"].item()
        n += 1

    denom = max(n, 1)
    return {
        "loss": total / denom,
        "seg_loss": seg_total / denom,
        "anomaly_loss": anomaly_total / denom,
        "consistency_loss": consistency_total / denom,
    }


def val_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run one validation epoch. Return same metric dict as train_one_epoch."""
    model.eval()
    total = seg_total = anomaly_total = consistency_total = 0.0
    n = 0

    with torch.no_grad():
        for fused, seg_mask in loader:
            fused = fused.to(device)
            seg_mask = seg_mask.to(device)

            B, _, H, W = fused.shape
            anomaly_targets = torch.zeros(B, H, W, device=device)
            lidar_depth = fused[:, 3:4, :, :]

            output = model(fused)
            losses = loss_fn(
                seg_logits=output.seg_logits,
                anomaly_map=output.anomaly_map,
                seg_targets=seg_mask,
                anomaly_targets=anomaly_targets,
                lidar_depth=lidar_depth,
            )

            total += losses["total"].item()
            seg_total += losses["seg"].item()
            anomaly_total += losses["anomaly"].item()
            consistency_total += losses["consistency"].item()
            n += 1

    denom = max(n, 1)
    return {
        "loss": total / denom,
        "seg_loss": seg_total / denom,
        "anomaly_loss": anomaly_total / denom,
        "consistency_loss": consistency_total / denom,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str | Path,
) -> None:
    """Serialize model state dict + optimizer state + metadata to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Parses --config, runs full training loop."""
    parser = argparse.ArgumentParser(description="Train FusionSentinel")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)

    # Lazy imports to keep startup fast
    from fusionsentinel.model import FusionSentinelModel
    from fusionsentinel.loss import FusionLoss
    from fusionsentinel.dataset import FusionDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg["model"]
    model = FusionSentinelModel(
        num_classes=model_cfg["num_classes"],
        backbone_width=model_cfg["backbone_width"],
        anomaly_head_channels=model_cfg["anomaly_head_channels"],
    ).to(device)

    loss_fn = FusionLoss(
        num_classes=model_cfg["num_classes"],
        lambda_consistency=cfg["training"]["consistency_loss_weight"],
    )

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"]
    )

    data_cfg = cfg["data"]
    image_size = tuple(data_cfg["image_size"])
    train_dataset = FusionDataset(data_cfg["train_dir"], image_size=image_size)
    val_dataset = FusionDataset(data_cfg["val_dir"], image_size=image_size)

    batch_size = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    use_wandb = cfg.get("logging", {}).get("use_wandb", False)
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg["logging"].get("project_name", "fusionsentinel"),
            name=cfg["logging"].get("run_name"),
            config=cfg,
        )

    checkpoint_dir = Path(cfg["training"]["checkpoint_dir"])
    best_val_loss = float("inf")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_metrics = val_one_epoch(model, val_loader, loss_fn, device)
        scheduler.step()

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f}"
        )

        if use_wandb:
            import wandb
            wandb.log({"epoch": epoch, **{f"train/{k}": v for k, v in train_metrics.items()},
                       **{f"val/{k}": v for k, v in val_metrics.items()}})

        save_checkpoint(model, optimizer, epoch, val_metrics, checkpoint_dir / "last.pt")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(model, optimizer, epoch, val_metrics, checkpoint_dir / "best.pt")

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
