"""FusionSentinel loss functions.

Implements:
- compute_surface_normals: finite-difference surface normals from a depth map
- CrossModalConsistencyLoss: penalises misalignment between predicted and LiDAR normals
- FusionLoss: combined segmentation CE + anomaly BCE + consistency loss
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Surface normal helper
# ---------------------------------------------------------------------------

def compute_surface_normals(depth_map: torch.Tensor) -> torch.Tensor:
    """Compute surface normals from a depth map using central finite differences.

    Args:
        depth_map: (B, 1, H, W) depth values

    Returns:
        normals: (B, 3, H, W) unit normal vectors
    """
    # Pad using replicate mode so edge gradients are accurate
    padx = F.pad(depth_map, (1, 1, 0, 0), mode="replicate")   # (B, 1, H, W+2)
    pady = F.pad(depth_map, (0, 0, 1, 1), mode="replicate")   # (B, 1, H+2, W)

    # Central differences: (right - left) / 2  and  (bottom - top) / 2
    dzdx = (padx[:, :, :, 2:] - padx[:, :, :, :-2]) * 0.5   # (B, 1, H, W)
    dzdy = (pady[:, :, 2:, :] - pady[:, :, :-2, :]) * 0.5   # (B, 1, H, W)

    # Surface normal: n = (-dzdx, -dzdy, 1), then normalise to unit length
    nx = -dzdx
    ny = -dzdy
    nz = torch.ones_like(depth_map)

    normals = torch.cat([nx, ny, nz], dim=1)                          # (B, 3, H, W)
    norm = normals.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
    return normals / norm


# ---------------------------------------------------------------------------
# CrossModalConsistencyLoss
# ---------------------------------------------------------------------------

class CrossModalConsistencyLoss(nn.Module):
    """Penalises angular disagreement between depth-predicted and LiDAR surface normals.

    The loss is 1 − cosine_similarity, weighted by segmentation confidence so that
    uncertain regions contribute less to the penalty.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        pred_depth: torch.Tensor,       # (B, 1, H, W) depth predicted from seg head
        lidar_depth: torch.Tensor,      # (B, 1, H, W) LiDAR depth channel from input
        seg_confidence: torch.Tensor,   # (B, H, W) max softmax probability
    ) -> torch.Tensor:
        """Return scalar consistency loss tensor."""
        pred_normals = compute_surface_normals(pred_depth)    # (B, 3, H, W)
        lidar_normals = compute_surface_normals(lidar_depth)  # (B, 3, H, W)

        # Cosine similarity at each spatial location
        cos_sim = (pred_normals * lidar_normals).sum(dim=1)   # (B, H, W)

        # Angular disagreement, weighted by segmentation confidence
        loss_map = (1.0 - cos_sim) * seg_confidence
        return loss_map.mean()


# ---------------------------------------------------------------------------
# FusionLoss
# ---------------------------------------------------------------------------

class FusionLoss(nn.Module):
    """Aggregate loss combining segmentation CE, anomaly BCE, and consistency.

    total = seg + anomaly + lambda_consistency * consistency
    """

    def __init__(
        self,
        num_classes: int,
        lambda_consistency: float = 0.5,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.lambda_consistency = lambda_consistency
        self.ignore_index = ignore_index
        self.consistency_loss_fn = CrossModalConsistencyLoss()

    def forward(
        self,
        seg_logits: torch.Tensor,           # (B, num_classes, H, W)
        anomaly_map: torch.Tensor,           # (B, 1, H, W)
        seg_targets: torch.Tensor,           # (B, H, W) int64 class labels
        anomaly_targets: torch.Tensor,       # (B, H, W) binary anomaly ground truth
        lidar_depth: torch.Tensor,           # (B, 1, H, W) raw LiDAR depth channel
    ) -> dict[str, torch.Tensor]:
        """Return dict with keys: total, seg, anomaly, consistency."""

        # --- Segmentation cross-entropy (ignore_index respected) ---
        seg_loss = F.cross_entropy(
            seg_logits,
            seg_targets,
            ignore_index=self.ignore_index,
            reduction="mean",
        )
        # Replace NaN (all pixels ignored) with zero
        if torch.isnan(seg_loss):
            seg_loss = seg_logits.new_zeros(())

        # --- Anomaly binary cross-entropy ---
        anomaly_loss = F.binary_cross_entropy(
            anomaly_map.squeeze(1),  # (B, H, W)
            anomaly_targets,
            reduction="mean",
        )

        # --- Cross-modal consistency ---
        # Use the softmax probability of the first class as a scalar depth proxy,
        # since seg_logits do not have an explicit depth channel in the architecture.
        softmax_probs = F.softmax(seg_logits, dim=1)
        seg_confidence = softmax_probs.max(dim=1).values         # (B, H, W)
        pred_depth = softmax_probs[:, :1, :, :]                  # (B, 1, H, W)

        consistency = self.consistency_loss_fn(pred_depth, lidar_depth, seg_confidence)

        total = seg_loss + anomaly_loss + self.lambda_consistency * consistency

        return {
            "total": total,
            "seg": seg_loss,
            "anomaly": anomaly_loss,
            "consistency": consistency,
        }
