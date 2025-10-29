"""Early fusion encoder: LiDAR projection and 6-channel tensor assembly."""

import numpy as np
import torch


def voxelize_pointcloud(
    points: np.ndarray,      # (N, 4): x, y, z, intensity
    voxel_size: float = 0.1, # metres per voxel
) -> np.ndarray:
    """Return (M, 4) array of voxel-averaged points."""
    if points.shape[0] == 0:
        return points

    # Compute voxel indices for each point
    coords = np.floor(points[:, :3] / voxel_size).astype(np.int64)

    # Create a unique key per voxel using a dict
    voxel_dict: dict = {}
    for i, key in enumerate(map(tuple, coords)):
        if key not in voxel_dict:
            voxel_dict[key] = []
        voxel_dict[key].append(i)

    # Average points within each voxel
    averaged = np.empty((len(voxel_dict), 4), dtype=np.float32)
    for j, indices in enumerate(voxel_dict.values()):
        averaged[j] = points[indices].mean(axis=0)

    return averaged


def project_lidar_to_image(
    points: np.ndarray,          # (N, 4): x, y, z, intensity (camera frame)
    intrinsics: np.ndarray,      # (3, 3) camera intrinsic matrix
    image_size: tuple,           # (H, W)
) -> np.ndarray:
    """Return (3, H, W) float32 array: [depth, intensity, height_above_ground]."""
    H, W = image_size
    lidar_map = np.zeros((3, H, W), dtype=np.float32)

    if points.shape[0] == 0:
        return lidar_map

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    intensity = points[:, 3]

    # Only project points in front of camera (positive z)
    valid = z > 0
    if not np.any(valid):
        return lidar_map

    x = x[valid]
    y = y[valid]
    z = z[valid]
    intensity = intensity[valid]

    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    u = (fx * x / z + cx).astype(np.int32)
    v = (fy * y / z + cy).astype(np.int32)

    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u = u[in_bounds]
    v = v[in_bounds]
    depth = z[in_bounds]
    inten = intensity[in_bounds]
    height = y[in_bounds]  # height above ground (using y in camera frame)

    # Handle occlusion: keep closest point per pixel
    for i in range(len(u)):
        existing_depth = lidar_map[0, v[i], u[i]]
        if existing_depth == 0.0 or depth[i] < existing_depth:
            lidar_map[0, v[i], u[i]] = depth[i]
            lidar_map[1, v[i], u[i]] = inten[i]
            lidar_map[2, v[i], u[i]] = height[i]

    return lidar_map


def build_fusion_tensor(
    rgb_image: np.ndarray,   # (H, W, 3) uint8 or float32
    lidar_map: np.ndarray,   # (3, H, W) float32
) -> torch.Tensor:
    """Return (6, H, W) float32 tensor normalised to [0, 1]."""
    # Normalize RGB to [0, 1]
    rgb = rgb_image.astype(np.float32)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    # Convert RGB from (H, W, 3) to (3, H, W)
    rgb_chw = np.transpose(rgb, (2, 0, 1))

    # Normalize each LiDAR channel independently to [0, 1]
    lidar_norm = lidar_map.copy().astype(np.float32)
    for c in range(3):
        channel = lidar_norm[c]
        cmin = channel.min()
        cmax = channel.max()
        if cmax > cmin:
            lidar_norm[c] = (channel - cmin) / (cmax - cmin)
        else:
            lidar_norm[c] = 0.0

    # Concatenate along channel axis: (6, H, W)
    fused = np.concatenate([rgb_chw, lidar_norm], axis=0)

    tensor = torch.from_numpy(fused).float()
    return tensor
