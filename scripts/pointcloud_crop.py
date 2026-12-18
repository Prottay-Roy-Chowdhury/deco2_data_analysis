"""Upright rotated crop boxes for point clouds."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from pointcloud_geometry import unit_vector


def box_rotation(up, yaw=0.0):
    z = unit_vector(up)
    seed = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x = unit_vector(seed - (seed @ z) * z)
    y = np.cross(z, x)
    a = np.deg2rad(yaw)
    return np.column_stack((np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y, z))


def crop_box(center, size, yaw, up):
    center, size = np.asarray(center, dtype=float), np.asarray(size, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Crop center must contain three finite coordinates")
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Crop size must contain three positive, finite dimensions")
    if not np.isfinite(yaw):
        raise ValueError("Crop angle must be finite")
    return o3d.geometry.OrientedBoundingBox(center, box_rotation(up, yaw), size)


def fit_crop_box(points, up):
    """Make an initial box using the dominant horizontal direction and trimmed bounds."""
    basis = box_rotation(up)
    local = np.asarray(points) @ basis
    local = local[np.isfinite(local).all(axis=1)]
    if not len(local):
        raise ValueError("The target has no finite points")
    angle = 0.0
    if len(local) > 2:
        lo, hi = np.quantile(local[:, :2], (0.02, 0.98), axis=0)
        middle = local[((local[:, :2] >= lo) & (local[:, :2] <= hi)).all(axis=1), :2]
        if len(middle) > 2:
            centered = middle - middle.mean(axis=0)
            values, axes = np.linalg.eigh(centered.T @ centered)
            if values[1] > 1e-12 and values[1] > 1.05 * values[0]:
                axis = axes[:, 1]
                angle = (np.rad2deg(np.arctan2(axis[1], axis[0])) + 90) % 180 - 90
    rotation = box_rotation(up, angle)
    lo, hi = np.quantile(local @ (basis.T @ rotation), (0.01, 0.99), axis=0)
    return rotation @ ((lo + hi) / 2), np.maximum((hi - lo) * 1.04, 1e-4), float(angle)


def crop_payload(center, size, yaw, up):
    box = crop_box(center, size, yaw, up)
    return {
        "center": np.asarray(box.center, dtype=float).tolist(),
        "size": np.asarray(size, dtype=float).tolist(),
        "yaw": float(yaw),
        "up": unit_vector(up).tolist(),
    }


def save_crop(path, center, size, yaw, up):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(crop_payload(center, size, yaw, up), indent=2), encoding="utf-8")
    return path


def load_crop(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return crop_box(payload["center"], payload["size"], payload["yaw"], payload["up"])
