"""Independent geometry-based building element proposals."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class UpDirection:
    vector: tuple[float, float, float]
    source: str


def unit_vector(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-10:
        raise ValueError("Up direction must be a finite, nonzero XYZ vector")
    return vector / np.linalg.norm(vector)


def manual_up(vector):
    return UpDirection(tuple(unit_vector(vector)), "manually confirmed cloud up")


def calibrated_up(config_path):
    """Derive cloud up from a stationary accelerometer interval and a known rotation."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    columns = [config["time_column"], *config["accel_columns"]]
    if len(columns) != 4 or len(set(columns)) != 4 or any(
        type(i) is not int or i < 0 for i in columns
    ):
        raise ValueError("Specify four distinct, nonnegative time and XYZ acceleration columns")
    start, stop = config["stationary_interval"]
    if not np.isfinite([start, stop]).all() or start >= stop:
        raise ValueError("Stationary interval must have a finite start and later end")
    rotation = np.asarray(config["sensor_to_cloud_rotation"], dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
    ):
        raise ValueError("sensor_to_cloud_rotation must be a proper 3×3 rotation")
    sign = config.get("acceleration_to_up_sign", 1)
    if sign not in (-1, 1):
        raise ValueError("acceleration_to_up_sign must be +1 or -1")
    log_path = config_path.parent / config["log"]
    data = np.loadtxt(log_path, usecols=columns, ndmin=2, delimiter=config.get("delimiter"))
    acc = data[(data[:, 0] >= start) & (data[:, 0] <= stop), 1:]
    if len(acc) < 5 or not np.isfinite(acc).all():
        raise ValueError("Stationary interval needs at least five finite accelerometer samples")
    mean = np.mean(acc, axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-10 or np.sqrt(np.mean(np.sum((acc - mean) ** 2, axis=1))) > 0.1 * norm:
        raise ValueError("Accelerometer readings are too variable or near zero in that interval")
    return UpDirection(
        tuple(unit_vector(sign * (rotation @ mean))),
        f"calibrated IMU: {config_path.resolve()} [{start}, {stop}]",
    )


@dataclass(frozen=True)
class GeometrySettings:
    voxel: float = 0.06
    plane_distance: float = 0.035
    cluster_eps: float = 0.18
    min_points: int = 50
    max_planes: int = 24

    def __post_init__(self):
        if not np.isfinite([self.voxel, self.plane_distance, self.cluster_eps]).all() or (
            self.voxel <= 0 or self.plane_distance <= 0 or self.cluster_eps <= 0
        ):
            raise ValueError("Geometry voxel size, plane distance and cluster radius must be positive")
        if self.min_points < 6 or self.max_planes < 1:
            raise ValueError("Geometry requires at least six points per patch and one plane")


@dataclass
class StructuralPatch:
    label: str
    cloud: o3d.geometry.PointCloud


def cluster_indices(cloud, eps, min_neighbors, min_size=None):
    """Return one index array per connected cluster and all remaining indices."""
    if not np.isfinite(eps) or eps <= 0 or min_neighbors < 2:
        raise ValueError("Clustering requires positive radius and at least two neighbors")
    if not cloud.has_points():
        return [], np.empty(0, dtype=int)
    points = np.asarray(cloud.points)
    if len(points) > 4000:
        # Open3D eagerly stores every neighbor. Reject settings that would
        # allocate a very large neighborhood graph before starting DBSCAN.
        probes = points[np.linspace(0, len(points) - 1, 512, dtype=int)]
        counts = cKDTree(points).query_ball_point(probes, eps, return_length=True)
        if np.mean(counts) * len(points) > 40_000_000:
            raise ValueError("Clustering radius is too large for this density; reduce it or downsample first")
    labels = np.asarray(cloud.cluster_dbscan(eps, min_neighbors, print_progress=False))
    order = np.argsort(labels, kind="stable")
    values, offsets = np.unique(labels[order], return_index=True)
    groups, rest = [], []
    for label, ids in zip(values, np.split(order, offsets[1:])):
        (groups if label >= 0 and len(ids) >= (min_size or min_neighbors) else rest).append(ids)
    return groups, np.concatenate(rest) if rest else np.empty(0, dtype=int)


def principal_axes(points):
    centered = points - points.mean(axis=0)
    # Eigendecomposition of a 3×3 scatter matrix avoids allocating an N×3 SVD.
    _, basis = np.linalg.eigh(centered.T @ centered)
    axes = basis[:, ::-1]
    widths = np.diff(np.quantile(centered @ axes, [0.02, 0.98], axis=0), axis=0)[0]
    return axes, widths


def horizontal_axes(up):
    axis = np.eye(3)[np.argmin(np.abs(up))]
    axis = unit_vector(np.cross(up, axis))
    return np.column_stack((axis, np.cross(up, axis)))


def beam_candidate(points, axes, widths, up, xy, overhead, settings):
    length = widths[0]
    if overhead is None or (
        length < max(7 * settings.voxel, 3 * settings.cluster_eps)
        or length < 4 * max(widths[1:])
        or abs(axes[:, 0] @ up) > np.sin(np.deg2rad(20))
    ):
        return False
    # Probe the entire member, not only its center; it should be below nearby
    # ceiling support along most of its length.
    along = np.argsort(points @ axes[:, 0])
    probes = points[along[np.linspace(0, len(points) - 1, min(len(points), 64), dtype=int)]]
    tree, heights = overhead
    distances, neighbors = tree.query(probes @ xy)
    below = heights[neighbors] - probes @ up
    return np.mean(
        (distances <= settings.cluster_eps)
        & (below > settings.plane_distance)
        & (below < min(length / 2, 5 * settings.cluster_eps))
    ) >= 0.7


def segment_structure(cloud, up_direction, settings=GeometrySettings()):
    """Generate non-overlapping proposals from a geometry-only analysis cloud."""
    up = unit_vector(up_direction.vector)
    sample = cloud.voxel_down_sample(settings.voxel)
    points = np.asarray(sample.points)
    if len(points) < settings.min_points:
        return [StructuralPatch("unclassified", sample)] if len(points) else []
    xy = horizontal_axes(up)
    low, high = np.quantile(points @ up, [0.02, 0.98])
    elevation_tolerance = max(3 * settings.plane_distance, 0.18 * (high - low))
    tilt = np.deg2rad(18)
    remaining = np.arange(len(points))
    patches = []
    residual = []
    for _ in range(settings.max_planes):
        if len(remaining) < settings.min_points:
            break
        region = sample.select_by_index(remaining)
        _, inliers = region.segment_plane(
            distance_threshold=settings.plane_distance, ransac_n=3, num_iterations=400,
        )
        if len(inliers) < settings.min_points:
            break
        plane_ids = np.sort(remaining[inliers])
        keep = np.ones(len(remaining), dtype=bool)
        keep[inliers] = False
        remaining = remaining[keep]
        groups, noise = cluster_indices(
            sample.select_by_index(plane_ids), settings.cluster_eps, 4, settings.min_points
        )
        residual.append(plane_ids[noise])
        for group in groups:
            ids = plane_ids[group]
            pts = points[ids]
            axes, widths = principal_axes(pts)
            alignment = abs(axes[:, 2] @ up)
            label = "unclassified"
            if widths[1] >= max(2.5 * settings.cluster_eps, 5 * settings.voxel):
                if alignment >= np.cos(tilt) and high - low > 2 * elevation_tolerance:
                    elevate = np.median(pts @ up)
                    if elevate <= low + elevation_tolerance:
                        label = "floor"
                    elif elevate >= high - elevation_tolerance:
                        label = "ceiling"
                elif alignment <= np.sin(tilt):
                    label = "wall"
            patches.append((label, ids, axes, widths))

    ceiling_ids = [ids for label, ids, _, _ in patches if label == "ceiling"]
    overhead = None
    if ceiling_ids:
        ceiling = points[np.concatenate(ceiling_ids)]
        overhead = cKDTree(ceiling @ xy), ceiling @ up
    residual_ids = np.sort(np.concatenate([remaining, *residual]))
    if len(residual_ids) >= settings.min_points:
        groups, noise = cluster_indices(
            sample.select_by_index(residual_ids), settings.cluster_eps, 4, settings.min_points
        )
        for group in groups:
            ids = residual_ids[group]
            axes, widths = principal_axes(points[ids])
            patches.append(("unclassified", ids, axes, widths))
        residual_ids = residual_ids[noise]
    results = []
    for label, ids, axes, widths in patches:
        if label == "unclassified" and beam_candidate(points[ids], axes, widths, up, xy, overhead, settings):
            label = "beam candidate"
        results.append(StructuralPatch(label, sample.select_by_index(ids)))
    if len(residual_ids):
        results.append(StructuralPatch("unclassified", sample.select_by_index(residual_ids)))
    return results
