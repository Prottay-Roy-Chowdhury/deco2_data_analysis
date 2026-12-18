"""Time Fast and Detailed on dense surfaces and optional Irish Demo elements."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pointcloud_report import AREA_MODES, AreaSettings, estimate_area


def grid(width, height):
    a, b = np.meshgrid(np.linspace(0, width, 400), np.linspace(0, height, 400))
    return a.ravel(), b.ravel()


def cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.column_stack(points)))


def time_modes(name, points, edge, expected=None, modes=AREA_MODES):
    print(f"{name}: {len(points.points):,} input points; max edge {edge:g}", flush=True)
    if expected is not None:
        print(f"  analytical area: {expected:.6g}", flush=True)
    areas = []
    for mode in modes:
        start = perf_counter()
        result = estimate_area(points, AreaSettings(edge, mode=mode))
        elapsed = perf_counter() - start
        print(f"  {mode}: {elapsed:.3f}s | {result.sample_points} reconstruction samples | "
              f"area {result.area} | {result.estimator} | {result.detail}", flush=True)
        areas.append(result.area)
    if len(areas) == 2 and all(area is not None for area in areas):
        print(f"  Fast vs Detailed: {(areas[0] / areas[1] - 1):+.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--element", action="append", default=[], help="Fusion instance name; repeatable")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--fast-only", action="store_true")
    parser.add_argument("--edge", type=float, default=0.18)
    args = parser.parse_args()
    if args.element and not args.fusion:
        parser.error("--element requires --fusion")
    modes = AREA_MODES[:1] if args.fast_only else AREA_MODES
    if not args.skip_synthetic:
        x, y = grid(12, 12)
        time_modes("Dense plane", cloud([x, y, np.zeros_like(x)]), args.edge, 144, modes)
        angle, z = grid(2, 7)
        time_modes("Open cylindrical patch", cloud([3 * np.cos(angle), 3 * np.sin(angle), z]),
                   args.edge, 42, modes)
    if args.fusion:
        manifest = json.loads(args.fusion.read_text(encoding="utf-8-sig"))
        elements = {entry["name"]: entry for entry in manifest["objects"] if entry.get("pcd_path")}
        names = args.element or [max(elements, key=lambda name: elements[name]["unique_points"])]
        for name in names:
            if name not in elements:
                parser.error(f"No saved point cloud for {name}")
            points = o3d.io.read_point_cloud(str(args.fusion.parent / elements[name]["pcd_path"]))
            if not points.has_points():
                parser.error(f"No points loaded for {name}")
            time_modes(name, points, args.edge, modes=modes)


if __name__ == "__main__":
    main()
