"""Initialize Gaussian splats from a colored point cloud and preview them locally."""

import argparse
import json
import shutil
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pointcloud_crop import fit_crop_box, load_crop, save_crop
from pointcloud_trajectory import sample_map_cloud


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "PCD" / "all_raw_points.pcd"
DOWNSAMPLED = ROOT / "data" / "PCD" / "all_downsampled_points.pcd"
OUTPUT = ROOT / "outputs" / "irish_demo" / "splats"
DOWNSAMPLED_OUTPUT = ROOT / "outputs" / "irish_demo" / "splats_downsampled"
CROP = ROOT / "outputs" / "irish_demo" / "crop.json"
VIEWER = Path(__file__).resolve().parent / "splat_viewer"
SH_C0 = 0.28209479177387814
TARGET_COUNT = 350_000
OPACITY = 0.85
THIN_RATIO = 0.18
SPLAT_FIELDS = (
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)
VIEWER_FILES = ("index.html", "index.css", "index.js", "gsaf-decoder.wasm", "zstd-decoder.wasm", "LICENSE")


def load_colored_cloud(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {path}")
    cloud = o3d.io.read_point_cloud(str(path), remove_nan_points=True, remove_infinite_points=True)
    points = np.asarray(cloud.points)
    if not len(points):
        raise ValueError(f"No finite points in {path}")
    if not cloud.has_colors():
        raise ValueError(f"Gaussian preview needs RGB colors: {path}")
    colors = np.asarray(cloud.colors)
    keep = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    if not keep.any():
        raise ValueError(f"No finite RGB points in {path}")
    if not keep.all():
        cloud = cloud.select_by_index(np.flatnonzero(keep))
    return cloud


def downsample_for_view(cloud, target=TARGET_COUNT):
    count = len(cloud.points)
    if count <= target:
        return cloud, 0.0
    points = np.asarray(cloud.points)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Cloud extent is too small to downsample")
    low, high = extent * 1e-6, extent
    chosen, voxel = None, high
    for _ in range(18):
        mid = 0.5 * (low + high)
        sample = cloud.voxel_down_sample(mid)
        if len(sample.points) > target:
            low = mid
        else:
            chosen, voxel = sample, mid
            high = mid
    if chosen is None or not chosen.has_points():
        chosen, voxel = cloud.voxel_down_sample(high), high
    if not chosen.has_points():
        raise ValueError("Downsampling removed every point")
    return chosen, float(voxel)


def neighbor_spacing(points):
    if len(points) < 2:
        raise ValueError("Need at least two points to estimate Gaussian size")
    distances, _ = cKDTree(points).query(points, k=min(4, len(points)))
    spacing = np.median(np.atleast_2d(distances)[:, 1:], axis=1)
    positive = spacing[spacing > 0]
    floor = float(np.median(positive)) * 0.25 if len(positive) else 1e-4
    return np.maximum(spacing, floor)


def estimate_normals(cloud, spacing):
    radius = float(np.median(spacing) * 3.5)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(radius, 1e-6), max_nn=30))
    try:
        cloud.orient_normals_consistent_tangent_plane(min(30, max(1, len(cloud.points) - 1)))
    except RuntimeError:
        pass
    normals = np.asarray(cloud.normals, dtype=float)
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(normals).all(axis=1) & (lengths > 1e-8)
    normals[valid] /= lengths[valid, None]
    normals[~valid] = (0.0, 0.0, 1.0)
    return normals


def rotations_from_normals(normals):
    """Return wxyz quaternions whose local Z axis follows each surface normal."""
    z = normals
    seed = np.where(np.abs(z[:, 0:1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    x = seed - np.sum(seed * z, axis=1, keepdims=True) * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    matrices = np.stack((x, y, z), axis=2)
    quat_xyzw = Rotation.from_matrix(matrices).as_quat()
    return np.column_stack((quat_xyzw[:, 3], quat_xyzw[:, :3]))


def gaussians_from_cloud(cloud):
    points = np.asarray(cloud.points, dtype=float)
    colors = np.clip(np.asarray(cloud.colors, dtype=float), 0.0, 1.0)
    spacing = neighbor_spacing(points)
    # A few distant neighbors would otherwise become scene-sized fog.
    spacing = np.minimum(spacing, float(np.median(spacing)) * 4.0)
    normals = estimate_normals(cloud, spacing)
    scales = np.column_stack((spacing, spacing, spacing * THIN_RATIO))
    return {
        "points": points,
        "normals": normals,
        "colors": colors,
        "scales": scales,
        "rotations": rotations_from_normals(normals),
        "opacity": np.full(len(points), OPACITY),
    }


def write_splat_ply(path, gaussians):
    path = Path(path)
    count = len(gaussians["points"])
    packed = np.empty(count, dtype=[(name, "<f4") for name in SPLAT_FIELDS])
    packed["x"], packed["y"], packed["z"] = gaussians["points"].T
    packed["nx"], packed["ny"], packed["nz"] = gaussians["normals"].T
    sh = (gaussians["colors"] - 0.5) / SH_C0
    packed["f_dc_0"], packed["f_dc_1"], packed["f_dc_2"] = sh.T
    opacity = np.clip(gaussians["opacity"], 1e-4, 1 - 1e-4)
    packed["opacity"] = np.log(opacity / (1.0 - opacity))
    log_scale = np.log(np.maximum(gaussians["scales"], 1e-8))
    packed["scale_0"], packed["scale_1"], packed["scale_2"] = log_scale.T
    packed["rot_0"], packed["rot_1"], packed["rot_2"], packed["rot_3"] = gaussians["rotations"].T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        + "".join(f"property float {name}\n" for name in SPLAT_FIELDS)
        + "end_header\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        packed.tofile(file)
    return count


def read_splat_ply(path):
    path = Path(path)
    with path.open("rb") as file:
        header = []
        while True:
            line = file.readline().decode("ascii")
            header.append(line)
            if line.strip() == "end_header":
                break
        if "format binary_little_endian 1.0" not in "".join(header):
            raise ValueError(f"Unsupported splat PLY: {path}")
        count = next(int(line.split()[-1]) for line in header if line.startswith("element vertex"))
        names = [line.split()[-1] for line in header if line.startswith("property float")]
        data = np.fromfile(file, dtype=[(name, "<f4") for name in names], count=count)
    if len(data) != count:
        raise ValueError(f"Truncated splat PLY: {path}")
    return data


def viewer_settings(points):
    lo, hi = np.quantile(points, [0.02, 0.98], axis=0)
    center = 0.5 * (lo + hi)
    radius = float(np.linalg.norm(hi - lo)) * 1.15
    position = center + np.array([radius, -radius, radius * 0.55])
    return {
        "version": 2,
        "tonemapping": "linear",
        "highPrecisionRendering": False,
        "background": {"color": [0.06, 0.08, 0.11]},
        "postEffectSettings": {
            "sharpness": {"enabled": False, "amount": 0},
            "bloom": {"enabled": False, "intensity": 0.1, "blurLevel": 2},
            "grading": {"enabled": False, "brightness": 1, "contrast": 1, "saturation": 1, "tint": [1, 1, 1]},
            "vignette": {"enabled": False, "intensity": 0.5, "inner": 0.3, "outer": 0.75, "curvature": 1},
            "fringing": {"enabled": False, "intensity": 0.5},
        },
        "animTracks": [],
        "cameras": [{"initial": {"position": position.tolist(), "target": center.tolist(), "fov": 70}}],
        "annotations": [],
        "startMode": "default",
    }


def write_preview_page(folder, retained):
    viewer_dir = folder / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    for name in VIEWER_FILES:
        source = VIEWER / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing local viewer asset: {source}")
        shutil.copy2(source, viewer_dir / name)
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Gaussian preview</title>
  <style>
    html, body {{ margin: 0; height: 100%; background: #10141c; color: #e8eef5; font: 14px/1.4 sans-serif; }}
    #bar {{ padding: 8px 12px; }}
    iframe {{ border: 0; width: 100%; height: calc(100% - 38px); }}
  </style>
</head>
<body>
  <div id="bar">{retained:,} initialized Gaussians from the scan. This is not a photo-trained reconstruction.</div>
  <iframe src="viewer/index.html?content=../scene.ply&amp;settings=../settings.json&amp;webgl&amp;nofx&amp;noanim" title="Gaussian viewer"></iframe>
</body>
</html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")


def crop_path_for(source):
    source = Path(source).resolve()
    if source in {SOURCE.resolve(), DOWNSAMPLED.resolve()}:
        return CROP
    return ROOT / "outputs" / f"{source.stem}_crop.json"


def apply_crop(cloud, box):
    cropped = cloud.crop(box)
    if not cropped.has_points():
        raise ValueError("Crop box contains no points")
    if not cropped.has_colors():
        raise ValueError("Cropped cloud lost its RGB colors")
    return cropped


def convert_loaded(cloud, output, target=TARGET_COUNT, *, source="", crop=None):
    source_count = len(cloud.points)
    cropped_count = source_count
    if crop is not None:
        cloud = apply_crop(cloud, crop)
        cropped_count = len(cloud.points)
    sample, voxel = downsample_for_view(cloud, target)
    return _write_preview(sample, output, target, source, source_count, cropped_count, voxel, crop is not None)


def convert_cloud(source, output, target=TARGET_COUNT, crop=None):
    source, output = Path(source), Path(output)
    cloud = load_colored_cloud(source)
    return convert_loaded(cloud, output, target, source=str(source), crop=crop)


def _write_preview(sample, output, target, source, source_count, cropped_count, voxel, cropped):
    output = Path(output)
    gaussians = gaussians_from_cloud(sample)
    output.mkdir(parents=True, exist_ok=True)
    ply = output / "scene.ply"
    retained = write_splat_ply(ply, gaussians)
    sidecar = {
        "source": str(source),
        "source_points": source_count,
        "cropped_points": cropped_count,
        "cropped": cropped,
        "retained_points": retained,
        "voxel": voxel,
        "target_count": target,
        "ply": ply.name,
        "note": "Initialized from the colored scan. Not photo-trained.",
    }
    (output / "scene.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (output / "settings.json").write_text(json.dumps(viewer_settings(gaussians["points"]), indent=2), encoding="utf-8")
    write_preview_page(output, retained)
    return sidecar


class PreviewHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".ply": "application/octet-stream",
    }


def start_preview(folder, port=0, open_browser=True):
    folder = Path(folder).resolve()
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(PreviewHandler, directory=str(folder)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
    print(f"Serving {folder} at {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    return server, url


def serve_preview(folder, port=0, open_browser=True):
    server, url = start_preview(folder, port, open_browser)
    try:
        while True:
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("Stopped preview server.", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return url


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcd", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--downsampled", action="store_true",
                        help="Use data/PCD/all_downsampled_points.pcd and write a separate preview")
    parser.add_argument("--target-count", type=int, default=TARGET_COUNT)
    parser.add_argument("--view", action="store_true", help="Serve the local viewer and open a browser")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--crop", type=Path, help="Crop JSON written by the review GUI")
    parser.add_argument("--fit-crop", action="store_true", help="Fit a crop box and drop points outside it")
    parser.add_argument("--no-crop", action="store_true", help="Ignore a saved crop file")
    return parser.parse_args()


def resolve_crop(pcd, crop=None, fit=False, skip=False):
    if skip:
        return None
    if crop is not None:
        return load_crop(crop)
    saved = crop_path_for(pcd)
    if saved.is_file():
        return load_crop(saved)
    if not fit:
        return None
    cloud = load_colored_cloud(pcd)
    center, size, yaw = fit_crop_box(sample_map_cloud(cloud), (0.0, 0.0, 1.0))
    save_crop(saved, center, size, yaw, (0.0, 0.0, 1.0))
    return load_crop(saved)


def main():
    args = parse_args()
    if args.target_count < 8:
        raise SystemExit("--target-count must be at least 8")
    if args.crop and args.no_crop:
        raise SystemExit("Use either --crop or --no-crop")
    source, output = args.pcd, args.output
    if args.downsampled:
        source = DOWNSAMPLED
        if output == OUTPUT:
            output = DOWNSAMPLED_OUTPUT
    crop = resolve_crop(source, args.crop, args.fit_crop, args.no_crop)
    sidecar = convert_cloud(source, output, args.target_count, crop=crop)
    kept = sidecar["cropped_points"]
    print(
        f"Wrote {sidecar['retained_points']:,} Gaussians from {kept:,} cropped points "
        f"({sidecar['source_points']:,} source points) to {output / sidecar['ply']}"
        if sidecar["cropped"] else
        f"Wrote {sidecar['retained_points']:,} Gaussians from {sidecar['source_points']:,} points "
        f"to {output / sidecar['ply']}",
        flush=True,
    )
    if args.view:
        serve_preview(output, args.port)


if __name__ == "__main__":
    main()
