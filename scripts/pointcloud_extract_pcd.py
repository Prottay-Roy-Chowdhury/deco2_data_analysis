import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PCD = REPO_ROOT / "data" / "PCD" / "all_raw_points.pcd"
DEFAULT_IMAGE_DIR = REPO_ROOT / "data" / "Colmap" / "images"
DEFAULT_CAMERAS_TXT = REPO_ROOT / "data" / "Colmap" / "sparse" / "0" / "cameras.txt"
DEFAULT_IMAGES_TXT = REPO_ROOT / "data" / "Colmap" / "sparse" / "0" / "images.txt"
DEFAULT_SEG_DIR = REPO_ROOT / "outputs" / "irish_demo" / "yolo_segmentation"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "irish_demo" / "pointcloud_extract"

MASK_COLORS = [
    (0, 255, 255),
    (0, 165, 255),
    (0, 255, 0),
    (255, 0, 255),
    (255, 255, 0),
    (255, 128, 0),
    (128, 0, 255),
    (0, 128, 255),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Crop a reconstructed point cloud using YOLO masks exported by "
            "yolo_segment_images.py and COLMAP camera poses. Point IDs from "
            "every image are collected first; overlapping IDs are kept once "
            "and the source cloud is extracted a single time per class."
        )
    )
    parser.add_argument("--pcd", type=Path, default=DEFAULT_PCD)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--cameras-txt", type=Path, default=DEFAULT_CAMERAS_TXT)
    parser.add_argument("--images-txt", type=Path, default=DEFAULT_IMAGES_TXT)
    parser.add_argument(
        "--seg-dir",
        type=Path,
        default=DEFAULT_SEG_DIR,
        help="Folder written by yolo_segment_images.py (contains detections.json)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--save-instances",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Also write one PCD per object after grouping detections whose "
            "3D point IDs overlap across images (enabled by default)"
        ),
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional class names or class ids to keep",
    )
    parser.add_argument(
        "--min-views",
        type=int,
        default=1,
        help=(
            "After combining IDs from every image, keep a 3D point only if "
            "it was selected in at least this many views"
        ),
    )
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument(
        "--depth-margin",
        type=float,
        default=None,
        help=(
            "If set, after masking keep points whose depth is within this "
            "margin of the median masked depth (meters)"
        ),
    )
    parser.add_argument(
        "--no-zbuffer",
        action="store_true",
        help="Keep every in-frustum point inside a mask, not only the closest per pixel",
    )
    parser.add_argument(
        "--use-polygons",
        action="store_true",
        help="Rasterize saved polygons instead of loading mask PNGs",
    )
    args = parser.parse_args()
    if args.min_views < 1:
        parser.error("--min-views must be at least 1")
    if not np.isfinite(args.min_depth) or args.min_depth < 0:
        parser.error("--min-depth must be nonnegative and finite")
    return args


def read_cameras(cameras_txt):
    cameras = {}
    with open(cameras_txt) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            K = None
            if model == "PINHOLE":
                fx, fy, cx, cy = map(float, parts[4:8])
            elif model == "SIMPLE_PINHOLE":
                fx, cx, cy = map(float, parts[4:7])
                fy = fx
            if model in {"PINHOLE", "SIMPLE_PINHOLE"}:
                K = np.array(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
            cameras[cam_id] = {
                "model": model,
                "width": width,
                "height": height,
                "K": K,
            }
    if not cameras:
        raise RuntimeError(f"No cameras found in {cameras_txt}")
    return cameras


def read_image_poses(images_txt):
    """
    COLMAP images.txt convention:
    X_cam = R * X_world + t
    quaternion is qw qx qy qz
    """
    poses = {}
    with open(images_txt) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#") or line == "":
            i += 1
            continue

        parts = line.split(maxsplit=9)
        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        cam_id = int(parts[8])
        name = parts[9]
        rot = R.from_quat([qx, qy, qz, qw]).as_matrix()
        t = np.array([tx, ty, tz], dtype=np.float64)
        poses[name] = {
            "image_id": image_id,
            "cam_id": cam_id,
            "R": rot,
            "t": t,
        }
        i += 2

    return poses


def load_point_cloud(pcd_path):
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    points_world = np.asarray(pcd.points)
    if len(points_world) == 0:
        raise RuntimeError(f"PCD has no points: {pcd_path}")

    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
    else:
        colors = np.ones_like(points_world) * 0.8

    point_ids = np.arange(len(points_world), dtype=np.int64)
    print(f"Loaded PCD: {len(points_world)} points from {pcd_path}")
    return points_world, colors, point_ids


def empty_projection():
    return {
        "u": np.zeros((0,), dtype=np.int32),
        "v": np.zeros((0,), dtype=np.int32),
        "depth": np.zeros((0,), dtype=np.float32),
        "point_id": np.zeros((0,), dtype=np.int64),
        "xyz": np.zeros((0, 3), dtype=np.float64),
        "rgb": np.zeros((0, 3), dtype=np.float64),
    }


def project_points(
    points_world,
    colors,
    point_ids,
    K,
    R_wc_to_cam,
    t_wc_to_cam,
    width,
    height,
    min_depth=0.1,
    use_zbuffer=True,
):
    points_cam = (R_wc_to_cam @ points_world.T).T + t_wc_to_cam
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    valid = z > min_depth
    if not np.any(valid):
        return empty_projection()

    x = x[valid]
    y = y[valid]
    z = z[valid]
    valid_ids = point_ids[valid]
    valid_points = points_world[valid]
    valid_colors = colors[valid]

    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)

    inside = (u_int >= 0) & (u_int < width) & (v_int >= 0) & (v_int < height)
    if not np.any(inside):
        return empty_projection()

    u_int = u_int[inside]
    v_int = v_int[inside]
    z = z[inside]
    visible_ids = valid_ids[inside]
    visible_points = valid_points[inside]
    visible_colors = valid_colors[inside]

    if use_zbuffer:
        pixel_key = v_int.astype(np.int64) * width + u_int.astype(np.int64)
        order = np.argsort(z, kind="mergesort")
        _, first = np.unique(pixel_key[order], return_index=True)
        keep = order[first]
        u_int = u_int[keep]
        v_int = v_int[keep]
        z = z[keep]
        visible_ids = visible_ids[keep]
        visible_points = visible_points[keep]
        visible_colors = visible_colors[keep]

    return {
        "u": u_int,
        "v": v_int,
        "depth": z.astype(np.float32),
        "point_id": visible_ids,
        "xyz": visible_points,
        "rgb": visible_colors,
    }


def load_detections(seg_dir):
    manifest_path = seg_dir / "detections.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Segmentation manifest not found: {manifest_path}\n"
            "Run scripts/yolo_segment_images.py first."
        )
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def parse_class_filter(raw_classes, class_names):
    if not raw_classes:
        return None

    names = {int(k): str(v) for k, v in class_names.items()}
    name_to_id = {name.lower(): cls_id for cls_id, name in names.items()}
    keep_ids = set()
    keep_names = set()
    for item in raw_classes:
        key = str(item).strip().lower()
        if key.lstrip("-").isdigit():
            cls_id = int(key)
            keep_ids.add(cls_id)
            if cls_id in names:
                keep_names.add(names[cls_id].lower())
        elif key in name_to_id:
            keep_ids.add(name_to_id[key])
            keep_names.add(key)
        else:
            keep_names.add(key)
    return keep_ids, keep_names


def detection_allowed(det, class_filter):
    if class_filter is None:
        return True
    keep_ids, keep_names = class_filter
    cls_id = int(det.get("cls_id", -1))
    cls_name = str(det.get("cls_name", "")).lower()
    return cls_id in keep_ids or cls_name in keep_names


def polygons_to_mask(polygons, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def load_detection_mask(seg_dir, image_record, det, use_polygons):
    height = int(image_record["height"])
    width = int(image_record["width"])

    if use_polygons:
        return polygons_to_mask(det.get("polygons", []), height, width)

    mask_path = seg_dir / det["mask_path"]
    if not mask_path.is_file():
        raise RuntimeError(f"Mask not found: {mask_path}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Could not read mask: {mask_path}")
    if mask.shape[0] != height or mask.shape[1] != width:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


def apply_depth_margin(selected, depth, depth_margin):
    if depth_margin is None or not np.any(selected):
        return selected
    median_depth = float(np.median(depth[selected]))
    return selected & (np.abs(depth - median_depth) <= depth_margin)


def save_selected_pcd(output_pcd, output_ids, selected_point_ids, selected_xyz, selected_rgb):
    if len(selected_point_ids) == 0:
        print(f"  Skip empty cloud: {output_pcd.name}")
        return False

    object_pcd = o3d.geometry.PointCloud()
    object_pcd.points = o3d.utility.Vector3dVector(selected_xyz.astype(np.float64))

    selected_rgb = selected_rgb.astype(np.float64)
    if selected_rgb.size > 0 and selected_rgb.max() > 1.0:
        selected_rgb = selected_rgb / 255.0
    object_pcd.colors = o3d.utility.Vector3dVector(selected_rgb)

    if not o3d.io.write_point_cloud(str(output_pcd), object_pcd):
        raise OSError(f"Could not write point cloud: {output_pcd}")
    np.save(str(output_ids), selected_point_ids.astype(np.int64))
    print(f"  Saved {len(selected_point_ids)} points -> {output_pcd}")
    return True


def draw_extraction_preview(image, detections, selected_u=None, selected_v=None):
    preview = image.copy()
    overlay = preview.copy()

    for i, det in enumerate(detections):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        mask = det["mask"] > 0
        overlay[mask] = color
        label = f"{det['instance_id']}:{det['cls_name']} {det['conf']:.2f}"
        x1, y1, _, _ = [int(round(v)) for v in det["bbox_xyxy"]]
        cv2.putText(
            preview,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    preview = cv2.addWeighted(overlay, 0.35, preview, 0.65, 0)
    if selected_u is not None and selected_v is not None and len(selected_u) > 0:
        preview[selected_v, selected_u] = (0, 0, 255)
    return preview


def unique_ids_from_votes(votes, min_views):
    return np.flatnonzero(votes >= min_views).astype(np.int64)


def extract_by_ids(keep_ids, xyz, rgb):
    """Index the source cloud once by unique point IDs (IDs are row indices)."""
    keep_ids = np.unique(np.asarray(keep_ids, dtype=np.int64))
    if len(keep_ids) == 0:
        empty_xyz = xyz[:0].reshape(0, 3)
        empty_rgb = rgb[:0].reshape(0, 3)
        return keep_ids, empty_xyz, empty_rgb
    return keep_ids, xyz[keep_ids], rgb[keep_ids]


def group_detections_by_id_overlap(records):
    """
    Detections of the same class that share any 3D point ID are one object.
    Their IDs are unioned so overlapping views extract the object once.
    """
    by_class = defaultdict(list)
    for rec in records:
        if len(rec["point_ids"]) == 0:
            continue
        by_class[rec["class"]].append(rec)

    groups = []
    for cls_name, recs in by_class.items():
        n = len(recs)
        parent = np.arange(n, dtype=np.int32)

        def find(x, parent=parent):
            x = int(x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def union(a, b, parent=parent):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        all_ids = np.concatenate([rec["point_ids"] for rec in recs])
        det_idx = np.concatenate(
            [np.full(len(rec["point_ids"]), i, dtype=np.int32) for i, rec in enumerate(recs)]
        )
        order = np.argsort(all_ids, kind="mergesort")
        sorted_ids = all_ids[order]
        sorted_dets = det_idx[order]
        shared = np.flatnonzero(sorted_ids[1:] == sorted_ids[:-1])
        if len(shared) > 0:
            pairs = np.unique(
                np.stack([sorted_dets[shared], sorted_dets[shared + 1]], axis=1),
                axis=0,
            )
            for left, right in pairs:
                union(left, right)

        buckets = defaultdict(list)
        for i in range(n):
            buckets[find(i)].append(i)

        for member_idx in buckets.values():
            members = [recs[i] for i in member_idx]
            combined_ids = np.unique(np.concatenate([member["point_ids"] for member in members]))
            groups.append(
                {
                    "class": cls_name,
                    "point_ids": combined_ids,
                    "detections": members,
                    "images": sorted({member["image"] for member in members}),
                }
            )
    return groups


def object_view_support(group, min_views):
    """Return IDs, support counts and contributing views for a fused object."""
    group_ids = group["point_ids"]
    by_view = defaultdict(list)
    for det in group["detections"]:
        by_view[det["image"]].append(det["point_ids"])
    support = np.zeros(len(group_ids), dtype=np.int32)
    indices = {}
    for name, view_ids in by_view.items():
        indices[name] = np.searchsorted(group_ids, np.unique(np.concatenate(view_ids)))
        support[indices[name]] += 1
    keep = support >= min_views
    views = sorted(name for name, idx in indices.items() if keep[idx].any())
    return group_ids[keep], support[keep], views


def view_count_histogram(votes, keep_ids):
    if len(keep_ids) == 0:
        return {}
    counts = votes[keep_ids]
    hist = {}
    for value, freq in zip(*np.unique(counts, return_counts=True)):
        hist[str(int(value))] = int(freq)
    return hist


def safe_name(text):
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))
    return cleaned.strip("_") or "object"


def main():
    args = parse_args()
    manifest = load_detections(args.seg_dir)
    image_dir = Path(manifest.get("image_dir", args.image_dir))
    if args.image_dir != DEFAULT_IMAGE_DIR:
        image_dir = args.image_dir

    cameras = read_cameras(args.cameras_txt)
    poses = read_image_poses(args.images_txt)
    print(f"Loaded {len(cameras)} camera(s) and {len(poses)} COLMAP poses")

    class_filter = parse_class_filter(args.classes, manifest.get("class_names", {}))
    points_world, colors, point_ids = load_point_cloud(args.pcd)

    output_dir = args.output_dir
    instances_dir = output_dir / "instances"
    classes_dir = output_dir / "classes"
    views_dir = output_dir / "views"
    folders = [classes_dir, views_dir]
    if args.save_instances:
        folders.append(instances_dir)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    fusion_path = output_dir / "fusion.json"
    fusion_path.unlink(missing_ok=True)

    votes_all = np.zeros(len(point_ids), dtype=np.int32)
    votes_by_class = defaultdict(lambda: np.zeros(len(point_ids), dtype=np.int32))
    image_counts_all = {}
    image_counts_by_class = defaultdict(dict)
    instance_records = []
    processed_images = []
    seen_images = set()

    for image_record in manifest["images"]:
        image_name = image_record["image_name"]
        if image_name in seen_images:
            continue
        seen_images.add(image_name)
        detections = [
            det
            for det in image_record.get("detections", [])
            if detection_allowed(det, class_filter)
        ]
        if not detections:
            print(f"\n=== {image_name} ===\n  No detections to extract")
            continue
        if image_name not in poses:
            print(f"\n=== {image_name} ===\n  Skip: no COLMAP pose")
            continue

        pose = poses[image_name]
        camera = cameras[pose["cam_id"]]
        if camera["K"] is None:
            raise ValueError(f"{image_name}: unsupported COLMAP camera model {camera['model']}; use undistorted images")
        image_path = image_dir / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        expected_size = (camera["height"], camera["width"])
        if image.shape[:2] != expected_size or (
            int(image_record["height"]), int(image_record["width"])
        ) != expected_size:
            raise ValueError(f"{image_name}: image and mask dimensions must match COLMAP calibration")

        print(f"\n=== {image_name} ===")
        projection = project_points(
            points_world,
            colors,
            point_ids,
            camera["K"],
            pose["R"],
            pose["t"],
            camera["width"],
            camera["height"],
            min_depth=args.min_depth,
            use_zbuffer=not args.no_zbuffer,
        )
        print(f"Projected points: {len(projection['point_id'])}")

        view_stem = Path(image_name).stem
        view_dir = views_dir / view_stem
        view_dir.mkdir(parents=True, exist_ok=True)

        loaded_dets = []
        merged_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        view_selected = np.zeros(len(projection["point_id"]), dtype=bool)
        class_selected = defaultdict(lambda: np.zeros(len(projection["point_id"]), dtype=bool))

        for det in detections:
            mask = load_detection_mask(args.seg_dir, image_record, det, args.use_polygons)
            loaded = dict(det)
            loaded["mask"] = mask
            loaded_dets.append(loaded)

            selected = mask[projection["v"], projection["u"]] > 0
            selected = apply_depth_margin(selected, projection["depth"], args.depth_margin)
            n_points = int(selected.sum())
            print(
                f"  mask {det['instance_id']:02d}  {det['cls_name']:20s}  "
                f"conf={det['conf']:.2f}  points={n_points}"
            )
            if n_points == 0:
                continue

            class_selected[det["cls_name"]] |= selected
            view_selected |= selected
            merged_mask = np.maximum(merged_mask, mask)

            selected_ids = projection["point_id"][selected]
            inst_name = f"{view_stem}_{int(det['instance_id']):02d}_{safe_name(det['cls_name'])}"
            instance_records.append(
                {
                    "image": image_name,
                    "instance": inst_name,
                    "instance_id": int(det["instance_id"]),
                    "class": det["cls_name"],
                    "conf": float(det["conf"]),
                    "points": n_points,
                    "point_ids": selected_ids.copy(),
                }
            )

        if np.any(view_selected):
            view_ids = projection["point_id"][view_selected]
            votes_all[view_ids] += 1
            image_counts_all[image_name] = int(view_ids.size)
        for cls_name, selected in class_selected.items():
            if np.any(selected):
                cls_ids = projection["point_id"][selected]
                votes_by_class[cls_name][cls_ids] += 1
                image_counts_by_class[cls_name][image_name] = int(cls_ids.size)

        processed_images.append(image_name)

        preview = draw_extraction_preview(
            image,
            loaded_dets,
            projection["u"][view_selected] if np.any(view_selected) else None,
            projection["v"][view_selected] if np.any(view_selected) else None,
        )
        cv2.imwrite(str(view_dir / f"{view_stem}_preview.png"), preview)
        cv2.imwrite(str(view_dir / f"{view_stem}_merged_mask.png"), merged_mask)

        if args.save_instances and np.any(view_selected):
            save_selected_pcd(
                view_dir / f"{view_stem}_merged.pcd",
                view_dir / f"{view_stem}_merged_ids.npy",
                projection["point_id"][view_selected],
                projection["xyz"][view_selected],
                projection["rgb"][view_selected],
            )

    print(f"\n=== Combine IDs then extract once  (min_views={args.min_views}) ===")
    class_fusion = {}
    for cls_name, votes in votes_by_class.items():
        cls_ids = unique_ids_from_votes(votes, args.min_views)
        cls_ids, cls_xyz, cls_rgb = extract_by_ids(cls_ids, points_world, colors)
        stem = safe_name(cls_name)
        save_selected_pcd(
            classes_dir / f"{stem}.pcd",
            classes_dir / f"{stem}_ids.npy",
            cls_ids,
            cls_xyz,
            cls_rgb,
        )
        if len(cls_ids) > 0:
            np.save(str(classes_dir / f"{stem}_view_count.npy"), votes[cls_ids])
        overlap_2plus = int(np.count_nonzero(votes[cls_ids] >= 2)) if len(cls_ids) else 0
        class_fusion[cls_name] = {
            "unique_points": len(cls_ids),
            "overlap_2plus": overlap_2plus,
            "view_counts": view_count_histogram(votes, cls_ids),
            "per_image_points": image_counts_by_class.get(cls_name, {}),
        }
        print(f"  {cls_name}: {len(cls_ids)} unique IDs ({overlap_2plus} seen in 2+ views)")

    fused_ids = unique_ids_from_votes(votes_all, args.min_views)
    fused_ids, fused_xyz, fused_rgb = extract_by_ids(fused_ids, points_world, colors)
    save_selected_pcd(
        output_dir / "fused.pcd",
        output_dir / "fused_ids.npy",
        fused_ids,
        fused_xyz,
        fused_rgb,
    )
    if len(fused_ids) > 0:
        np.save(str(output_dir / "fused_view_count.npy"), votes_all[fused_ids])

    object_groups = group_detections_by_id_overlap(instance_records)
    object_summaries = []
    object_index = defaultdict(int)
    print(f"\n=== Object groups from overlapping IDs: {len(object_groups)} ===")
    for group in object_groups:
        obj_ids, support, views_in_group = object_view_support(group, args.min_views)
        obj_ids, obj_xyz, obj_rgb = extract_by_ids(obj_ids, points_world, colors)
        if not len(obj_ids):
            continue
        object_index[group["class"]] += 1
        obj_name = f"{safe_name(group['class'])}_{object_index[group['class']]:02d}"
        files = {}
        if args.save_instances:
            pcd_path = instances_dir / f"{obj_name}.pcd"
            ids_path = instances_dir / f"{obj_name}_ids.npy"
            save_selected_pcd(pcd_path, ids_path, obj_ids, obj_xyz, obj_rgb)
            files = {
                "pcd_path": pcd_path.relative_to(output_dir).as_posix(),
                "ids_path": ids_path.relative_to(output_dir).as_posix(),
            }
        object_summaries.append(
            {
                "name": obj_name,
                "class": group["class"],
                "unique_points": len(obj_ids),
                "images": views_in_group,
                "view_counts": view_count_histogram(support, np.arange(len(support))),
                **files,
                "detections": [
                    {
                        "image": rec["image"],
                        "instance": rec["instance"],
                        "instance_id": rec["instance_id"],
                        "conf": rec["conf"],
                        "points": rec["points"],
                    }
                    for rec in group["detections"]
                ],
            }
        )
        print(
            f"  {obj_name}: {len(obj_ids)} unique IDs from "
            f"{len(views_in_group)} image(s), {len(group['detections'])} detection(s)"
        )

    fused_images = {
        rec["image"] for rec in instance_records
        if np.any(votes_all[rec["point_ids"]] >= args.min_views)
    }
    fusion = {
        "version": 2,
        "seg_dir": str(args.seg_dir.resolve()),
        "pcd": str(args.pcd.resolve()),
        "weights": manifest.get("weights"),
        "class_names": manifest.get("class_names", {}),
        "image_dir": str(image_dir.resolve()),
        "images_txt": str(args.images_txt.resolve()),
        "cameras_txt": str(args.cameras_txt.resolve()),
        "min_depth": args.min_depth,
        "selected_images": list(dict.fromkeys(record["image_name"] for record in manifest["images"])),
        "detection_counts": {record["image_name"]: len(record.get("detections", []))
                             for record in manifest["images"]},
        "min_views": args.min_views,
        "images": processed_images,
        "fused_images": [name for name in processed_images if name in fused_images],
        "fused_points": len(fused_ids),
        "fused_overlap_2plus": (
            int(np.count_nonzero(votes_all[fused_ids] >= 2)) if len(fused_ids) else 0
        ),
        "per_image_points": image_counts_all,
        "classes": class_fusion,
        "objects": object_summaries,
    }
    summary_path = output_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"seg_dir={args.seg_dir}\n")
        f.write(f"pcd={args.pcd}\n")
        f.write(f"min_views={args.min_views}\n")
        f.write(f"images={len(processed_images)}\n")
        f.write(f"detections={len(instance_records)}\n")
        f.write(f"object_groups={len(object_groups)}\n")
        f.write(f"fused_points={len(fused_ids)}\n")
        for cls_name, info in class_fusion.items():
            f.write(
                f"class\t{cls_name}\tunique={info['unique_points']}\t"
                f"overlap_2plus={info['overlap_2plus']}\n"
            )
        for rec in instance_records:
            f.write(
                f"{rec['image']}\t{rec['instance']}\t{rec['class']}\t"
                f"{rec['conf']:.3f}\t{rec['points']}\n"
            )
        for obj in object_summaries:
            f.write(
                f"object\t{obj['name']}\t{obj['class']}\t"
                f"unique={obj['unique_points']}\timages={','.join(obj['images'])}\n"
            )
    print(f"Saved summary: {summary_path}")
    temporary_fusion = fusion_path.with_suffix(".json.tmp")
    with open(temporary_fusion, "w", encoding="utf-8") as f:
        json.dump(fusion, f, indent=2)
    temporary_fusion.replace(fusion_path)
    print(f"Saved fusion: {fusion_path}")
    print(f"Done. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
