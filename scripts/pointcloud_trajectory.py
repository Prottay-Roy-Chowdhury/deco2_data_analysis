"""COLMAP camera coverage, frame suggestions and report view rendering."""

import heapq
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import quote, unquote

import cv2
import numpy as np

from pointcloud_extract_pcd import (
    DEFAULT_CAMERAS_TXT, DEFAULT_IMAGE_DIR, DEFAULT_IMAGES_TXT, DEFAULT_OUTPUT_DIR,
    DEFAULT_PCD, DEFAULT_SEG_DIR, REPO_ROOT, project_points, read_cameras, read_image_poses,
)


def natural_key(name):
    return tuple(int(part) if i % 2 else part.casefold()
                 for i, part in enumerate(re.split(r"(\d+)", name)))


def local_image(directory, name):
    if directory is None:
        return None
    directory = directory.resolve()
    path = (directory / name).resolve()
    return path if path.is_relative_to(directory) and path.is_file() else None


@dataclass(frozen=True)
class Trajectory:
    names: tuple[str, ...]
    poses: dict
    centers: np.ndarray
    distance: np.ndarray
    available: frozenset[str]

    @property
    def yolo_frames(self):
        """The image selector accepts standalone files in --image-dir."""
        return frozenset(n for n in self.available if Path(n).name == n
                         and Path(n).suffix.lower() in {".png", ".jpg", ".jpeg"})

    @classmethod
    def from_poses(cls, poses, image_dir=None):
        names = tuple(sorted(poses, key=lambda n: (natural_key(n), n)))
        if not names:
            raise ValueError("No COLMAP camera poses found")
        centers = np.array([-poses[n]["R"].T @ poses[n]["t"] for n in names])
        if not np.isfinite(centers).all():
            raise ValueError("COLMAP trajectory contains non-finite camera centers")
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        return cls(names, poses, centers, distance,
                   frozenset(n for n in names if local_image(image_dir, n) is not None))


@dataclass(frozen=True)
class CameraReview:
    trajectory: Trajectory | None
    manual: tuple[str, ...]
    fused: frozenset[str]
    image_dir: Path | None
    cameras_txt: Path | None
    notes: tuple[str, ...] = ()
    min_depth: float = 0.1
    images_txt: Path | None = None
    detection_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Coverage:
    start: int
    end: int
    manual: tuple[str, ...]
    suggested: tuple[str, ...]
    before: tuple[tuple[str, str, float], ...]
    after: tuple[tuple[str, str, float], ...]

    @property
    def interval(self):
        return self.start, self.end

    @staticmethod
    def summary(gaps):
        distances = [gap[2] for gap in gaps]
        if not distances:
            return "No interval to measure"
        return f"{len(distances)} gaps | largest {max(distances):.3f} | mean {np.mean(distances):.3f} native units"


def plan_coverage(trajectory, manual, start, end, additions=0, *, include_endpoints=False):
    """Split the widest splittable gaps, retaining every manual anchor."""
    names, s = trajectory.names, trajectory.distance
    index = {name: i for i, name in enumerate(names)}
    if start not in index or end not in index:
        raise ValueError("Both range endpoints must match COLMAP frame names")
    a, b = index[start], index[end]
    if a > b or additions < 0:
        raise ValueError("Use an ascending frame range and a nonnegative addition count")
    manual = tuple(sorted(set(manual), key=lambda n: (natural_key(n), n)))
    anchors = sorted({a, b, *(index[n] for n in manual if n in index and a <= index[n] <= b)})

    def gaps(nodes):
        return tuple((names[l], names[r], float(s[r] - s[l])) for l, r in zip(nodes, nodes[1:]))

    before = gaps(anchors)
    chosen = []
    eligible = trajectory.yolo_frames
    if include_endpoints:
        for i in dict.fromkeys((a, b)):
            if len(chosen) < additions and names[i] in eligible and names[i] not in manual:
                chosen.append(i)
    candidates = np.array([i for i in range(a + 1, b) if names[i] in eligible], dtype=int)
    candidate_distance = s[candidates]
    heap = []

    def push_gap(left, right):
        length = s[right] - s[left]
        lo = np.searchsorted(candidate_distance, s[left], side="right")
        hi = np.searchsorted(candidate_distance, s[right], side="left")
        if lo >= hi:
            return
        midpoint = s[left] + length / 2
        mid = int(np.searchsorted(candidate_distance, midpoint))
        idx = min(range(max(lo, min(hi - 1, mid - 1)), max(lo, min(hi - 1, mid)) + 1),
                  key=lambda k: (abs(candidate_distance[k] - midpoint), k))
        idx = int(np.searchsorted(candidate_distance, candidate_distance[idx]))
        choice = int(candidates[idx])
        heapq.heappush(heap, (-length, abs(s[choice] - midpoint), choice, left, right))

    for left, right in zip(anchors, anchors[1:]):
        push_gap(left, right)
    while heap and len(chosen) < additions:
        _, _, choice, left, right = heapq.heappop(heap)
        chosen.append(choice)
        push_gap(left, choice)
        push_gap(choice, right)
    return Coverage(a, b, manual, tuple(names[i] for i in sorted(chosen)), before,
                    gaps(sorted(set(anchors).union(chosen))))


def plan_library_coverage(trajectory, manual, photos_per_view=50):
    """Target ceil(usable photos / density) total views, with fixed manual picks."""
    if photos_per_view < 1:
        raise ValueError("Photos per analyzed view must be at least one")
    eligible = trajectory.yolo_frames
    names = [name for name in trajectory.names if name in eligible]
    if not names:
        raise ValueError("No local photos with matching COLMAP poses")
    target = (len(names) + photos_per_view - 1) // photos_per_view
    manual = tuple(manual)
    remaining = max(0, target - len(set(manual) & eligible))
    # Unavailable manual photos stay visible but mustn't create false coverage.
    result = plan_coverage(
        trajectory, eligible.intersection(manual), names[0], names[-1], remaining, include_endpoints=True,
    )
    return Coverage(result.start, result.end, tuple(dict.fromkeys(manual)), result.suggested, result.before, result.after)


def yolo_command(names, image_dir=None):
    """Produce a PowerShell command without executing suggestions."""
    names = sorted(set(names), key=lambda n: (natural_key(n), n))
    if not names:
        raise ValueError("No frames with both a pose and a YOLO-compatible local image to export")
    def quote_arg(value):
        return "'" + str(value).replace("'", "''") + "'"

    args = " ".join(map(quote_arg, names))
    folder = f" --image-dir {quote_arg(image_dir)}" if image_dir is not None and image_dir != DEFAULT_IMAGE_DIR else ""
    return f".\\vision\\Scripts\\python.exe scripts\\yolo_segment_images.py{folder} --images {args}"


def _existing_dir(path):
    path = Path(path)
    return path.resolve() if path.is_dir() else None


def _colmap_image_dir(*candidates):
    for candidate in candidates:
        found = _existing_dir(candidate)
        if found is not None:
            return found
    return None


def resolve_colmap_folder(folder):
    """Find COLMAP poses, intrinsics, and photos from a project or sparse-model folder."""
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"COLMAP folder not found: {folder}")
    layouts = (
        (folder / "sparse" / "0", (folder / "images",)),
        (folder / "sparse", (folder / "images", folder.parent / "images")),
        (folder, (folder / "images", folder.parent / "images", folder.parent.parent / "images")),
    )
    for model, image_dirs in layouts:
        images_txt, cameras_txt = model / "images.txt", model / "cameras.txt"
        if images_txt.is_file() and cameras_txt.is_file():
            return images_txt.resolve(), cameras_txt.resolve(), _colmap_image_dir(*image_dirs)
    raise ValueError(
        "No COLMAP images.txt and cameras.txt found. Choose the Colmap folder, sparse/0, or the model folder."
    )


def resolve_colmap_model_file(path):
    """Resolve the sibling COLMAP files after the user picks images.txt or cameras.txt."""
    path = Path(path).resolve()
    if path.name not in {"images.txt", "cameras.txt"} or not path.is_file():
        raise ValueError("Choose a COLMAP images.txt or cameras.txt file")
    images_txt, cameras_txt = path.with_name("images.txt"), path.with_name("cameras.txt")
    if not images_txt.is_file() or not cameras_txt.is_file():
        raise ValueError(f"COLMAP model folder is missing images.txt or cameras.txt: {path.parent}")
    image_dir = _colmap_image_dir(
        path.parent / "images",
        path.parent.parent / "images",
        path.parent.parent.parent / "images",
    )
    return images_txt.resolve(), cameras_txt.resolve(), image_dir


def load_camera_review(source, fusion=None, *, images_txt=None, cameras_txt=None, image_dir=None):
    """Resolve effective camera inputs without assuming calibration for custom runs."""
    manifest = json.loads(fusion.read_text(encoding="utf-8-sig")) if fusion is not None else {}
    demo = source.resolve() == DEFAULT_PCD and (
        fusion is None or (
            fusion.resolve() == DEFAULT_OUTPUT_DIR / "fusion.json"
            and Path(manifest.get("seg_dir", "")).resolve() == DEFAULT_SEG_DIR
        )
    )
    notes = []

    def path(key, override, fallback=None):
        value = manifest.get(key)
        if override is not None:
            return override.resolve()
        if value:
            return (REPO_ROOT / value).resolve()
        return fallback

    legacy_detections = {}
    detection_path = None
    seg_dir = path("seg_dir", None)
    if seg_dir is not None:
        try:
            detection_path = seg_dir / "detections.json"
            legacy_detections = json.loads(detection_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            pass
    manual = manifest.get("manual_images", manifest.get("selected_images"))
    if manual is None:
        manual = manifest.get("images", [])
    if not manual and fusion is None and demo:
        from yolo_segment_images import IMAGE_NAMES
        manual = IMAGE_NAMES
    fused = manifest.get("fused_images")
    if fused is None:
        if manifest.get("min_views", 1) > 1:
            fused = {name for obj in manifest.get("objects", []) for name in obj.get("images", [])}
            notes.append("Legacy fusion: contributing views are inferred from exported objects.")
        else:
            counts = manifest.get("per_image_points")
            fused = [n for n, count in counts.items() if count > 0] if counts is not None else {
                name for obj in manifest.get("objects", []) for name in obj.get("images", [])
            }
    detection_counts = manifest.get("detection_counts")
    if detection_counts is None:
        detection_counts = {}
        if legacy_detections and fusion and detection_path.stat().st_mtime_ns <= fusion.stat().st_mtime_ns:
            detection_counts = {i["image_name"]: len(i.get("detections", [])) for i in legacy_detections.get("images", [])}
            if not set(manifest.get("images", ())).issubset(detection_counts):
                detection_counts = {}
            if detection_counts:
                notes.append("Legacy fusion: YOLO counts are inferred from the preceding detection manifest.")

    image_dir = path("image_dir", image_dir)
    if image_dir is None and legacy_detections.get("image_dir"):
        image_dir = (REPO_ROOT / legacy_detections["image_dir"]).resolve()
    if image_dir is None and demo:
        image_dir = DEFAULT_IMAGE_DIR
    cameras_txt = path("cameras_txt", cameras_txt, DEFAULT_CAMERAS_TXT if demo else None)
    images_txt = path("images_txt", images_txt, DEFAULT_IMAGES_TXT if demo else None)
    if image_dir is None or not image_dir.is_dir():
        notes.append("Image folder unavailable. Load COLMAP on the Trajectory tab, or set --image-dir.")
    if cameras_txt is None or not cameras_txt.is_file():
        notes.append("Intrinsics unavailable. Load COLMAP on the Trajectory tab, or set --cameras-txt.")
    trajectory = None
    if images_txt is None or not images_txt.is_file():
        notes.append("COLMAP poses unavailable. Load COLMAP on the Trajectory tab, or set --images-txt.")
    else:
        try:
            trajectory = Trajectory.from_poses(read_image_poses(images_txt), image_dir)
        except (OSError, ValueError, IndexError) as exc:
            notes.append(f"Could not load trajectory: {exc}")
    min_depth = float(manifest.get("min_depth", 0.1))
    if not np.isfinite(min_depth) or min_depth < 0:
        min_depth = 0.1
    return CameraReview(
        trajectory, tuple(dict.fromkeys(manual)), frozenset(fused), image_dir, cameras_txt,
        tuple(notes), min_depth, images_txt, detection_counts,
    )


def _text(image, text, xy, size=0.55, color=(55, 39, 23), thickness=1):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


MAP_BOUNDS = (64, 80, 936, 450)


def sample_map_cloud(cloud, limit=140_000):
    xyz = np.asarray(cloud.points)
    sample = xyz[::max(1, (len(xyz) + limit - 1) // limit)]
    return sample[np.isfinite(sample).all(axis=1)]


def top_down_pixels(centers, cloud_points=None, up=None):
    """Project cameras and scan through one plane basis and one pixel transform."""
    basis = np.eye(3)[:, :2]
    if up is not None:
        normal = np.asarray(up, dtype=float)
        normal = normal / np.linalg.norm(normal)
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        axis = axis - normal * (normal @ axis)
        axis /= np.linalg.norm(axis)
        basis = np.column_stack((axis, np.cross(normal, axis)))
    cameras = centers @ basis
    points = cloud_points @ basis if cloud_points is not None else np.empty((0, 2))
    lo, hi = cameras.min(axis=0), cameras.max(axis=0)
    if len(points):
        bounds = np.quantile(points, [0.01, 0.99], axis=0)
        lo, hi = np.minimum(lo, bounds[0]), np.maximum(hi, bounds[1])
    left, top, right, bottom = MAP_BOUNDS
    scale = min((right - left - 32) / max(hi[0] - lo[0], 1e-9),
                (bottom - top - 32) / max(hi[1] - lo[1], 1e-9))
    center = (hi + lo) / 2
    origin = np.array([(left + right) / 2, (top + bottom) / 2])

    def transform(xy):
        return (xy - center) * [scale, -scale] + origin

    return transform(cameras), transform(points)


def trajectory_plot(trajectory, manual=(), suggested=(), fused=(), up=None, interval=None, *,
                    cloud_points=None, detection_counts=None):
    """Draw a top-down map and a strip chart in a PNG-ready BGR array."""
    width, height = 1000, 670
    image = np.full((height, width, 3), (252, 249, 246), np.uint8)
    px, cloud_px = top_down_pixels(trajectory.centers, cloud_points, up)
    px = px.round().astype(np.int32)
    label = "World XY (up not confirmed)" if up is None else "Plane perpendicular to confirmed up"
    left, top, right, bottom = MAP_BOUNDS
    _text(image, "Global camera trajectory", (left, 38), 0.9, thickness=2)
    suffix = " | gray: source cloud (sampled)" if len(cloud_px) else ""
    _text(image, f"{label} | equal aspect{suffix}", (left, 64))
    if len(cloud_px):
        inside = ((cloud_px >= [left + 1, top + 1]) & (cloud_px <= [right - 1, bottom - 1])).all(axis=1)
        x, y = cloud_px[inside].round().astype(int).T
        density = np.bincount(y * width + x, minlength=height * width).reshape(height, width).astype(np.float32)
        density = cv2.GaussianBlur(density, (5, 5), 0.85)
        strength = 1 - np.exp(-density * 3)
        image -= np.rint(strength[..., None] * [59, 62, 65]).astype(np.uint8)
    cv2.rectangle(image, (left, top), (right, bottom), (219, 211, 199), 1)
    cv2.polylines(image, [px], False, (169, 148, 123), 2, cv2.LINE_AA)
    distance = trajectory.distance
    end = max(distance[-1], 1e-9)
    sx = (left + (right - left) * distance / end).round().astype(int)
    strip = 562
    if interval is not None:
        a, b = interval
        cv2.rectangle(image, (sx[a], strip - 23), (sx[b], strip + 24), (234, 229, 214), -1)
    cv2.line(image, (left, strip), (right, strip), (169, 148, 123), 1, cv2.LINE_AA)
    _text(image, "Distance traveled along 3D path (native units)", (left, 508), 0.65, thickness=2)
    for pos, dist in zip(np.linspace(left, right, 6), np.linspace(0, distance[-1], 6)):
        x = round(pos)
        cv2.line(image, (x, strip + 25), (x, strip + 30), (169, 148, 123), 1)
        _text(image, f"{dist:.2f}", (x - 12, strip + 49), 0.48)
    manual, suggested, fused = set(manual), set(suggested), set(fused)
    counts = detection_counts or {}
    colors = {"manual": (171, 83, 16), "suggested": (21, 129, 210),
              "yolo": (138, 64, 139), "fused": (92, 130, 22)}
    for i, name in enumerate(trajectory.names):
        if name not in trajectory.available:
            cv2.circle(image, tuple(px[i]), 1, (131, 129, 129), -1)
            cv2.line(image, (sx[i], strip - 3), (sx[i], strip + 3), (157, 151, 145), 1)
    for i, name in enumerate(trajectory.names):
        for kind, members, radius, dy in (
            ("yolo", counts, 12, 8), ("fused", fused, 9, 19),
            ("manual", manual, 5, -14), ("suggested", suggested, 6, -6),
        ):
            if name in members:
                ring = kind in {"yolo", "fused"}
                cv2.circle(image, tuple(px[i]), radius, colors[kind], 2 if ring else -1, cv2.LINE_AA)
                cv2.circle(image, (sx[i], strip + dy), 4, colors[kind],
                           1 if kind == "yolo" and not counts[name] else -1, cv2.LINE_AA)
    # Stagger labels on the strip to keep nearby manual anchors legible.
    # The GUI list and HTML gallery retain names if the plot gets crowded.
    used = [[], []]
    for i, name in enumerate(trajectory.names):
        kind = "suggested" if name in suggested else "manual" if name in manual else "fused" if name in fused else None
        if kind is not None:
            text = Path(name).stem
            length = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
            x = max(left, min(right - length, sx[i] - length // 2))
            for lane, occupied in enumerate(used):
                if all(x + length + 8 < a or b + 8 < x for a, b in occupied):
                    _text(image, text, (x, 525 + 13 * lane), 0.42, colors[kind])
                    occupied.append((x, x + length))
                    break
    for x, kind, desc in zip(
        (left, 194, 340, 548), colors, ("Manual picks", "Auto picks", "YOLO (ring: zero)", "Fused"),
    ):
        cv2.circle(image, (x, 639), 5, colors[kind], -1)
        _text(image, desc, (x + 12, 644))
    cv2.circle(image, (660, 639), 3, (131, 129, 129), -1)
    _text(image, "No local image", (672, 644))
    _text(image, "Shading: range", (836, 644))
    return image


@dataclass(frozen=True)
class CameraView:
    name: str
    anchor: str
    roles: tuple[str, ...]
    distance: float | None
    photo: str | None
    cloud: str | None
    note: str = ""


@dataclass(frozen=True)
class CameraGap:
    start: str
    end: str
    distance: float
    poses: int
    local_photos: int
    usable_photos: int

    @property
    def availability(self):
        if self.usable_photos:
            return f"{self.usable_photos:,} usable photo(s) not shown"
        if self.local_photos:
            return "No YOLO-compatible local photos"
        if self.poses:
            return "No local photos"
        return "No intermediate poses"


def camera_gaps(trajectory, pairs):
    """Describe the open interval between endpoints without changing sampling."""
    if trajectory is None:
        return {}
    names = trajectory.names
    index = {name: i for i, name in enumerate(names)}
    usable = trajectory.yolo_frames
    local_counts = np.r_[0, np.cumsum([name in trajectory.available for name in names])]
    usable_counts = np.r_[0, np.cumsum([name in usable for name in names])]
    gaps = {}
    for left, right in pairs:
        a, b = index.get(left), index.get(right)
        if a is not None and b is not None and b > a:
            gaps[left, right] = CameraGap(
                left, right, float(trajectory.distance[b] - trajectory.distance[a]), b - a - 1,
                int(local_counts[b] - local_counts[a + 1]), int(usable_counts[b] - usable_counts[a + 1]),
            )
    return gaps


@dataclass(frozen=True)
class CameraReport:
    plot: str | None
    coverage: Coverage | None
    views: tuple[CameraView, ...]
    notes: tuple[str, ...]
    missing_count: int | None
    analysis: tuple["FrameAnalysis", ...] = ()
    coverage_gaps: dict[tuple[str, str], CameraGap] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameAnalysis:
    name: str
    planned: bool
    manual: bool
    detections: int | None
    fused: bool
    distance: float | None
    previous_gap: CameraGap | None = None

    @property
    def yolo_status(self):
        return "Not recorded" if self.detections is None else f"{self.detections} detections"


def frame_analysis(review, manual, suggested):
    manual = set(manual)
    planned = manual | set(suggested)
    distances = dict(zip(review.trajectory.names, review.trajectory.distance)) if review.trajectory else {}
    shown = planned | review.fused | review.detection_counts.keys()
    ordered = [name for name in distances if name in shown]
    gaps = camera_gaps(review.trajectory, zip(ordered, ordered[1:]))
    by_end = {gap.end: gap for gap in gaps.values()}
    return tuple(
        FrameAnalysis(name, name in planned, name in manual, review.detection_counts.get(name),
                      name in review.fused, distances.get(name), by_end.get(name))
        for name in (*ordered, *sorted(shown - distances.keys(), key=lambda n: (natural_key(n), n)))
    )


def render_camera_cloud(points, colors, pose, camera, min_depth=0.1, chunk_size=750_000):
    """Render the aligned source cloud with a global nearest-point z-buffer."""
    if camera["K"] is None:
        raise ValueError(f"Unsupported camera model: {camera['model']}; undistorted images are required")
    height, width = camera["height"], camera["width"]
    canvas = np.full((height, width, 3), (33, 25, 18), dtype=np.uint8)
    depths = np.full((height, width), np.inf)
    for offset in range(0, len(points), chunk_size):
        xyz = points[offset:offset + chunk_size]
        rgb = colors[offset:offset + chunk_size] if colors is not None else np.full_like(xyz, 0.8)
        p = project_points(
            xyz, rgb, np.arange(len(xyz)), camera["K"], pose["R"], pose["t"],
            width, height, min_depth=min_depth, use_zbuffer=True,
        )
        u, v, z = p["u"], p["v"], p["depth"]
        closer = z < depths[v, u]
        depths[v[closer], u[closer]] = z[closer]
        canvas[v[closer], u[closer]] = np.rint(np.clip(p["rgb"][closer, ::-1], 0, 1) * 255).astype(np.uint8)
    return canvas, int(np.isfinite(depths).sum())


def _write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def export_camera_assets(destination, review, manual, coverage, cloud, *, up=None, contributing=()):
    """Build portable HTML assets. A bad frame does not block the area report."""
    destination = Path(destination)
    chosen = set(manual) | set(contributing)
    suggested = set(coverage.suggested) if coverage else set()
    chosen.update(suggested)
    trajectory = review.trajectory
    notes = list(review.notes)
    folder = None

    def asset(filename):
        nonlocal folder
        if folder is None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Unique versions keep earlier HTML exports valid until a new
            # report is successfully published. replace_camera_assets then
            # removes the previous folders for this same report name.
            folder = Path(mkdtemp(prefix=f"{destination.with_suffix('.html').stem}_assets_", dir=destination.parent))
        p = folder / filename
        return p, quote(f"{folder.name}/{filename}", safe="/")

    plot = None
    if trajectory is not None:
        try:
            path, url = asset("trajectory.png")
            _write_png(path, trajectory_plot(
                trajectory, manual, suggested, review.fused, up, coverage.interval if coverage else None,
                cloud_points=sample_map_cloud(cloud), detection_counts=review.detection_counts,
            ))
            plot = url
        except (OSError, ValueError, cv2.error) as exc:
            notes.append(f"Could not write trajectory plot: {exc}")
    cameras = {}
    if trajectory is not None and review.cameras_txt is not None and review.cameras_txt.is_file() and chosen:
        try:
            cameras = read_cameras(review.cameras_txt)
        except (OSError, ValueError, IndexError, RuntimeError) as exc:
            notes.append(f"Could not read COLMAP intrinsics: {exc}")
    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors) if cloud.has_colors() else None
    distances = dict(zip(trajectory.names, trajectory.distance)) if trajectory else {}
    views = []
    for index, name in enumerate(sorted(chosen, key=lambda n: (natural_key(n), n)), 1):
        roles = tuple(role for role, group in (
            ("Manual", manual), ("Suggested", suggested), ("Used in fusion", review.fused),
        ) if name in group)
        if name not in review.fused:
            roles += ("Not used in fusion",)
        photo = render = None
        status = ""
        try:
            source = local_image(review.image_dir, name)
            if source is None:
                raise ValueError("Original photo unavailable")
            if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                raise ValueError("Unsupported original photo format")
            decoded = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if decoded is None:
                raise ValueError("Original photo cannot be decoded")
            path, url = asset(f"{index:04d}_photo{source.suffix.lower()}")
            shutil.copyfile(source, path)
            photo = url
            pose = trajectory.poses.get(name) if trajectory is not None else None
            if pose is None:
                raise ValueError("COLMAP pose unavailable")
            camera = cameras.get(pose["cam_id"])
            if camera is None:
                raise ValueError("COLMAP intrinsics unavailable for this camera")
            if decoded.shape[:2] != (camera["height"], camera["width"]):
                raise ValueError("Original photo dimensions do not match COLMAP calibration")
            rendered, pixels = render_camera_cloud(points, colors, pose, camera, review.min_depth)
            if not pixels:
                raise ValueError("No visible source points at this pose")
            path, url = asset(f"{index:04d}_cloud.png")
            _write_png(path, rendered)
            render = url
            status = f"{pixels:,} pixels with visible source points"
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            status = str(exc)
        views.append(CameraView(name, f"camera-{index}", roles, distances.get(name), photo, render, status))
    return CameraReport(
        plot, coverage, tuple(views), tuple(notes),
        len(trajectory.names) - len(trajectory.available) if trajectory is not None else None,
        frame_analysis(review, manual, suggested),
        camera_gaps(trajectory, ((a, b) for a, b, _ in (*coverage.before, *coverage.after))) if coverage else {},
    )


def camera_asset_dirs(destination):
    """Sibling asset folders that belong to this HTML report name."""
    html = Path(destination).with_suffix(".html")
    prefix = f"{html.stem}_assets_"
    parent = html.parent
    if not parent.is_dir():
        return ()
    return tuple(
        path for path in parent.iterdir()
        if path.is_dir() and path.name.startswith(prefix)
    )


def camera_asset_folder(camera):
    """Folder name referenced by a CameraReport, if any assets were written."""
    if camera is None:
        return None
    urls = [camera.plot] if camera.plot else []
    for view in camera.views:
        urls.extend(url for url in (view.photo, view.cloud) if url)
    for url in urls:
        folder = unquote(url).replace("\\", "/").split("/", 1)[0]
        if folder:
            return folder
    return None


def replace_camera_assets(destination, camera=None):
    """After HTML is published, delete older sibling asset folders for this report."""
    keep = camera_asset_folder(camera)
    for path in camera_asset_dirs(destination):
        if path.name != keep:
            shutil.rmtree(path)


def rollback_camera_assets(destination, existing):
    """Delete asset folders created by a failed export, leaving earlier ones intact."""
    keep = set(existing)
    for path in camera_asset_dirs(destination):
        if path.name not in keep:
            shutil.rmtree(path)
