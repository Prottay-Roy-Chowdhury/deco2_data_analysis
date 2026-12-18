"""Observed surface-area estimation and element report exports."""

import csv
import os
import re
import shutil
from colorsys import hsv_to_rgb
from dataclasses import dataclass
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from urllib.parse import quote

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay, QhullError


AREA_MODES = ("Fast", "Detailed")
FAST_PLANAR_BUDGET = 60_000
FAST_3D_BUDGET = 24_000
FAST_VOXEL_DIVISORS = (6, 4, 3)


@dataclass(frozen=True)
class AreaSettings:
    max_edge: float
    meters_per_unit: float | None = None
    mode: str = "Fast"

    def __post_init__(self):
        if not np.isfinite(self.max_edge) or self.max_edge <= 0:
            raise ValueError("Maximum triangle edge must be positive")
        scale = self.meters_per_unit
        if scale is not None and (not np.isfinite(scale) or scale <= 0):
            raise ValueError("Meters per cloud unit must be positive (or unknown)")
        if self.mode not in AREA_MODES:
            raise ValueError("Area mode must be Fast or Detailed")

    @property
    def units(self):
        return "m²" if self.meters_per_unit is not None else "native units²"


@dataclass(frozen=True)
class Measurement:
    area: float | None
    estimator: str
    detail: str = ""
    sample_points: int | None = None

    @property
    def status(self):
        return "estimated" if self.area is not None else "unmeasurable"


@dataclass(frozen=True)
class ReportRow:
    id: str
    label: str
    method: str
    points: int
    measurement: Measurement
    views: tuple[str, ...] = ()


@dataclass(frozen=True)
class MethodTotal:
    method: str
    area: float | None
    measured: int
    count: int


@dataclass(frozen=True)
class ClassTotal:
    label: str
    methods: tuple[MethodTotal, ...]


@dataclass(frozen=True)
class ClassShot:
    label: str
    method: str
    image: str
    color: tuple[float, float, float]


@dataclass(frozen=True)
class ElementGallery:
    overview: str | None
    shots: tuple[ClassShot, ...]
    cloud: str | None


METHOD_ORDER = ("vision", "geometry", "cluster")
SCREEN_W, SCREEN_H = 640, 420
CAPTION_H = 32
SCREENSHOT_POINTS = 20_000
INCLUDED_CLOUD = "included.pcd"


def _supported_area(vertices, triangles, edge_limit, *, support_vertices=None):
    a, b, c = np.moveaxis(vertices[triangles], 1, 0)
    ab, ac, bc = b - a, c - a, c - b
    limit_sq = np.nextafter(edge_limit**2, np.inf)
    keep = np.ones(len(triangles), dtype=bool)
    for delta in (ab, ac, bc):
        keep &= np.einsum("ij,ij->i", delta, delta) <= limit_sq
    if support_vertices is not None:
        # A short projected edge may still span a larger gap in the scan.
        p, q, r = np.moveaxis(support_vertices[triangles], 1, 0)
        for delta in (q - p, r - p, r - q):
            keep &= np.einsum("ij,ij->i", delta, delta) <= limit_sq
    if vertices.shape[1] == 2:
        areas = np.abs(ab[keep, 0] * ac[keep, 1] - ab[keep, 1] * ac[keep, 0]) / 2
    else:
        areas = np.linalg.norm(np.cross(ab[keep], ac[keep]), axis=1) / 2
    useful = areas > np.finfo(float).eps * limit_sq
    return float(areas[useful].sum()) if np.count_nonzero(useful) >= 3 else None


def _fast_sample(points, edge, budget):
    """Keep representatives of the consolidated scan without moving them again."""
    count = len(points)
    if count <= budget:
        return slice(None), count, edge / 8
    origin = points.min(axis=0)
    for divisor in FAST_VOXEL_DIVISORS:
        voxel = edge / divisor
        cells = np.floor((points - origin) / voxel)
        _, indices = np.unique(cells, axis=0, return_index=True)
        count = len(indices)
        if count <= budget:
            return indices, count, voxel
    return None, count, voxel


def estimate_area(cloud, settings):
    """Measure locally supported triangles, without extrapolating unseen surfaces."""
    edge = settings.max_edge
    if len(cloud.points) < 8:
        return Measurement(None, "none", "Fewer than eight points")
    # Keep the working element intact. An analysis voxel smaller than the gap
    # threshold limits oversampling without conflating the two GUI controls.
    sample = cloud.voxel_down_sample(edge / 8)
    points = np.asarray(sample.points)
    if len(points) < 8 or not np.isfinite(points).all():
        return Measurement(None, "none", "Insufficient finite surface samples after consolidation")
    centered = points - points.mean(axis=0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    local = centered @ basis
    if np.ptp(local[:, 1]) < edge / 8:
        return Measurement(None, "none", "Samples are effectively collinear at this resolution")
    depth = np.abs(local[:, 0] - np.median(local[:, 0]))
    planar = np.quantile(depth, 0.95) <= edge / 8
    estimator = "planar triangulation" if planar else "local 3D ball pivoting"
    fast = settings.mode == "Fast"
    detail = ""
    support = None
    if planar:
        mask = depth <= edge / 4
        if fast:
            surface, unique = np.unique(local[mask, 1:], axis=0, return_index=True)
            support = points[mask][unique]
        else:
            surface = np.unique(local[mask, 1:], axis=0)
    if fast:
        candidates = support if planar else points
        budget = FAST_PLANAR_BUDGET if planar else FAST_3D_BUDGET
        keep, count, voxel = _fast_sample(candidates, edge, budget)
        if keep is None:
            return Measurement(
                None, estimator,
                f"Fast budget exceeded ({count:,} samples at voxel {voxel:.4g}; limit {budget:,}). "
                "Use Detailed or split the element.",
            )
        if count < len(candidates):
            detail = f"Fast thinning: {len(candidates):,} → {count:,} samples (voxel {voxel:.4g} cloud units)"
        if planar:
            surface, support = surface[keep], support[keep]
        elif count < len(points):
            points = points[keep]
            sample = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))

    sample_count = len(surface) if planar else len(points)

    def failure(reason):
        message = "; ".join(part for part in (detail, reason) if part)
        if fast:
            message += ". Try Detailed."
        return Measurement(None, estimator, message, sample_count)

    if planar:
        if sample_count < 3:
            return failure("Too few samples for planar triangulation")
        try:
            triangles = Delaunay(surface).simplices
        except QhullError:
            return failure("Samples do not support a planar surface")
        area = _supported_area(surface, triangles, edge, support_vertices=support)
    else:
        # Analyze only points with local surface support. Using a bounded search
        # radius avoids normals being estimated from a distant, unrelated patch.
        if len(points) < 8:
            return failure("Too few samples for 3D reconstruction")
        sample.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=edge, max_nn=24))
        try:
            sample.orient_normals_consistent_tangent_plane(min(12, len(points) - 1))
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                sample, o3d.utility.DoubleVector([edge / 3, edge / 2]),
            )
        except RuntimeError:
            return failure("Could not reconstruct a locally supported 3D surface")
        area = _supported_area(np.asarray(mesh.vertices), np.asarray(mesh.triangles), edge)
    if area is None:
        return failure("Too few triangles within the maximum edge length")
    scale = settings.meters_per_unit if settings.meters_per_unit is not None else 1.0
    scaled = area * scale * scale
    if not np.isfinite(scaled) or scaled <= 0:
        return Measurement(None, estimator, "Area is outside the numeric range at this scale")
    return Measurement(scaled, estimator, detail, sample_count)


def _method_subtotals(rows):
    methods = {}
    for row in rows:
        methods.setdefault(row.method, []).append(row.measurement.area)
    for method, all_areas in sorted(methods.items()):
        areas = [area for area in all_areas if area is not None]
        yield method, sum(areas) if areas else None, len(areas), len(all_areas)


def _method_rank(method):
    try:
        return METHOD_ORDER.index(method)
    except ValueError:
        return len(METHOD_ORDER)


def present_methods(rows):
    found = {row.method for row in rows}
    ordered = [method for method in METHOD_ORDER if method in found]
    ordered.extend(sorted(found - set(ordered)))
    return tuple(ordered)


def class_totals(rows):
    """Sum measurable rows by class label and method. Missing areas stay in the count."""
    methods = present_methods(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(row.label, {}).setdefault(row.method, []).append(row.measurement.area)
    totals = []
    for label in sorted(grouped, key=lambda name: (name.casefold(), name)):
        per_method = []
        for method in methods:
            areas = grouped[label].get(method, [])
            measured = [area for area in areas if area is not None]
            per_method.append(MethodTotal(
                method, sum(measured) if measured else None, len(measured), len(areas),
            ))
        totals.append(ClassTotal(label, tuple(per_method)))
    return methods, tuple(totals)


def single_method_total(rows):
    """Overall area when every row uses one method. None when methods must stay separate."""
    methods = present_methods(rows)
    if len(methods) != 1 or not rows:
        return None
    areas = [row.measurement.area for row in rows if row.measurement.area is not None]
    return methods[0], sum(areas) if areas else None, len(areas), len(rows)


def _asset_slug(text):
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return slug or "element"


def class_asset_name(method, label, used):
    stem = f"class_{_asset_slug(method)}_{_asset_slug(label)}"
    name = f"{stem}.png"
    suffix = 2
    while name in used:
        name = f"{stem}_{suffix}.png"
        suffix += 1
    used.add(name)
    return name


def class_color(label, method):
    """Stable class hue. Geometry is a darker shade; cluster sits between the two."""
    digest = 0
    for char in str(label).casefold():
        digest = (digest * 33 + ord(char)) & 0xFFFFFFFF
    hue = (digest % 360) / 360.0
    value = {"geometry": 0.52, "cluster": 0.72}.get(method, 0.96)
    red, green, blue = hsv_to_rgb(hue, 0.62, value)
    return (red, green, blue)


def _bgr(color):
    red, green, blue = color
    return np.rint(np.array((blue, green, red)) * 255).astype(np.uint8)


def _css_rgb(color):
    red, green, blue = (int(round(channel * 255)) for channel in color)
    return f"rgb({red}, {green}, {blue})"


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    return vector / norm


def _view_axes(centered, up):
    up_vector = None if up is None else _unit(up)
    if up_vector is not None and len(centered):
        horizontal = centered - np.outer(centered @ up_vector, up_vector)
        spread = np.linalg.norm(horizontal, axis=1).max() if len(horizontal) else 0.0
        if spread > 1e-8:
            _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
            right = _unit(vt[0] - up_vector * (vt[0] @ up_vector))
            forward = None if right is None else _unit(np.cross(up_vector, right))
            gaze = None if forward is None else _unit(0.55 * right + 0.35 * forward + 0.75 * up_vector)
            screen_x = None if gaze is None else _unit(np.cross(up_vector, gaze))
            if screen_x is None and right is not None:
                screen_x = right
            screen_y = None if gaze is None or screen_x is None else _unit(np.cross(gaze, screen_x))
            if gaze is not None and screen_x is not None and screen_y is not None:
                return screen_x, screen_y, gaze
    if len(centered) < 2:
        return np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    screen_x = vt[0]
    screen_y = vt[1] if len(vt) > 1 else np.array((0.0, 1.0, 0.0))
    gaze = _unit(np.cross(screen_x, screen_y))
    if gaze is None:
        gaze = np.array((0.0, 0.0, 1.0))
    return screen_x, screen_y, gaze


def _sample_points(points, limit=SCREENSHOT_POINTS):
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) <= limit:
        return finite
    return finite[::max(1, int(np.ceil(len(finite) / limit)))]


def _fit_frame(samples, up):
    stacked = np.vstack([sample for sample in samples if len(sample)])
    center = np.median(stacked, axis=0)
    centered = stacked - center
    screen_x, screen_y, gaze = _view_axes(centered, up)
    xy = np.column_stack((centered @ screen_x, centered @ screen_y))
    lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return center, screen_x, screen_y, gaze, lo - span * 0.08, hi + span * 0.08


def _project(points, frame):
    center, screen_x, screen_y, gaze, lo, hi = frame
    centered = points - center
    xy = np.column_stack((centered @ screen_x, centered @ screen_y))
    depth = centered @ gaze
    span = np.maximum(hi - lo, 1e-9)
    scale = min((SCREEN_W - 48) / span[0], (SCREEN_H - 48) / span[1])
    pixels = (xy - (hi + lo) / 2) * np.array((scale, -scale)) + np.array((SCREEN_W / 2, SCREEN_H / 2))
    return pixels, depth


def _splat(canvas, zbuf, pixels, depth, color, radius):
    if len(pixels) == 0:
        return
    origin_u = np.rint(pixels[:, 0]).astype(np.int32)
    origin_v = np.rint(pixels[:, 1]).astype(np.int32)
    painted = _bgr(color)
    height, width = zbuf.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            u = origin_u + dx
            v = origin_v + dy
            keep = (u >= 0) & (v >= 0) & (u < width) & (v < height) & np.isfinite(depth)
            if not np.any(keep):
                continue
            uk, vk, zk = u[keep], v[keep], depth[keep]
            order = np.argsort(-zk)
            uk, vk, zk = uk[order], vk[order], zk[order]
            _, first = np.unique(vk.astype(np.int64) * width + uk.astype(np.int64), return_index=True)
            uk, vk, zk = uk[first], vk[first], zk[first]
            closer = zk > zbuf[vk, uk]
            zbuf[vk[closer], uk[closer]] = zk[closer]
            canvas[vk[closer], uk[closer]] = painted


def _panel(title):
    image = np.full((SCREEN_H + CAPTION_H, SCREEN_W, 3), (28, 20, 15), np.uint8)
    image[:CAPTION_H] = (244, 240, 236)
    cv2.putText(
        image, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (55, 39, 23), 1, cv2.LINE_AA,
    )
    return image


def _write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def _area_caption(area, units):
    if area is None:
        return "no measurable area"
    safe_units = units.replace("²", "^2")
    return f"{area:,.6g} {safe_units}"


def export_element_assets(destination, elements, rows, *, up=None, units=""):
    """Write one overview, one class screenshot per method, and included.pcd."""
    destination = Path(destination)
    folder = destination.parent
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    prepared = []
    chunks, colors = [], []
    for element in elements:
        points = np.asarray(element.cloud.points)
        finite = points[np.isfinite(points).all(axis=1)]
        if len(finite) == 0:
            continue
        sample = _sample_points(finite)
        prepared.append((element.label, element.method, sample))
        paint = np.asarray(class_color(element.label, element.method), dtype=float)
        chunks.append(finite)
        colors.append(np.broadcast_to(paint, (len(finite), 3)).copy())
    if not chunks:
        raise ValueError("Included elements have no points to export")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.vstack(chunks))
    cloud.colors = o3d.utility.Vector3dVector(np.vstack(colors))
    cloud_path = folder / INCLUDED_CLOUD
    if not o3d.io.write_point_cloud(str(cloud_path), cloud):
        raise OSError(f"Could not write point cloud: {cloud_path}")

    frame = _fit_frame([sample for _, _, sample in prepared], up)
    projected = [
        (label, method, *_project(sample, frame)) for label, method, sample in prepared
    ]
    methods = []
    for _, method, _, _ in projected:
        if method not in methods:
            methods.append(method)
    methods.sort(key=_method_rank)
    context = (0.38, 0.36, 0.34)

    def paint_method(method):
        panel = _panel(method)
        canvas = panel[CAPTION_H:]
        zbuf = np.full(canvas.shape[:2], -np.inf)
        for label, item_method, pixels, depth in projected:
            if item_method != method:
                continue
            _splat(canvas, zbuf, pixels, depth, class_color(label, item_method), 1)
        return panel

    panels = [paint_method(method) for method in methods]
    gap = np.full((panels[0].shape[0], 8, 3), (244, 240, 236), np.uint8)
    overview_image = panels[0]
    for panel in panels[1:]:
        overview_image = np.concatenate((overview_image, gap, panel), axis=1)
    _write_png(assets / "overview.png", overview_image)

    _, totals = class_totals(rows)
    by_class = {
        (total.label, item.method): item
        for total in totals
        for item in total.methods
        if item.count
    }
    used = {"overview.png"}
    shots = []
    labels = sorted({label for label, _, _, _ in projected}, key=lambda name: (name.casefold(), name))
    for label in labels:
        for method in methods:
            members = [
                (pixels, depth) for item_label, item_method, pixels, depth in projected
                if item_label == label and item_method == method
            ]
            if not members:
                continue
            total = by_class.get((label, method))
            area = None if total is None else total.area
            filename = class_asset_name(method, label, used)
            panel = _panel(f"{label} | {method} | {_area_caption(area, units)}")
            canvas = panel[CAPTION_H:]
            zbuf = np.full(canvas.shape[:2], -np.inf)
            for item_label, item_method, pixels, depth in projected:
                if item_label == label and item_method == method:
                    continue
                _splat(canvas, zbuf, pixels, depth, context, 0)
            zbuf[:] = -np.inf
            for pixels, depth in members:
                _splat(canvas, zbuf, pixels, depth, class_color(label, method), 1)
            _write_png(assets / filename, panel)
            shots.append(ClassShot(
                label, method, quote(f"assets/{filename}", safe="/"), class_color(label, method),
            ))
    return ElementGallery(
        quote("assets/overview.png", safe="/"), tuple(shots), INCLUDED_CLOUD,
    )


def _write_camera_section(file, camera):
    def gap_cells(gap):
        if gap is None:
            return "<td>—</td>" * 3
        return (f"<td>{gap.poses:,}</td><td>{gap.local_photos:,} local / {gap.usable_photos:,} usable</td>"
                f"<td>{escape(gap.availability)}</td>")

    file.write("<h2>Camera trajectory and coverage</h2>\n")
    file.write("<p>Spacing is measured along the 3D COLMAP path. It does not evaluate photo quality or overlap.</p>\n")
    file.write("<p>Between-frame counts exclude both endpoints. Usable photos have a pose and a local "
               "YOLO-compatible file. In per-frame analysis, gaps are measured from the previous listed frame with a pose.</p>\n")
    for note in camera.notes:
        file.write(f"<p>{escape(note)}</p>\n")
    if camera.plot:
        file.write(f'<figure><img src="{escape(camera.plot)}" alt="Global camera trajectory on the source point cloud and distance strip"></figure>\n')
    if camera.missing_count is not None:
        file.write(f"<p>{camera.missing_count:,} COLMAP poses have no local image.</p>\n")
    if camera.coverage is not None:
        coverage = camera.coverage
        file.write("<p>Before: " + escape(coverage.summary(coverage.before)) + "<br>After: "
                   + escape(coverage.summary(coverage.after)) + "</p>\n")
        for label, gaps in (("Before", coverage.before), ("After", coverage.after)):
            file.write(f"<details><summary>{label}: gaps including range edges</summary>"
                       '<div class="frame"><table><thead><tr><th>From</th><th>To</th>'
                       '<th>Distance (native units)</th><th>Poses between</th><th>Photos between</th>'
                       '<th>Availability</th></tr></thead><tbody>\n')
            for left, right, distance in gaps:
                details = gap_cells(camera.coverage_gaps.get((left, right)))
                file.write(f"<tr><td>{escape(left)}</td><td>{escape(right)}</td><td>{distance:.3f}</td>{details}</tr>\n")
            file.write("</tbody></table></div></details>\n")
    if camera.analysis:
        frames = camera.analysis
        planned = sum(frame.planned for frame in frames)
        processed = sum(frame.detections is not None for frame in frames)
        zero = sum(frame.detections == 0 for frame in frames)
        fused = sum(frame.fused for frame in frames)
        file.write(f"<p>{planned} planned · {processed} recorded by YOLO ({zero} with zero detections) · "
                   f"{fused} contributed to fusion.</p>\n")
        file.write('<details><summary>Per-frame analysis status</summary><div class="frame"><table>'
                   '<thead><tr><th>Frame</th><th>Current plan</th><th>Cumulative distance (native units)</th>'
                   '<th>Previous-frame gap (native units)</th><th>Poses between</th><th>Photos between</th><th>Availability</th>'
                   '<th>YOLO</th><th>Contributed to fusion</th></tr></thead><tbody>\n')
        anchors = {view.name: view.anchor for view in camera.views}
        for frame in frames:
            path = f"{frame.distance:.3f}" if frame.distance is not None else "—"
            pick = "Manual" if frame.manual else "Auto" if frame.planned else "Not planned"
            name = escape(frame.name)
            if frame.name in anchors:
                name = f'<a href="#{escape(anchors[frame.name])}">{name}</a>'
            gap = frame.previous_gap
            previous = f"{escape(gap.start)} → {gap.distance:.3f}" if gap is not None else "—"
            file.write(f"<tr><td>{name}</td><td>{pick}</td><td>{path}</td><td>{previous}</td>{gap_cells(gap)}"
                       f"<td>{escape(frame.yolo_status)}</td><td>{'Yes' if frame.fused else 'No'}</td></tr>\n")
        file.write("</tbody></table></div></details>\n")
    if camera.views:
        file.write("<h2>Camera view gallery</h2>\n<p>Renders show the aligned source cloud from each photo’s "
                   "COLMAP camera. They are not segmentation overlays. Changing the frame plan alone does "
                   "not change the areas or the existing fusion.</p>\n")
    for view in camera.views:
        file.write(f'<section class="view" id="{escape(view.anchor)}"><h3>{escape(view.name)}</h3>\n')
        along = f" · {view.distance:.3f} native units along path" if view.distance is not None else ""
        file.write(f"<p>{escape(' · '.join(view.roles))}{along}</p><div class=\"pair\">\n")
        for caption, url in (("Original photo", view.photo), ("Matched source-cloud render", view.cloud)):
            if url is not None:
                file.write(f'<figure><a href="{escape(url)}"><img loading="lazy" src="{escape(url)}" '
                           f'alt="{caption} for {escape(view.name)}"></a><figcaption>{caption}</figcaption></figure>\n')
        file.write(f"</div><p>{escape(view.note)}</p></section>\n")


def _write_html(file, rows, settings, metadata, camera, gallery=None):
    def td(value):
        return f"<td>{escape(str(value))}</td>"

    def number(value):
        return "—" if value is None else f"{value:,.6g}"

    def row_status(result):
        return f"{result.status}: {result.detail}" if result.detail else result.status

    file.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Point-cloud surface area report</title>
<style>
body {font: 16px system-ui, sans-serif; color: #17283b; background: #f0f4f8; margin: 0;}
main {max-width: 90rem; margin: 2rem auto; padding: 0 1.5rem;}
h1 {margin-bottom: .4rem} h2 {margin-top: 2rem} p {max-width: 75ch; line-height: 1.5;}
.frame {overflow-x: auto; border: 1px solid #c9d6e4; border-radius: .6rem;}
table {border-collapse: collapse; width: 100%; background: white; font-variant-numeric: tabular-nums;}
td, th {padding: .6rem .8rem; text-align: left; vertical-align: top;}
thead {background: #18374e; color: white;} tbody tr:nth-child(even) {background: #eaf1f7;}
dt {font-weight: 600;} dd {margin: 0 0 .4rem; overflow-wrap: anywhere;}
figure {margin: .5rem 0;} img {display: block; max-width: 100%; height: auto; border-radius: .35rem;}
.pair {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr)); gap: 1rem;}
.view {padding: .6rem 1rem; margin-bottom: 1rem; background: white; border-radius: .6rem;}
.view h3 {margin: .5rem 0;} details {margin: .5rem 0;}
.legend {list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: .8rem 1.2rem;}
@media print {body {background: white;} tr, .view {break-inside: avoid;}}
.legend li {display: flex; align-items: center; gap: .4rem;}
.swatch {width: .9rem; height: .9rem; border-radius: .2rem; display: inline-block;}
</style><main>""")
    if not rows and camera is not None:
        file.write("<h1>Point-cloud camera analysis</h1><p>No surface-area measurements are included.</p><dl>")
        for name, value in metadata.items():
            file.write(f"<dt>{escape(str(name))}</dt><dd>{escape(str(value))}</dd>\n")
        file.write("</dl>")
        _write_camera_section(file, camera)
        file.write("</main></html>\n")
        return
    file.write("""<h1>Point-cloud surface area report</h1>
<p>Estimated observed surface only. No full-size extrapolation or intentional infill.
Gaps smaller than the configured maximum edge can be bridged at this sampling resolution.</p>
<dl>""")
    info = {
        "Area units": settings.units,
        "Area mode": settings.mode,
        "Maximum triangle edge (cloud units)": settings.max_edge,
        "Meters per cloud unit": settings.meters_per_unit if settings.meters_per_unit is not None else "Unconfirmed",
        **metadata,
    }
    for name, value in info.items():
        file.write(f"<dt>{escape(str(name))}</dt><dd>{escape(str(value))}</dd>\n")
    file.write("</dl>\n")
    methods, totals = class_totals(rows)
    single = single_method_total(rows)
    if single is not None:
        method, area, measured, count = single
        file.write("<h2>Overall observed area</h2>\n")
        file.write(
            f"<p><strong>{number(area)}</strong> {escape(settings.units)} from {measured} of {count} "
            f"measurable elements ({escape(method)}). This total sums measurable element rows. "
            "Overlapping elements can be counted twice.</p>\n"
        )
        file.write("<h2>Class totals</h2>\n<div class=\"frame\"><table><thead><tr>"
                   "<th>Class</th><th>Measured elements</th><th>Observed area</th><th>Units</th>"
                   "</tr></thead><tbody>\n")
        for total in totals:
            item = total.methods[0]
            file.write("<tr>" + "".join(map(td, (
                total.label, f"{item.measured} of {item.count}", number(item.area), settings.units,
            ))) + "</tr>\n")
        file.write("</tbody></table></div>\n")
    else:
        file.write("<h2>Class comparison</h2>\n")
        file.write(
            "<p>Each column sums measurable element rows of that method. Overlapping elements within a "
            "method can be counted twice. Separate methods can describe the same surfaces, so their areas "
            f"are not added together. Areas are in {escape(settings.units)}.</p>\n"
        )
        headers = ["<th>Class</th>"]
        for method in methods:
            headers.append(f"<th>{escape(method)} elements</th><th>{escape(method)} area</th>")
        file.write("<div class=\"frame\"><table><thead><tr>" + "".join(headers) + "</tr></thead><tbody>\n")
        for total in totals:
            cells = [td(total.label)]
            for item in total.methods:
                if item.count:
                    cells.append(td(f"{item.measured} of {item.count}"))
                    cells.append(td(number(item.area)))
                else:
                    cells.append(td("—"))
                    cells.append(td("—"))
            file.write("<tr>" + "".join(cells) + "</tr>\n")
        file.write("</tbody></table></div>\n<h2>Method subtotals</h2>\n")
        file.write(
            "<p>Subtotals sum measurable element rows; overlapping elements within a method can be counted twice. "
            "No grand total is calculated because separate methods can describe the same surfaces.</p>\n"
        )
        file.write("<div class=\"frame\"><table><thead><tr><th>Method</th><th>Measured elements</th>"
                   "<th>Observed area</th><th>Units</th></tr></thead><tbody>\n")
        for method, area, measured, count in _method_subtotals(rows):
            file.write("<tr>" + "".join(map(td, (
                method, f"{measured} of {count}", number(area), settings.units,
            ))) + "</tr>\n")
        file.write("</tbody></table></div>\n")
    shots = {}
    if gallery is not None:
        if gallery.overview:
            file.write("<h2>Included elements</h2>\n<p>Points are colored by class. ")
            if len(methods) > 1:
                file.write(
                    "Each panel uses the same frame. Geometry is a darker shade of its class color. "
                )
            if gallery.cloud:
                file.write(
                    f'<a href="{escape(gallery.cloud)}">included.pcd</a> contains these elements only, '
                    "not the full source scan."
                )
            file.write("</p>\n")
            file.write(
                f'<figure><img src="{escape(gallery.overview)}" alt="Included elements colored by class">'
                "</figure>\n"
            )
            if gallery.shots:
                file.write('<ul class="legend">\n')
                for shot in gallery.shots:
                    file.write(
                        f'<li><span class="swatch" style="background: {_css_rgb(shot.color)}"></span>'
                        f"{escape(shot.label)} · {escape(shot.method)}</li>\n"
                    )
                file.write("</ul>\n")
        shots = {(shot.label, shot.method): shot for shot in gallery.shots}
    file.write("<h2>Classes</h2>\n")
    for total in totals:
        file.write(f'<section class="view" id="class-{escape(_asset_slug(total.label))}">'
                   f"<h3>{escape(total.label)}</h3>\n<p>")
        bits = []
        for item in total.methods:
            if not item.count:
                continue
            bits.append(
                f"{escape(item.method)}: {number(item.area)} {escape(settings.units)} "
                f"({item.measured} of {item.count})"
            )
        file.write(" · ".join(bits) + "</p>\n")
        figures = [shots[total.label, item.method] for item in total.methods if (total.label, item.method) in shots]
        if figures:
            file.write('<div class="pair">\n')
            for shot in figures:
                file.write(
                    f'<figure><a href="{escape(shot.image)}"><img loading="lazy" src="{escape(shot.image)}" '
                    f'alt="{escape(shot.label)} {escape(shot.method)} point cloud"></a>'
                    f"<figcaption>{escape(shot.method)}</figcaption></figure>\n"
                )
            file.write("</div>\n")
        file.write('<div class="frame"><table><thead><tr><th>Element ID</th><th>Method</th><th>Points</th>'
                   "<th>Observed area</th><th>Status</th></tr></thead><tbody>\n")
        members = sorted(
            (row for row in rows if row.label == total.label),
            key=lambda row: (_method_rank(row.method), row.id),
        )
        for row in members:
            file.write("<tr>" + "".join(map(td, (
                row.id, row.method, f"{row.points:,}", number(row.measurement.area), row_status(row.measurement),
            ))) + "</tr>\n")
        file.write("</tbody></table></div></section>\n")
    file.write("<details><summary>All element rows</summary>\n<div class=\"frame\"><table><thead><tr>"
               "<th>Element ID</th><th>Class</th><th>Method</th><th>Points</th><th>Observed area</th>"
               "<th>Units</th><th>Status</th><th>Estimator</th><th>Contributing views</th>"
               "</tr></thead><tbody>\n")
    anchors = {view.name: view.anchor for view in camera.views} if camera is not None else {}
    for row in rows:
        result = row.measurement
        values = (row.id, row.label, row.method, f"{row.points:,}", number(result.area),
                  settings.units, row_status(result), result.estimator)
        views = ", ".join(
            f'<a href="#{escape(anchors[view])}">{escape(view)}</a>' if view in anchors else escape(view)
            for view in row.views
        ) or "—"
        file.write("<tr>" + "".join(map(td, values)) + f"<td>{views}</td></tr>\n")
    file.write("</tbody></table></div></details>\n")
    if camera is not None:
        _write_camera_section(file, camera)
    file.write("</main></html>\n")


def _write_csv(file, rows, settings):
    writer = csv.writer(file)
    writer.writerow((
        "element_id", "class", "method", "point_count", "observed_area", "units", "status",
        "estimator", "detail", "contributing_views", "max_edge_cloud_units", "meters_per_cloud_unit",
        "area_mode",
    ))
    for row in rows:
        result = row.measurement
        writer.writerow((
            row.id, row.label, row.method, row.points, result.area, settings.units, result.status,
            result.estimator, result.detail, "; ".join(row.views), settings.max_edge, settings.meters_per_unit,
            settings.mode,
        ))


def report_pack_path(path):
    """Folder name for one export. A chosen .html or .csv name becomes that folder."""
    path = Path(path)
    if path.suffix.lower() in {".html", ".htm", ".csv"}:
        path = path.with_suffix("")
    return path


def publish_report_directory(directory, fill):
    """Replace one report folder. fill(staging) writes report.html and any assets/ inside it."""
    directory = Path(directory)
    if directory.suffix:
        raise ValueError("Choose a report folder name without a file extension")
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"Report folder path is a file: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    backup = directory.with_name(f".{directory.name}.previous")
    try:
        fill(staging)
        if backup.exists():
            shutil.rmtree(backup)
        if directory.exists():
            directory.rename(backup)
        try:
            staging.rename(directory)
        except Exception:
            if backup.exists() and not directory.exists():
                backup.rename(directory)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return directory


def write_report(destination, rows, settings, metadata=None, *, camera=None, include_csv=True, gallery=None):
    """Write HTML and, by default, a sibling CSV from the same snapshot."""
    rows = list(rows)
    destination = Path(destination)
    html = destination.with_suffix(".html")
    csv_path = destination.with_suffix(".csv")
    html.parent.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        targets = [(html, _write_html, (metadata or {}, camera, gallery), "utf-8")]
        if include_csv:
            targets.append((csv_path, _write_csv, (), "utf-8-sig"))
        for path, writer, args, encoding in targets:
            with NamedTemporaryFile(
                mode="w", encoding=encoding, newline="", dir=path.parent, delete=False,
            ) as file:
                staged.append((Path(file.name), path))
                writer(file, rows, settings, *args)
        for temp, path in staged:
            os.replace(temp, path)
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)
    return html, csv_path if include_csv else None
