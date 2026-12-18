"""Observed surface-area estimation and element report exports."""

import csv
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def _write_html(file, rows, settings, metadata, camera):
    def td(value):
        return f"<td>{escape(str(value))}</td>"

    def number(value):
        return "—" if value is None else f"{value:,.6g}"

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
@media print {body {background: white;} tr {break-inside: avoid;}}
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
    file.write("""</dl><h2>Method subtotals</h2>
<p>Subtotals sum measurable element rows; overlapping elements within a method can be counted twice.
No grand total is calculated because separate methods can describe the same surfaces.</p>
<div class="frame"><table><thead><tr><th>Method</th><th>Measured elements</th>
<th>Observed area</th><th>Units</th></tr></thead><tbody>\n""")
    for method, area, measured, count in _method_subtotals(rows):
        file.write("<tr>" + "".join(map(td, (method, f"{measured} of {count}", number(area), settings.units))) + "</tr>\n")
    file.write("""</tbody></table></div><h2>Elements</h2>
<div class="frame"><table><thead><tr>
<th>Element ID</th><th>Class</th><th>Method</th><th>Points</th><th>Observed area</th>
<th>Units</th><th>Status</th><th>Estimator</th><th>Contributing views</th>
</tr></thead><tbody>\n""")
    anchors = {view.name: view.anchor for view in camera.views} if camera is not None else {}
    for row in rows:
        result = row.measurement
        status = f"{result.status}: {result.detail}" if result.detail else result.status
        values = (row.id, row.label, row.method, f"{row.points:,}", number(result.area),
                  settings.units, status, result.estimator)
        views = ", ".join(
            f'<a href="#{escape(anchors[view])}">{escape(view)}</a>' if view in anchors else escape(view)
            for view in row.views
        ) or "—"
        file.write("<tr>" + "".join(map(td, values)) + f"<td>{views}</td></tr>\n")
    file.write("</tbody></table></div>\n")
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


def write_report(destination, rows, settings, metadata=None, *, camera=None, include_csv=True):
    """Write HTML and, by default, a sibling CSV from the same snapshot."""
    rows = list(rows)
    destination = Path(destination)
    html = destination.with_suffix(".html")
    csv_path = destination.with_suffix(".csv")
    html.parent.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        targets = [(html, _write_html, (metadata or {}, camera), "utf-8")]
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
