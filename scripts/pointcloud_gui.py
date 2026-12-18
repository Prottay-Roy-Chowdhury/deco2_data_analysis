"""Open3D desktop app for reviewing and measuring point-cloud elements."""

import argparse
import json
import logging
import math
import re
from collections import Counter
from colorsys import hsv_to_rgb
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering
from pointcloud_crop import crop_box, fit_crop_box, save_crop
from pointcloud_geometry import (
    GeometrySettings,
    calibrated_up,
    cluster_indices,
    manual_up,
    segment_structure,
)
from pointcloud_report import (
    AREA_MODES,
    AreaSettings,
    ReportRow,
    estimate_area,
    export_element_assets,
    publish_report_directory,
    report_pack_path,
    write_report,
)
from pointcloud_splats import OUTPUT as SPLAT_OUTPUT
from pointcloud_splats import convert_loaded, crop_path_for, start_preview
from pointcloud_trajectory import (
    CameraReview,
    camera_gaps,
    export_camera_assets,
    frame_analysis,
    load_camera_review,
    natural_key,
    resolve_colmap_folder,
    resolve_colmap_model_file,
    plan_coverage,
    plan_library_coverage,
    sample_map_cloud,
    trajectory_plot,
    yolo_command,
)
from pointcloud_vision_run import run_vision

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "PCD" / "all_raw_points.pcd"
FUSION = ROOT / "outputs" / "irish_demo" / "pointcloud_extract" / "fusion.json"
LAST_FUSION = ROOT / "outputs" / "irish_demo" / "last_fusion.json"
WORKING_CLOUDS = ROOT / "outputs" / "irish_demo" / "working_clouds"
REPORTS = ROOT / "outputs" / "irish_demo" / "reports"
CROP_WIREFRAME = "crop-box-preview"
COLORS = (
    (0.32, 0.79, 0.96),
    (0.87, 0.49, 0.96),
    (0.35, 0.90, 0.59),
    (0.98, 0.48, 0.38),
    (0.97, 0.70, 0.38),
    (0.61, 0.66, 0.98),
)
CLUSTER_NOISE_COLOR = (0.53, 0.56, 0.60)


def cluster_color(index):
    """Space successive cluster hues around the color wheel without a short palette cycle."""
    hue = (0.56 + index * 0.618033988749895) % 1.0
    return hsv_to_rgb(hue, 0.62, 0.98)


@dataclass
class Element:
    id: str
    label: str
    method: str
    cloud: o3d.geometry.PointCloud
    views: tuple[str, ...] = ()
    included: bool = True
    color: tuple[float, float, float] | None = None


def read_cloud(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Point cloud not found: {path}")
    cloud = o3d.io.read_point_cloud(str(path), remove_nan_points=True, remove_infinite_points=True)
    if not cloud.has_points():
        raise ValueError(f"No finite points in {path}")
    return cloud


def write_working_cloud(cloud, path, source_path=None):
    """Write the in-memory working cloud to a new PCD. Never overwrite the loaded source."""
    path = Path(path)
    if path.suffix.lower() != ".pcd":
        path = path.with_suffix(".pcd")
    if cloud is None or not cloud.has_points():
        raise ValueError("Working cloud has no points to save")
    if source_path is not None and path.resolve() == Path(source_path).resolve():
        raise ValueError("Choose a new file; the original source cloud is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(f"Could not write point cloud: {path}")
    return path.resolve()


SNAPSHOT_NAME = re.compile(r".+_\d{8}_\d{6}_\d+\.pcd$", re.IGNORECASE)


def working_snapshot_path(source_path, folder=WORKING_CLOUDS):
    stem = Path(source_path).stem if source_path else "working"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return Path(folder) / f"{stem}_{stamp}.pcd"


def prune_working_snapshots(keep=None, folder=WORKING_CLOUDS):
    """Delete automatic vision snapshots. A cloud saved under another name stays."""
    folder = Path(folder)
    if not folder.is_dir():
        return ()
    keep_path = None if keep is None else Path(keep).resolve()
    removed = []
    for path in list(folder.iterdir()):
        if not path.is_file() or SNAPSHOT_NAME.fullmatch(path.name) is None:
            continue
        if keep_path is not None and path.resolve() == keep_path:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        removed.append(path)
    return tuple(removed)


def load_vision(path, source):
    path = path.resolve()
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    recorded_source = Path(manifest["pcd"])
    if not recorded_source.is_absolute():
        recorded_source = ROOT / recorded_source
    if recorded_source.resolve() != source.resolve():
        raise ValueError("Vision results were generated from a different source cloud")
    elements = []
    seen = set()
    for obj in manifest["objects"]:
        name = obj["name"]
        if name in seen:
            raise ValueError(f"Duplicate element name in fusion manifest: {name}")
        seen.add(name)
        pcd = obj.get("pcd_path")
        if pcd is None and manifest.get("version", 1) == 1:
            # Legacy manifest: per-instance files were optional.
            legacy = path.parent / "instances" / f"{name}.pcd"
            if legacy.is_file():
                pcd = legacy
        if pcd is not None:
            cloud = read_cloud(path.parent / pcd)
            if len(cloud.points) != obj["unique_points"]:
                raise ValueError(f"Point count does not match the manifest for {name}")
            elements.append(
                Element(f"V:{name}", obj["class"], "vision", cloud, tuple(obj["images"]))
            )
    if manifest["objects"] and not elements:
        raise ValueError("No per-element PCDs; rerun extraction with --save-instances")
    return elements


def load_vision_for_review(path, source, applied_crop, *, require_elements=False):
    """Validate the unmodified result first, then crop the in-memory overlays."""
    elements = load_vision(path, source)
    if require_elements and not elements:
        raise ValueError("No vision elements to load")
    total = len(elements)
    if applied_crop is not None:
        cropped = []
        for element in elements:
            cloud = element.cloud.crop(applied_crop)
            if cloud.has_points():
                cropped.append(replace(element, cloud=cloud))
        elements = cropped
    return elements, total


def vision_load_message(elements, total, applied_crop):
    if applied_crop is not None:
        return f"Applied session crop: {len(elements)}/{total} vision elements inside."
    return f"Loaded {len(elements)} vision elements"


def _resolved_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def fusion_matches_source(fusion, source):
    try:
        manifest = json.loads(Path(fusion).read_text(encoding="utf-8-sig"))
        recorded = _resolved_path(manifest["pcd"])
        return recorded.resolve() == Path(source).resolve()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def remember_fusion(source, fusion, pointer=LAST_FUSION):
    """Record the last successfully loaded fusion for the default scan."""
    source, fusion, pointer = Path(source).resolve(), Path(fusion).resolve(), Path(pointer)
    if source != SOURCE.resolve() or not fusion.is_file():
        return None
    pointer.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pcd": str(source), "fusion": str(fusion)}
    temporary = pointer.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(pointer)
    return pointer


def remembered_fusion(source, pointer=LAST_FUSION):
    pointer = Path(pointer)
    if not pointer.is_file():
        return None
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8-sig"))
        recorded_source = _resolved_path(payload["pcd"])
        fusion = _resolved_path(payload["fusion"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if recorded_source.resolve() != Path(source).resolve() or not fusion.is_file():
        return None
    if not fusion_matches_source(fusion, source):
        return None
    return fusion.resolve()


def resolve_startup_fusion(pcd, explicit=None, default=FUSION, pointer=LAST_FUSION):
    """Choose the fusion manifest for a GUI launch. `--fusion` always wins."""
    if explicit is not None:
        return Path(explicit)
    pcd = Path(pcd).resolve()
    if pcd != SOURCE.resolve():
        return None
    remembered = remembered_fusion(pcd, pointer)
    if remembered is not None:
        return remembered
    default = Path(default)
    return default if default.is_file() else None


def material(color, size=3):
    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.base_color = [*color, 1.0]
    mat.point_size = size
    return mat


def pick_depth(points, transform, x, y, width, height, radius):
    """Depth of the nearest displayed point intersecting a pixel tolerance."""
    nx, ny = 2 * x / width - 1, 1 - 2 * y / height
    # Test the small picking cone in clip space before dividing by w.
    # Use explicit columns to avoid constructing a full homogeneous cloud.
    right, up, depth, perspective = np.asarray(transform)
    w = points @ perspective[:3] + perspective[3]
    deltax = (points @ (right - nx * perspective)[:3] + right[3] - nx * perspective[3]) * (
        width / 2
    )
    deltay = (points @ (up - ny * perspective)[:3] + up[3] - ny * perspective[3]) * (height / 2)
    hits = (w > 0) & (deltax**2 + deltay**2 <= (radius * w) ** 2)
    if not hits.any():
        return np.inf
    z = points[hits] @ depth[:3] + depth[3]
    w = w[hits]
    visible = np.abs(z) <= w
    return np.min(w[visible], initial=np.inf)


class ReviewApp:
    def __init__(self, *, images_txt=None, cameras_txt=None, image_dir=None):
        self.app = gui.Application.instance
        self.window = self.app.create_window("Irish Demo | Point Cloud Review", 1450, 900)
        self.em = self.window.theme.font_size
        self.viewport = gui.SceneWidget()
        self.viewport.scene = rendering.Open3DScene(self.window.renderer)
        self.viewport.scene.set_background([0.06, 0.08, 0.11, 1.0])
        self.viewport.set_on_mouse(self._mouse)
        self.source = self.working = self.source_path = self.vision_path = self.up = None
        self.elements = {}
        self.drawn = {}
        self.context_cloud = None
        self.active = None
        self.rows = []
        self.measured_settings = None
        self.area_cache_settings = None
        self.area_cache = {}
        self.report_page = 0
        self.sort_field = "id"
        self.sort_descending = False
        self.list_ids = []
        self.geometry_run = 0
        self.next_cluster_color = 0
        self.busy = False
        self.closing = False
        self.camera_options = dict(
            images_txt=images_txt, cameras_txt=cameras_txt, image_dir=image_dir
        )
        self.camera_review = None
        self.map_points = None
        self.coverage = None
        self.manual_frames = ()
        self.crop_up = None
        self.vision_crop = None
        self.splat_server = None

        self.status = gui.Label("Open a point cloud to start.")
        self.tabs = gui.TabControl()
        self._build_review_tab()
        self._build_processing_tab()
        self._build_crop_tab()
        self._build_area_tab()
        self._build_trajectory_tab()
        self.window.add_child(self.tabs)
        self.window.add_child(self.viewport)
        self.window.add_child(self.status)
        self.window.set_on_layout(self._layout)
        self.window.set_on_close(self._on_close)

    def _layout(self, _context):
        rect = self.window.content_rect
        panel = min(int(self.em * 37), int(rect.width * 0.52))
        footer = int(1.7 * self.em)
        self.tabs.frame = gui.Rect(rect.x, rect.y, panel, rect.height - footer)
        self.viewport.frame = gui.Rect(
            rect.x + panel, rect.y, rect.width - panel, rect.height - footer
        )
        self.status.frame = gui.Rect(
            rect.x + 8, rect.get_bottom() - footer, rect.width - 16, footer
        )

    def _on_close(self):
        if self.busy:
            self.status.text = "Wait for the current operation to finish before closing."
            return False
        self.closing = True
        self._stop_splat_preview()
        return True

    def _panel(self, title):
        panel = gui.ScrollableVert(6, gui.Margins(10, 10, 10, 10))
        self.tabs.add_tab(title, panel)
        return panel

    @staticmethod
    def _button(text, callback):
        item = gui.Button(text)
        item.set_on_clicked(callback)
        return item

    @staticmethod
    def _checkbox(text, checked, callback):
        item = gui.Checkbox(text)
        item.checked = checked
        item.set_on_checked(callback)
        return item

    @staticmethod
    def _combo(items):
        combo = gui.Combobox()
        for item in items:
            combo.add_item(item)
        return combo

    def _row(self, panel, *widgets):
        row = gui.Horiz(6)
        for widget in widgets:
            row.add_child(widget)
        panel.add_child(row)
        return row

    def _number(self, panel, label, value, integer=False):
        field = gui.NumberEdit(gui.NumberEdit.INT if integer else gui.NumberEdit.DOUBLE)
        if not integer:
            field.decimal_precision = 6
        field.set_preferred_width(int(8 * self.em))
        field.set_value(value)
        self._row(panel, gui.Label(label), field)
        return field

    def _build_review_tab(self):
        tab = self._panel("Review")
        self._row(
            tab,
            self._button(
                "Open cloud",
                lambda: self._choose(
                    "Point cloud", ".pcd .ply .xyz .xyzn .xyzrgb .pts", self.open_source
                ),
            ),
            self._button(
                "Load fusion.json",
                lambda: self._choose("Fusion manifest", ".json", self.open_vision),
            ),
            self._button("Fit view", self._fit_view),
        )
        self.source_info = gui.Label("No cloud loaded")
        tab.add_child(self.source_info)
        self.show_source = self._checkbox("Source / working", True, self._layer_changed)
        self.show_vision = self._checkbox("Vision", True, self._layer_changed)
        self.show_geometry = self._checkbox("Geometry / clusters", True, self._layer_changed)
        self._row(tab, self.show_source, self.show_vision, self.show_geometry)
        self.show_unclassified = self._checkbox("Unclassified", False, self._layer_changed)
        self.isolate = self._checkbox("Isolate selection", False, self._layer_changed)
        self._row(tab, self.show_unclassified, self.isolate)
        tab.add_child(gui.Label("Select from the list or Ctrl+click a visible element."))
        self.elements_list = gui.ListView()
        self.elements_list.set_max_visible_items(17)
        self.elements_list.set_on_selection_changed(self._list_selected)
        tab.add_child(self.elements_list)
        self.selected_info = gui.Label("No element selected")
        tab.add_child(self.selected_info)
        self.include = self._checkbox(
            "Include selected element in report", False, self._set_included
        )
        self.include.enabled = False
        tab.add_child(self.include)
        self._row(
            tab,
            self._button("Include listed", lambda: self._set_many_included(self.list_ids, True)),
            self._button("Exclude all", lambda: self._set_many_included(self.elements, False)),
        )

    def _build_processing_tab(self):
        tab = self._panel("Processing")
        tab.add_child(gui.Label("Cloud tools • distances in native cloud units"))
        self.target = self._combo(["Working cloud", "Selected element"])
        tab.add_child(self.target)
        self.voxel = self._number(tab, "Downsample voxel", 0.06)
        self._row(
            tab,
            self._button("Downsample", self._downsample),
            self._button("Reset working cloud", self._reset_working),
        )
        tab.add_child(self._button("Save working cloud as...", self._choose_working_save))
        tab.add_child(
            gui.Label("Saves a new PCD and switches to it. The original source file is not overwritten.")
        )
        self.neighbors = self._number(tab, "Outlier neighbors", 20, integer=True)
        self.std_ratio = self._number(tab, "Outlier std. ratio", 2)
        tab.add_child(self._button("Remove statistical outliers", self._clean))
        self.cluster_radius = self._number(tab, "DBSCAN radius", 0.18)
        self.cluster_min = self._number(tab, "DBSCAN min. neighbors", 8, integer=True)
        tab.add_child(self._button("Split into clusters (working uses voxel)", self._split))
        tab.add_fixed(12)
        tab.add_child(gui.Label("Geometry proposals • independent of YOLO"))
        self.up_text = gui.TextEdit()
        self.up_text.text_value = "0, 0, 1"
        self._row(
            tab,
            gui.Label("Manual up XYZ"),
            self.up_text,
            self._button("Confirm up", self._confirm_up),
        )
        tab.add_child(
            self._button(
                "Load calibrated IMU JSON",
                lambda: self._choose("IMU configuration", ".json", self._load_imu),
            )
        )
        self.up_info = gui.Label("No up direction confirmed.")
        tab.add_child(self.up_info)
        self.geom_voxel = self._number(tab, "Geometry analysis voxel", 0.06)
        self.plane_distance = self._number(tab, "Plane tolerance", 0.035)
        self.patch_radius = self._number(tab, "Patch split radius", 0.18)
        self.min_patch = self._number(tab, "Minimum patch points", 50, integer=True)
        tab.add_child(self._button("Segment structure", self._segment))

    def _build_crop_tab(self):
        tab = self._panel("Crop box")
        tab.add_child(gui.Label("Keep only points inside a rotated box."))
        self.crop_target = self._combo(
            ["Working cloud + vision", "Working cloud", "Vision elements", "Selected element"]
        )
        tab.add_child(self.crop_target)
        self._row(
            tab,
            self._button("Fit box to target", self._fit_crop),
            self._button("Top view", self._crop_top_view),
        )
        self.crop_center = gui.VectorEdit()
        self.crop_size = gui.VectorEdit()
        self.crop_center.vector_value = [0.0, 0.0, 0.0]
        self.crop_size.vector_value = [1.0, 1.0, 1.0]
        self._row(tab, gui.Label("Center (world XYZ)"), self.crop_center)
        self._row(tab, gui.Label("Box size (local XYZ)"), self.crop_size)
        self.crop_yaw = self._number(tab, "Rotation about up (degrees)", 0)
        self.crop_info = gui.Label("Fit a box first, then adjust the values.")
        tab.add_child(self.crop_info)
        self.crop_preview = self._checkbox(
            "Show box in viewport", False, lambda _: self._refresh_crop_preview()
        )
        self._row(tab, self.crop_preview, self._button("Keep points inside box", self._apply_crop))
        self.crop_reuse_info = gui.Label("Vision crop reuse: off")
        tab.add_child(self.crop_reuse_info)
        self.clear_vision_crop = self._button("Clear crop reuse", self._clear_crop_reuse)
        self.clear_vision_crop.enabled = False
        tab.add_child(self.clear_vision_crop)
        tab.add_child(self._button("Preview Gaussians", self._preview_splats))
        tab.add_child(
            gui.Label(
                "Gaussian preview uses the current working cloud. Crop first to drop outliers."
            )
        )
        tab.add_child(gui.Label("This does not change the original cloud or fusion files."))
        for field in (self.crop_center, self.crop_size, self.crop_yaw):
            field.set_on_value_changed(lambda _: self._refresh_crop_preview())

    def _current_crop(self):
        if self.crop_up is None:
            raise ValueError("Fit the crop box to a target first")
        return crop_box(
            self.crop_center.vector_value,
            self.crop_size.vector_value,
            self.crop_yaw.double_value,
            self.crop_up,
        )

    def _crop_inputs(self):
        scope = self.crop_target.selected_index
        working = self.working if scope in (0, 1) else None
        if scope in (0, 1) and working is None:
            raise ValueError("Open a point cloud first")
        if scope in (0, 2):
            elements = tuple(e for e in self.elements.values() if e.method == "vision")
            if scope == 2 and not elements:
                raise ValueError("Load a vision result first")
        elif scope == 3:
            selected = self.elements.get(self.active)
            if selected is None:
                raise ValueError("Select an element in the Review tab first")
            elements = (selected,)
        else:
            elements = ()
        return scope, working, elements

    def _fit_crop(self):
        try:
            _, working, elements = self._crop_inputs()
        except ValueError as exc:
            self._error(str(exc))
            return
        up = self.up.vector if self.up else (0.0, 0.0, 1.0)
        up_label = "confirmed cloud up" if self.up else "world Z"

        def work():
            if working is not None:
                points = sample_map_cloud(working)
            else:
                count = sum(len(e.cloud.points) for e in elements)
                stride = max(1, math.ceil(count / 140_000))
                points = np.concatenate([np.asarray(e.cloud.points)[::stride] for e in elements])
            return fit_crop_box(points, up)

        def apply(result):
            center, size, yaw = result
            self.crop_up = None
            self.crop_center.vector_value = center
            self.crop_size.vector_value = size
            self.crop_yaw.set_value(yaw)
            self.crop_up = up
            self.crop_preview.checked = True
            self._refresh_crop_preview()
            self.crop_info.text = f"Fitted using {up_label}. Adjust before applying."
            self.status.text = "Crop box ready. Nothing has been removed."

        self._task("Fitting crop box…", work, apply)

    def _refresh_crop_preview(self):
        scene = self.viewport.scene
        if scene.has_geometry(CROP_WIREFRAME):
            scene.remove_geometry(CROP_WIREFRAME)
        if self.crop_preview.checked and self.crop_up is not None:
            try:
                box = self._current_crop()
            except ValueError as exc:
                self.crop_info.text = str(exc)
            else:
                lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(box)
                lines.paint_uniform_color((1.0, 0.82, 0.15))
                mat = rendering.MaterialRecord()
                mat.shader = "unlitLine"
                mat.line_width = 3.0
                scene.add_geometry(CROP_WIREFRAME, lines, mat, False)
                self.crop_info.text = "Yellow box: points inside will be kept."
        self.viewport.force_redraw()

    def _crop_top_view(self):
        try:
            box = self._current_crop()
        except ValueError as exc:
            self._error(str(exc))
            return
        viewport = self.viewport
        frame = viewport.frame
        if frame.width <= 0 or frame.height <= 0:
            return
        viewport.setup_camera(60, box.get_axis_aligned_bounding_box(), box.center)
        aspect = frame.width / frame.height
        distance = 1.15 * max(box.extent[0] / aspect, box.extent[1]) / (2 * math.tan(math.pi / 6))
        viewport.look_at(
            box.center, box.center + box.R[:, 2] * (distance + box.extent[2] / 2), box.R[:, 1]
        )

    def _apply_crop(self):
        try:
            box = self._current_crop()
            scope, working, elements = self._crop_inputs()
        except ValueError as exc:
            self._error(str(exc))
            return

        def work():
            cropped_working = working.crop(box) if working is not None else None
            if cropped_working is not None and not cropped_working.has_points():
                raise ValueError(
                    "Nothing in the working cloud is inside the box; no change applied"
                )
            updates = {e.id: e.cloud.crop(box) for e in elements}
            if scope in (2, 3) and not any(cloud.has_points() for cloud in updates.values()):
                raise ValueError("Nothing in the target is inside the box; no change applied")
            return cropped_working, updates

        def apply(result):
            cropped_working, updates = result
            bulk = scope in (0, 2)
            removed = sum(len(e.cloud.points) - len(updates[e.id].points) for e in elements)
            if cropped_working is not None:
                removed += len(working.points) - len(cropped_working.points)
            if not removed:
                if bulk:
                    self._set_crop_reuse(box)
                self.status.text = "All target points are inside the box." + (
                    " Vision crop reuse is on." if bulk else ""
                )
                return
            empty = sum(not cloud.has_points() for cloud in updates.values())
            if cropped_working is not None:
                self.working = cropped_working
                self._source_updated()
                self.elements = {
                    key: e
                    for key, e in self.elements.items()
                    if e.method not in {"geometry", "cluster"}
                }
            for key, cloud in updates.items():
                if cloud.has_points():
                    self.elements[key] = replace(self.elements[key], cloud=cloud)
                else:
                    del self.elements[key]
            self._invalidate_area()
            self._rebuild_scene()
            if bulk:
                self._set_crop_reuse(box)
            msg = f"Cropped {removed:,} target points"
            self.status.text = f"{msg}; removed {empty} empty element(s)." if empty else f"{msg}."

        self._task("Cropping points outside the box…", work, apply)

    def _crop_file(self):
        return crop_path_for(self.source_path) if self.source_path is not None else None

    def _save_applied_crop(self):
        path = self._crop_file()
        if path is None or self.crop_up is None:
            return
        save_crop(
            path,
            self.crop_center.vector_value,
            self.crop_size.vector_value,
            self.crop_yaw.double_value,
            self.crop_up,
        )

    def _set_crop_reuse(self, box):
        # Snapshot the applied box; live edits only affect the preview.
        self.vision_crop = o3d.geometry.OrientedBoundingBox(box) if box is not None else None
        self.crop_reuse_info.text = (
            "Vision crop reuse: on for this scan and session"
            if box is not None
            else "Vision crop reuse: off"
        )
        self.clear_vision_crop.enabled = box is not None
        path = self._crop_file()
        if box is None and path is not None:
            path.unlink(missing_ok=True)
        elif box is not None:
            self._save_applied_crop()

    def _clear_crop_reuse(self):
        self._set_crop_reuse(None)
        self.status.text = "Crop reuse cleared. Reload fusion to restore uncropped vision elements."

    def _stop_splat_preview(self):
        if self.splat_server is not None:
            self.splat_server.shutdown()
            self.splat_server.server_close()
            self.splat_server = None

    def _preview_splats(self):
        if self.working is None:
            self._error("Open a point cloud first.")
            return
        if not self.working.has_colors():
            self._error("Gaussian preview needs RGB colors on the working cloud.")
            return
        cloud = self.working

        def work():
            return convert_loaded(cloud, SPLAT_OUTPUT, source=str(self.source_path or ""))

        def apply(sidecar):
            self._stop_splat_preview()
            self.splat_server, url = start_preview(SPLAT_OUTPUT)
            cropped = "" if self.working is self.source else " from the cropped working cloud"
            self.status.text = (
                f"Gaussian preview{cropped}: {sidecar['retained_points']:,} splats at {url}"
            )

        self._task("Building Gaussian preview…", work, apply)

    def _build_area_tab(self):
        tab = self._panel("Area report")
        tab.add_child(gui.Label("Observed surface estimates for included elements"))
        self.area_mode = self._combo(AREA_MODES)
        self.area_mode.selected_index = 0
        self.area_mode.tooltip = (
            "Fast limits reconstruction size; Detailed uses all consolidated samples."
        )
        self._row(tab, gui.Label("Area mode"), self.area_mode)
        self.gap = self._number(tab, "Max triangle edge (cloud units)", 0.18)
        self.scale = self._number(tab, "Meters per cloud unit (0 = unknown)", 0)
        self.area_mode.set_on_selection_changed(self._area_options_changed)
        self.gap.set_on_value_changed(self._area_options_changed)
        self.scale.set_on_value_changed(self._area_options_changed)
        self._row(
            tab,
            self._button("Calculate areas", self._measure),
            self._button("Export report folder", self._export),
        )
        self.include_camera = self._checkbox(
            "Include trajectory and camera views in HTML", True, lambda _: None
        )
        tab.add_child(self.include_camera)
        self.area_status = gui.Label("No areas measured")
        tab.add_child(self.area_status)
        grid = gui.VGrid(6, 6)
        for field, text in (
            ("id", "Element"),
            ("label", "Class"),
            ("method", "Method"),
            ("points", "Points"),
            ("area", "Area"),
            ("status", "Status"),
        ):
            grid.add_child(self._button(text, lambda f=field: self._sort_area(f)))
        self.table_cells = []
        for _ in range(10):
            cells = [gui.Label("") for _ in range(6)]
            self.table_cells.append(cells)
            for cell in cells:
                grid.add_child(cell)
        tab.add_child(grid)
        self.page_info = gui.Label("")
        self._row(
            tab,
            self._button("Previous", lambda: self._page(-1)),
            self.page_info,
            self._button("Next", lambda: self._page(1)),
        )

    def _build_trajectory_tab(self):
        tab = self._panel("Trajectory")
        self.trajectory_info = gui.Label("Open a cloud to load its camera trajectory.")
        tab.add_child(self.trajectory_info)
        self.trajectory_note = gui.Label("")
        tab.add_child(self.trajectory_note)
        self._row(
            tab,
            self._button("Load COLMAP folder", self._choose_colmap_folder),
            self._button("Load images.txt", self._choose_colmap_images),
        )
        self._row(
            tab,
            self._button("Load cameras.txt", self._choose_colmap_cameras),
            self._button("Load image folder", self._choose_image_dir),
        )
        tab.add_child(
            gui.Label("Load COLMAP after opening a custom cloud. The default Irish Demo scan already uses data/Colmap.")
        )
        self.manual_input = gui.TextEdit()
        self.manual_input.placeholder_text = "Comma-separated COLMAP frame names"
        self._row(tab, gui.Label("Manual picks"), self.manual_input)
        self.library_density = self._number(tab, "Usable photos per view", 50, integer=True)
        self.library_density.set_limits(1, 100000)
        tab.add_child(self._button("Sample whole library", self._sample_library))
        self.start_frame, self.end_frame = gui.TextEdit(), gui.TextEdit()
        self._row(tab, gui.Label("From"), self.start_frame, gui.Label("Through"), self.end_frame)
        self.addition_count = self._number(tab, "Additional frames", 1, integer=True)
        self.addition_count.set_limits(0, 1000)
        self._row(
            tab,
            self._button("Suggest in range", self._suggest_frames),
            self._button("Export YOLO list", self._export_frame_list),
        )
        self._row(
            tab,
            self._button("Run segmentation + fusion", self._run_vision),
            self._button("Export camera folder", self._choose_camera_report),
        )
        tab.add_child(
            gui.Label(
                "Vision fusion uses the current working cloud. An edited cloud is written to a new PCD first."
            )
        )
        tab.add_child(gui.Label("Apply sampling to review a frame list before processing."))
        self.trajectory_chart = gui.ImageWidget()
        self.trajectory_chart.visible = False
        tab.add_child(self.trajectory_chart)
        self.before_info = gui.Label("")
        self.after_info = gui.Label("")
        tab.add_child(self.before_info)
        tab.add_child(self.after_info)
        self.trajectory_list = gui.ListView()
        self.trajectory_list.set_max_visible_items(9)
        self.trajectory_detail_note = gui.Label("")
        self.trajectory_item_notes = {}
        self.trajectory_list.set_on_selection_changed(self._show_trajectory_item)
        self.trajectory_details = self._combo(
            ["Frames and roles", "Gaps after additions", "Poses without images"]
        )
        self.trajectory_details.set_on_selection_changed(
            lambda *_: self._refresh_trajectory_details()
        )
        tab.add_child(self.trajectory_details)
        tab.add_child(self.trajectory_list)
        tab.add_child(self.trajectory_detail_note)

    def _require_open_cloud(self):
        if self.source_path is None:
            self._error("Open a point cloud first.")
            return False
        return True

    def _choose_colmap_folder(self):
        if self._require_open_cloud():
            self._choose("COLMAP folder", "", self.load_colmap_folder, directory=True)

    def _choose_colmap_images(self):
        if self._require_open_cloud():
            self._choose("COLMAP images.txt", ".txt", self.load_colmap_images)

    def _choose_colmap_cameras(self):
        if self._require_open_cloud():
            self._choose("COLMAP cameras.txt", ".txt", self.load_colmap_cameras)

    def _choose_image_dir(self):
        if self._require_open_cloud():
            self._choose("COLMAP image folder", "", self.load_image_dir, directory=True)

    def _apply_camera_options(self, images_txt=None, cameras_txt=None, image_dir=None):
        if images_txt is not None:
            self.camera_options["images_txt"] = Path(images_txt)
        if cameras_txt is not None:
            self.camera_options["cameras_txt"] = Path(cameras_txt)
        if image_dir is not None:
            self.camera_options["image_dir"] = Path(image_dir)
        source, vision = self.source_path, self.vision_path

        def work():
            return self._camera_inputs(source, vision)

        def apply(review):
            self._set_camera_review(review)
            if review.trajectory is None:
                self._error(review.notes[0] if review.notes else "COLMAP poses could not be loaded.")
                return
            photos = len(review.trajectory.available)
            self.status.text = (
                f"Loaded COLMAP: {len(review.trajectory.names):,} poses, {photos:,} local images"
            )

        self._task("Loading COLMAP…", work, apply)

    def load_colmap_folder(self, path):
        try:
            images_txt, cameras_txt, image_dir = resolve_colmap_folder(path)
        except ValueError as exc:
            self._error(str(exc))
            return
        self._apply_camera_options(images_txt, cameras_txt, image_dir)

    def load_colmap_images(self, path):
        try:
            images_txt, cameras_txt, image_dir = resolve_colmap_model_file(path)
        except ValueError as exc:
            self._error(str(exc))
            return
        self._apply_camera_options(images_txt, cameras_txt, image_dir)

    def load_colmap_cameras(self, path):
        self.load_colmap_images(path)

    def load_image_dir(self, path):
        path = Path(path)
        if not path.is_dir():
            self._error(f"Image folder not found: {path}")
            return
        self._apply_camera_options(image_dir=path)

    def _camera_inputs(self, path, vision):
        try:
            return load_camera_review(path, vision, **self.camera_options)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return CameraReview(
                None, (), frozenset(), None, None, (f"Camera inputs unavailable: {exc}",)
            )

    def _set_camera_review(self, review):
        self.camera_review = review
        self.manual_frames = review.manual
        self.manual_input.text_value = ", ".join(review.manual)
        self.coverage = None
        self.trajectory_note.text = review.notes[0] if review.notes else ""
        self.trajectory_note.tooltip = "\n".join(review.notes)
        trajectory = review.trajectory
        if trajectory is not None:
            anchored = [name for name in trajectory.names if name in review.manual]
            ends = anchored or trajectory.names
            self.start_frame.text_value, self.end_frame.text_value = ends[0], ends[-1]
            self.coverage = plan_coverage(trajectory, review.manual, ends[0], ends[-1])
            if trajectory.yolo_frames:
                self.coverage = plan_library_coverage(
                    trajectory, review.manual, self.library_density.int_value
                )
        else:
            self.start_frame.text_value = self.end_frame.text_value = ""
        self._refresh_trajectory()

    def _refresh_trajectory(self):
        trajectory = self.camera_review.trajectory if self.camera_review is not None else None
        if trajectory is None:
            self.trajectory_chart.visible = False
            self.trajectory_info.text = "No camera trajectory available."
            self.before_info.text = self.after_info.text = ""
            self.trajectory_list.set_items([])
            self.trajectory_item_notes = {}
            self.trajectory_detail_note.text = ""
            return
        self.trajectory_info.text = (
            f"{len(trajectory.names):,} poses | {len(trajectory.available):,} local images | "
            f"{trajectory.distance[-1]:.2f} native units traveled"
        )
        coverage = self.coverage
        planned = set(self.manual_frames) | set(coverage.suggested if coverage else ())
        usable = len(planned & trajectory.yolo_frames)
        bgr = trajectory_plot(
            trajectory,
            self.manual_frames,
            coverage.suggested if coverage else (),
            self.camera_review.fused,
            self.up.vector if self.up else None,
            coverage.interval if coverage else None,
            cloud_points=self.map_points,
            detection_counts=self.camera_review.detection_counts,
        )
        small = cv2.resize(
            bgr, (int(self.em * 32), int(self.em * 21.44)), interpolation=cv2.INTER_AREA
        )
        self.trajectory_chart.update_image(
            o3d.geometry.Image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        )
        self.trajectory_chart.visible = True
        self.before_info.text = "Before: " + coverage.summary(coverage.before) if coverage else ""
        self.after_info.text = (
            f"Planned: {usable} usable | After: {coverage.summary(coverage.after)}"
            if coverage
            else ""
        )
        self._refresh_trajectory_details()
        self.window.set_needs_layout()

    def _refresh_trajectory_details(self):
        if self.camera_review is None or self.camera_review.trajectory is None:
            return
        review, coverage = self.camera_review, self.coverage
        trajectory = review.trajectory
        self.trajectory_item_notes = {}
        if self.trajectory_details.selected_index == 2:
            items = [name for name in trajectory.names if name not in trajectory.available]
        elif self.trajectory_details.selected_index == 1:
            items = []
            gaps = (
                camera_gaps(trajectory, ((left, right) for left, right, _ in coverage.after))
                if coverage
                else {}
            )
            for gap in gaps.values():
                item = f"{gap.start} → {gap.end} | {gap.distance:.2f} | {gap.availability}"
                items.append(item)
                self.trajectory_item_notes[item] = self._trajectory_gap_note(gap)
        else:
            items = []
            for frame in frame_analysis(
                review, self.manual_frames, coverage.suggested if coverage else ()
            ):
                plan = "Manual" if frame.manual else "Auto" if frame.planned else "Not planned"
                notes = [f"{frame.distance:.2f} total" if frame.distance is not None else "No pose"]
                if frame.previous_gap is not None:
                    gap = frame.previous_gap
                    availability = (
                        f"{gap.usable_photos:,} usable"
                        if gap.usable_photos
                        else (
                            "no usable"
                            if gap.local_photos
                            else "no photos"
                            if gap.poses
                            else "adjacent"
                        )
                    )
                    notes.append(f"+{gap.distance:.2f} gap ({availability})")
                notes += [plan, frame.yolo_status, "Fused" if frame.fused else "Not fused"]
                if frame.name not in trajectory.available:
                    notes.append("No local image")
                item = f"{frame.name} | " + " · ".join(notes)
                items.append(item)
                detail = f"{frame.name}: {plan} · {frame.yolo_status} · {'Fused' if frame.fused else 'Not fused'}"
                if frame.previous_gap is not None:
                    detail += "\n" + self._trajectory_gap_note(frame.previous_gap)
                self.trajectory_item_notes[item] = detail
        self.trajectory_list.set_items(items)
        self.trajectory_detail_note.text = (
            "Distances are in native units. Select a row for details." if items else ""
        )

    @staticmethod
    def _trajectory_gap_note(gap):
        return (
            f"{gap.start} → {gap.end}: {gap.distance:.3f} native units\n"
            f"Between: {gap.poses:,} poses, {gap.local_photos:,} local, {gap.usable_photos:,} usable photos"
        )

    def _show_trajectory_item(self, item, _double_click):
        self.trajectory_detail_note.text = self.trajectory_item_notes.get(item, item)
        self.window.set_needs_layout()

    def _entered_manual_frames(self):
        return tuple(
            n.strip() for n in re.split(r"[,;\n]", self.manual_input.text_value) if n.strip()
        )

    def _sample_library(self):
        if self.camera_review is None or self.camera_review.trajectory is None:
            self._error("Load COLMAP on the Trajectory tab before sampling.")
            return
        try:
            self.coverage = plan_library_coverage(
                self.camera_review.trajectory,
                self._entered_manual_frames(),
                self.library_density.int_value,
            )
        except ValueError as exc:
            self._error(str(exc))
            return
        self.manual_frames = self.coverage.manual
        self._refresh_trajectory()
        self.status.text = "Whole-library selection updated. The fusion run is unchanged."

    def _suggest_frames(self):
        if self.camera_review is None or self.camera_review.trajectory is None:
            self._error("Load COLMAP on the Trajectory tab before suggesting frames.")
            return
        manual = self._entered_manual_frames()
        count = self.addition_count.int_value
        try:
            coverage = plan_coverage(
                self.camera_review.trajectory,
                manual,
                self.start_frame.text_value.strip(),
                self.end_frame.text_value.strip(),
                count,
            )
        except ValueError as exc:
            self._error(str(exc))
            return
        self.coverage = coverage
        self.manual_frames = coverage.manual
        self._refresh_trajectory()
        self.status.text = (
            f"Suggested {len(coverage.suggested)} of {count} additions. "
            "The fusion run is unchanged."
        )

    def _export_frame_list(self):
        self._choose("Save YOLO frame list", ".txt", self.save_frame_list, save=True)

    def _planned_frames(self):
        chosen = set(self.manual_frames) | set(self.coverage.suggested if self.coverage else ())
        if self.camera_review is None or self.camera_review.trajectory is None:
            return (), chosen
        ready = chosen & self.camera_review.trajectory.yolo_frames
        return tuple(sorted(ready, key=natural_key)), chosen - ready

    def _camera_reload_options(self):
        options = dict(self.camera_options)
        review = self.camera_review
        if review is None:
            return options
        for key in ("images_txt", "cameras_txt", "image_dir"):
            if options.get(key) is None:
                options[key] = getattr(review, key)
        return options

    def _adopt_working_source(self, path, cloud, map_points, *, rebuild=True):
        path = Path(path).resolve()
        stale_vision = (
            self.vision_path is not None and not fusion_matches_source(self.vision_path, path)
        )
        self.source_path = path
        self.source = cloud
        self.working = cloud
        self.map_points = map_points
        if stale_vision:
            self.vision_path = None
        self._source_updated()
        if rebuild:
            self._rebuild_scene()
            self._invalidate_area()
        return stale_vision

    def _choose_working_save(self):
        if self.working is None:
            self._error("Open a point cloud first.")
            return
        stem = self.source_path.stem if self.source_path is not None else "working"
        default = WORKING_CLOUDS / f"{stem}_working.pcd"
        self._choose("Save working cloud", ".pcd", self.save_working_cloud, save=True, default=default)

    def save_working_cloud(self, path):
        if self.working is None:
            self._error("Open a point cloud first.")
            return
        cloud, source_path = self.working, self.source_path

        def work():
            saved = write_working_cloud(cloud, path, source_path)
            loaded = read_cloud(saved)
            return saved, loaded, sample_map_cloud(loaded)

        def apply(result):
            saved, loaded, map_points = result
            stale = self._adopt_working_source(saved, loaded, map_points)
            extra = " Rerun vision on this cloud." if stale else ""
            self.status.text = f"Saved working cloud to {saved.name}.{extra}"

        self._task("Saving working cloud…", work, apply)

    def _run_vision(self):
        frames, omitted = self._planned_frames()
        if self.source_path is None or self.working is None or not frames:
            self._error("Load a cloud, load COLMAP if needed, and apply a selection with usable camera frames first.")
            return
        original_path, working = self.source_path, self.working
        edited = working is not self.source
        review, manual = self.camera_review, self.manual_frames
        applied_crop = self.vision_crop
        camera_options = self._camera_reload_options()

        def progress(message):
            self.app.post_to_main_thread(self.window, lambda: self._area_progress(message))

        def work():
            if edited:
                source = write_working_cloud(
                    working, working_snapshot_path(original_path), original_path
                )
            else:
                source = original_path

            def validate(path):
                elements, total = load_vision_for_review(
                    path, source, applied_crop, require_elements=True
                )
                return elements, total, load_camera_review(source, path, **camera_options)

            manifest, result = run_vision(source, review, frames, manual, progress, validate)
            prune_working_snapshots(source if edited else None)
            adopted = None
            if edited:
                loaded = read_cloud(source)
                adopted = source, loaded, sample_map_cloud(loaded)
            return manifest, result, adopted

        def apply(result):
            path, (elements, total, camera_review), adopted = result
            snapshot_note = ""
            if adopted is not None:
                saved, loaded, map_points = adopted
                self._adopt_working_source(saved, loaded, map_points, rebuild=False)
                snapshot_note = f" from working cloud {saved.name}"
            self.vision_path = path
            self.camera_review = camera_review
            self.trajectory_note.text = camera_review.notes[0] if camera_review.notes else ""
            self.trajectory_note.tooltip = "\n".join(camera_review.notes)
            self._replace_method("vision", elements)
            self._refresh_trajectory()
            self.status.text = (
                f"{vision_load_message(elements, total, applied_crop)}{snapshot_note} "
                f"({len(frames)} frames; {len(omitted)} omitted)"
            )
            self.status.tooltip = f"{path}\nLog: {path.parent.parent / 'pipeline.log'}"
            self._remember_current_fusion()

        self._task("Starting segmentation and fusion…", work, apply)

    def save_frame_list(self, path):
        if self.camera_review is None or self.camera_review.trajectory is None:
            self._error("No trajectory frame list is available.")
            return
        names, omitted = self._planned_frames()
        try:
            command = yolo_command(names, self.camera_review.image_dir)
        except ValueError as exc:
            self._error(str(exc))
            return

        skipped = sorted(omitted, key=natural_key)
        text = command + "\n\nFrames:\n" + "\n".join(names) + "\n"
        if skipped:
            text += (
                "\nOmitted (missing pose or no YOLO-compatible local image):\n"
                + "\n".join(skipped)
                + "\n"
            )
        self._task(
            "Exporting frame list…",
            lambda: path.with_suffix(".txt").write_text(text, encoding="utf-8"),
            lambda _: setattr(
                self.status, "text", f"Exported {len(names)} frames; omitted {len(skipped)}."
            ),
        )

    def _choose(self, title, extensions, action, save=False, default=None, directory=False):
        if self.busy:
            return
        if directory:
            kind = gui.FileDialog.OPEN_DIR
        else:
            kind = gui.FileDialog.SAVE if save else gui.FileDialog.OPEN
        dialog = gui.FileDialog(kind, title, self.window.theme)
        if not directory:
            dialog.add_filter(extensions, title)
        if default is not None:
            dialog.set_path(str(default))
        dialog.set_on_cancel(self.window.close_dialog)

        def done(filename):
            self.window.close_dialog()
            action(Path(filename))

        dialog.set_on_done(done)
        self.window.show_dialog(dialog)

    def _task(self, message, work, apply):
        if self.busy:
            return
        self.busy = True
        self.tabs.enabled = False
        self.status.text = message

        def worker():
            try:
                result, error = work(), None
            except Exception as exc:
                result, error = None, str(exc) or type(exc).__name__

            def finish():
                self.busy = False
                self.tabs.enabled = True
                if error is not None:
                    self._error(error)
                    return
                try:
                    apply(result)
                except Exception as exc:
                    logging.exception("Could not apply point-cloud operation")
                    self._error(str(exc))

            self.app.post_to_main_thread(self.window, finish)

        self.app.run_in_thread(worker)

    def _error(self, message):
        self.status.text = f"Error: {message}"
        if not self.closing:
            self.window.show_message_box("Point cloud review", str(message))

    def open_source(self, path, vision=None):
        path = path.resolve()
        applied_crop = self.vision_crop if path == self.source_path else None

        def work():
            cloud = read_cloud(path)
            map_points = sample_map_cloud(cloud)
            try:
                elements, total = (
                    load_vision_for_review(vision, path, applied_crop)
                    if vision is not None
                    else ([], 0)
                )
            except (OSError, ValueError, KeyError) as exc:
                return cloud, map_points, [], 0, self._camera_inputs(path, None), str(exc)
            return cloud, map_points, elements, total, self._camera_inputs(path, vision), None

        def apply(result):
            self.source, self.map_points, elements, total, camera_review, error = result
            self.working = self.source
            if path != self.source_path:
                self._set_crop_reuse(None)
                self.show_source.checked = True
                self.next_cluster_color = 0
            self.source_path = path
            self.vision_path = vision if error is None else None
            self.up = None
            self.up_info.text = "No up direction confirmed."
            self.elements = {e.id: e for e in elements}
            self.active = None
            self.isolate.checked = False
            self.crop_up = None
            self.crop_preview.checked = False
            self.crop_info.text = "Fit a box first, then adjust the values."
            self._source_updated()
            self._rebuild_scene(fit=True)
            self._invalidate_area()
            self._set_camera_review(camera_review)
            self.status.text = f"Loaded {path.name} • {vision_load_message(elements, total, applied_crop if vision else None)}"
            if error is not None:
                self._error(f"Cloud loaded, but fusion results could not be loaded: {error}")
            elif vision is not None:
                self._remember_current_fusion()

        self._task(f"Loading {path.name}…", work, apply)

    def open_vision(self, path):
        if self.source_path is None:
            self._error("Open the source cloud before loading fusion results.")
            return
        source = self.source_path
        path = path.resolve()
        applied_crop = self.vision_crop

        def work():
            elements, total = load_vision_for_review(path, source, applied_crop)
            return elements, total, self._camera_inputs(source, path)

        def apply(result):
            elements, total, camera_review = result
            self.vision_path = path
            self._replace_method("vision", elements)
            self._set_camera_review(camera_review)
            self.status.text = vision_load_message(elements, total, applied_crop)
            self._remember_current_fusion()

        self._task("Loading vision elements…", work, apply)

    def _remember_current_fusion(self):
        if self.source_path is not None and self.vision_path is not None:
            remember_fusion(self.source_path, self.vision_path)

    def _source_updated(self):
        self.source_info.text = (
            f"{self.source_path.name}  |  {len(self.working.points):,} working points"
        )

    def _replace_method(self, method, elements):
        self.elements = {key: e for key, e in self.elements.items() if e.method != method}
        self.elements.update((element.id, element) for element in elements)
        self._invalidate_area()
        self._rebuild_scene()

    @staticmethod
    def _display_cloud(cloud, limit):
        stride = math.ceil(len(cloud.points) / limit)
        return cloud.uniform_down_sample(stride) if stride > 1 else cloud

    def _element_material(self, key, index, selected):
        color = self.elements[key].color
        return material(
            color
            if color is not None
            else (1.0, 0.94, 0.38)
            if selected
            else COLORS[index % len(COLORS)],
            6 if selected else 3,
        )

    def _rebuild_scene(self, fit=False):
        if (
            self.active is not None
            and self.active not in self.elements
            and not any(self._allowed(element) for element in self.elements.values())
        ):
            # A working-cloud edit can discard the split that hid the source.
            self.show_source.checked = True
        scene = self.viewport.scene
        scene.clear_geometry()
        self.drawn.clear()
        self.context_cloud = None
        if self.working is not None:
            self.context_cloud = self._display_cloud(self.working, 550_000)
            scene.add_geometry("source", self.context_cloud, material((0.55, 0.60, 0.64), 2), False)
        for index, (key, element) in enumerate(self.elements.items()):
            cloud = self._display_cloud(element.cloud, 180_000)
            self.drawn[key] = cloud
            # Vertex colors override the material color, so strip them from overlays.
            overlay = o3d.geometry.PointCloud()
            overlay.points = cloud.points
            scene.add_geometry(
                key, overlay, self._element_material(key, index, key == self.active), False
            )
        self._layer_changed()
        self._refresh_crop_preview()
        if fit:
            self._fit_view()

    def _fit_view(self):
        if self.working is None:
            return
        points = np.asarray(self._display_cloud(self.working, 20_000).points)
        lo, hi = np.quantile(points, [0.01, 0.99], axis=0)
        hi = np.maximum(hi, lo + 1e-4)
        bounds = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
        self.viewport.setup_camera(60, bounds, bounds.get_center())

    def _allowed(self, element):
        visible = (
            self.show_vision.checked if element.method == "vision" else self.show_geometry.checked
        )
        return visible and (self.show_unclassified.checked or element.label != "unclassified")

    def _layer_changed(self, _value=None):
        self.list_ids = [k for k, element in self.elements.items() if self._allowed(element)]
        if self.active not in self.list_ids:
            self.active = None
        self.elements_list.set_items(
            [
                f"{'[x]' if self.elements[k].included else '[ ]'}  {k}  |  {self.elements[k].label}"
                f"  |  {len(self.elements[k].cloud.points):,} pts"
                for k in self.list_ids
            ]
        )
        self._select(self.active)

    def _list_selected(self, _text, _double_click):
        index = self.elements_list.selected_index
        if 0 <= index < len(self.list_ids):
            self._select(self.list_ids[index])

    def _visible_ids(self):
        return [self.active] if self.isolate.checked and self.active is not None else self.list_ids

    def _select(self, key):
        self.active = key
        if key in self.list_ids:
            self.elements_list.selected_index = self.list_ids.index(key)
        element = self.elements.get(key)
        self.include.enabled = element is not None
        self.include.checked = element is not None and element.included
        self.selected_info.text = (
            f"{key} | {element.label} | {len(element.views)} image views"
            if element and element.method == "vision"
            else f"{key} | {element.label} | {element.method}"
            if element
            else "No element selected"
        )
        scene = self.viewport.scene
        visible = set(self._visible_ids())
        if scene.has_geometry("source"):
            scene.show_geometry(
                "source", self.show_source.checked and not (self.isolate.checked and element)
            )
        for index, name in enumerate(self.drawn):
            scene.show_geometry(name, name in visible)
            scene.modify_geometry_material(name, self._element_material(name, index, name == key))
        self.viewport.force_redraw()

    def _set_included(self, value):
        if self.active is not None:
            self._set_many_included([self.active], value)

    def _set_many_included(self, keys, value):
        changed = False
        for key in keys:
            element = self.elements[key]
            if element.included != value:
                element.included = value
                changed = True
        if changed:
            self._invalidate_area()
            self._layer_changed()

    def _mouse(self, event):
        if not (
            event.type == gui.MouseEvent.Type.BUTTON_DOWN
            and event.is_button_down(gui.MouseButton.LEFT)
            and event.is_modifier_down(gui.KeyModifier.CTRL)
        ):
            return gui.Widget.IGNORED
        if not self.busy:
            frame = self.viewport.frame
            self._pick_at(event.x - frame.x, event.y - frame.y)
        return gui.Widget.CONSUMED

    def _pick_at(self, x, y):
        frame = self.viewport.frame
        if not (0 <= x < frame.width and 0 <= y < frame.height):
            return None
        camera = self.viewport.scene.camera
        transform = (camera.get_projection_matrix() @ camera.get_view_matrix()).astype(float)
        visible = self._visible_ids()
        best, distance = None, np.inf
        for key in visible:
            radius = 4 if key == self.active else 3
            depth = pick_depth(
                np.asarray(self.drawn[key].points),
                transform,
                x,
                y,
                frame.width,
                frame.height,
                radius,
            )
            if depth < distance:
                best, distance = key, depth
        if (
            best is not None
            and self.context_cloud is not None
            and (
                self.show_source.checked and not (self.isolate.checked and self.active is not None)
            )
        ):
            context_depth = pick_depth(
                np.asarray(self.context_cloud.points),
                transform,
                x,
                y,
                frame.width,
                frame.height,
                1,
            )
            # Identically located source and vision points are both displayed.
            if context_depth + 1e-4 < distance:
                best = None
        if best is not None:
            self._select(best)
        else:
            self.status.text = "No visible element at that point."
        return best

    def _get_target(self):
        if self.target.selected_index == 1:
            element = self.elements.get(self.active)
            if element is None:
                raise ValueError("Select an element in the Review tab first")
            return element, element.cloud
        if self.working is None:
            raise ValueError("Open a point cloud first")
        return None, self.working

    def _apply_cloud(self, element, cloud):
        if not cloud.has_points():
            raise ValueError("Operation would remove every point; no change applied")
        if element is not None:
            element.cloud = cloud
            self._invalidate_area()
            self._rebuild_scene()
        else:
            self.working = cloud
            self._source_updated()
            self.elements = {key: e for key, e in self.elements.items() if e.method != "cluster"}
            self._replace_method("geometry", [])
        self.status.text = (
            f"Updated {element.id if element else 'working cloud'}: {len(cloud.points):,} points"
        )

    def _edit_target(self, message, operation):
        try:
            element, cloud = self._get_target()
        except ValueError as exc:
            self._error(str(exc))
            return
        self._task(
            message, lambda: operation(cloud), lambda changed: self._apply_cloud(element, changed)
        )

    def _downsample(self):
        voxel = self.voxel.double_value
        if not np.isfinite(voxel) or voxel <= 0:
            self._error("Voxel size must be positive.")
            return
        self._edit_target("Downsampling…", lambda cloud: cloud.voxel_down_sample(voxel))

    def _clean(self):
        neighbors, ratio = self.neighbors.int_value, self.std_ratio.double_value

        def clean(cloud):
            if (
                neighbors < 2
                or neighbors >= len(cloud.points)
                or not np.isfinite(ratio)
                or ratio <= 0
            ):
                raise ValueError("Use a positive ratio and 2 to point count minus 1 neighbors")
            return cloud.remove_statistical_outlier(neighbors, ratio)[0]

        self._edit_target("Removing outliers…", clean)

    def _reset_working(self):
        if self.source is not None:
            self._apply_cloud(None, self.source)

    def _split(self):
        try:
            element, cloud = self._get_target()
        except ValueError as exc:
            self._error(str(exc))
            return
        eps, neighbors, voxel = (
            self.cluster_radius.double_value,
            self.cluster_min.int_value,
            self.voxel.double_value,
        )

        def work():
            if element is None and (not np.isfinite(voxel) or voxel <= 0):
                raise ValueError("Set a positive downsample voxel for working-cloud clustering")
            sample = cloud.voxel_down_sample(voxel) if element is None else cloud
            groups, noise = cluster_indices(sample, eps, neighbors)
            if not groups:
                raise ValueError("No clusters at these settings; no change applied")
            return [sample.select_by_index(group) for group in groups], sample.select_by_index(
                noise
            )

        def apply(result):
            groups, noise = result
            self.geometry_run += 1
            prefix = element.id if element else f"C{self.geometry_run}"
            method = element.method if element else "cluster"
            label = element.label if element else "cluster"
            views = element.views if element else ()
            included = element.included if element else True
            if element is not None:
                del self.elements[element.id]
            else:
                self.elements = {
                    key: e for key, e in self.elements.items() if e.method != "cluster"
                }
            for index, group in enumerate(groups, 1):
                key = f"{prefix}.{index}"
                color = cluster_color(self.next_cluster_color)
                self.next_cluster_color += 1
                self.elements[key] = Element(key, label, method, group, views, included, color)
            if noise.has_points():
                key = f"{prefix}.noise"
                self.elements[key] = Element(
                    key, "unclassified", method, noise, views, False, CLUSTER_NOISE_COLOR
                )
            self.show_source.checked = False
            self.isolate.checked = False
            if method == "vision":
                self.show_vision.checked = True
            else:
                self.show_geometry.checked = True
            if label == "unclassified":
                self.show_unclassified.checked = True
            self.active = f"{prefix}.1"
            self._invalidate_area()
            self._rebuild_scene()
            self.status.text = f"Created {len(groups)} clusters; {len(noise.points):,} noise points"

        self._task("Clustering points…", work, apply)

    def _set_up(self, up):
        self.up = up
        vector = ", ".join(f"{axis:.3f}" for axis in up.vector)
        kind = "Manual" if up.source.startswith("manually") else "Calibrated IMU"
        self.up_info.text = f"{kind} up: {vector}"
        self._replace_method("geometry", [])
        self._refresh_trajectory()
        self.status.text = f"{kind} up direction set."

    def _confirm_up(self):
        try:
            self._set_up(
                manual_up([float(x) for x in self.up_text.text_value.replace(",", " ").split()])
            )
        except ValueError as exc:
            self._error(str(exc))

    def _load_imu(self, path):
        self._task("Reading calibrated IMU interval…", lambda: calibrated_up(path), self._set_up)

    def _segment(self):
        if self.working is None or self.up is None:
            self._error("Open a cloud and confirm manual up or load calibrated IMU first.")
            return
        try:
            settings = GeometrySettings(
                self.geom_voxel.double_value,
                self.plane_distance.double_value,
                self.patch_radius.double_value,
                self.min_patch.int_value,
            )
        except ValueError as exc:
            self._error(str(exc))
            return
        cloud, up = self.working, self.up

        def apply(patches):
            elems = [
                Element(
                    f"G{index:03}",
                    patch.label,
                    "geometry",
                    patch.cloud,
                    included=patch.label != "unclassified",
                )
                for index, patch in enumerate(patches, 1)
            ]
            self._replace_method("geometry", elems)
            counts = Counter(e.label for e in elems)
            self.status.text = "Geometry proposals: " + ", ".join(
                f"{label} {count}" for label, count in counts.items()
            )

        self._task("Segmenting structure…", lambda: segment_structure(cloud, up, settings), apply)

    def _area_options_changed(self, *_):
        self.area_cache_settings = None
        self.area_cache.clear()
        self._invalidate_area()

    def _invalidate_area(self):
        # Point operations replace the cloud object, even when point counts match.
        self.area_cache = {
            key: entry
            for key, entry in self.area_cache.items()
            if key in self.elements and self.elements[key].cloud is entry[0]
        }
        self.rows = []
        self.measured_settings = None
        self.report_page = 0
        count = sum(e.included for e in self.elements.values())
        self.area_status.text = f"{count} included • calculate areas to refresh"
        self._refresh_area()

    def _area_settings(self):
        return AreaSettings(
            self.gap.double_value, self.scale.double_value or None, self.area_mode.selected_text
        )

    def _measure(self):
        try:
            settings = self._area_settings()
            included = [replace(e) for e in self.elements.values() if e.included]
            if not included:
                raise ValueError("Include at least one element in the Review tab.")
        except ValueError as exc:
            self._error(str(exc))
            return

        cached = self.area_cache.copy() if self.area_cache_settings == settings else {}

        def work():
            rows = []
            for index, e in enumerate(included, 1):
                if index == 1 or index % 5 == 0:
                    message = f"Measuring element {index} of {len(included)}…"
                    self.app.post_to_main_thread(
                        self.window, lambda text=message: self._area_progress(text)
                    )
                entry = cached.get(e.id)
                if entry is None or entry[0] is not e.cloud:
                    entry = cached[e.id] = (e.cloud, estimate_area(e.cloud, settings))
                rows.append(
                    ReportRow(e.id, e.label, e.method, len(e.cloud.points), entry[1], e.views)
                )
            return rows, cached

        def apply(result):
            rows, cache = result
            self.area_cache = cache
            self.area_cache_settings = settings
            self.rows = rows
            self.measured_settings = settings
            self.report_page = 0
            measured = sum(row.measurement.area is not None for row in rows)
            self.area_status.text = (
                f"{settings.mode} | {measured}/{len(rows)} measured | {settings.units}"
            )
            self._refresh_area()
            self.status.text = "Area calculation complete."

        self._task("Measuring observed surfaces…", work, apply)

    def _area_progress(self, text):
        if self.busy:
            self.status.text = text

    def _sort_area(self, field):
        self.sort_descending = not self.sort_descending if field == self.sort_field else False
        self.sort_field = field
        self.report_page = 0
        self._refresh_area()

    def _sorted_rows(self):
        field = self.sort_field

        def key(row):
            if field == "area":
                return row.measurement.area if row.measurement.area is not None else -1
            if field == "status":
                return row.measurement.status
            return getattr(row, field)

        return sorted(self.rows, key=key, reverse=self.sort_descending)

    def _page(self, delta):
        last = max(0, (len(self.rows) - 1) // len(self.table_cells))
        self.report_page = max(0, min(last, self.report_page + delta))
        self._refresh_area()

    def _refresh_area(self):
        rows = self._sorted_rows()
        size = len(self.table_cells)
        start = size * self.report_page
        self.page_info.text = (
            f"Page {self.report_page + 1} of {max(1, math.ceil(len(rows) / size))}"
        )
        for i, cells in enumerate(self.table_cells):
            row = rows[start + i] if start + i < len(rows) else None
            if row:
                measurement = row.measurement
                area = measurement.area
                status = (
                    "estimated (thin)"
                    if area is not None and measurement.detail
                    else measurement.status
                )
                values = (
                    row.id,
                    row.label,
                    row.method,
                    f"{row.points:,}",
                    f"{area:.4g}" if area is not None else "—",
                    status,
                )
            else:
                values = ("",) * len(cells)
            for cell, value in zip(cells, values):
                cell.text = value if len(value) <= 16 else value[:15] + "…"
                cell.tooltip = value
            if row:
                details = [self.measured_settings.mode, measurement.estimator, measurement.status]
                if measurement.detail:
                    details.append(measurement.detail)
                cells[-1].tooltip = " | ".join(details)
        self.window.set_needs_layout()

    def _export(self):
        try:
            self._area_settings()
            if not any(element.included for element in self.elements.values()):
                raise ValueError("Include at least one element in the Review tab.")
        except ValueError as exc:
            self._error(str(exc))
            return
        REPORTS.mkdir(parents=True, exist_ok=True)
        self._choose(
            "Export report folder",
            ".html",
            self.export_to,
            save=True,
            default=REPORTS / "area_report.html",
        )

    def export_to(self, path):
        try:
            settings = self._area_settings()
            included = [replace(element) for element in self.elements.values() if element.included]
            if not included:
                raise ValueError("Include at least one element in the Review tab.")
        except ValueError as exc:
            self._error(str(exc))
            return
        metadata = {"Source cloud": str(self.source_path)}
        if self.vision_path is not None:
            metadata["Vision fusion manifest"] = str(self.vision_path)
        if self.up is not None:
            metadata["Up direction"] = f"{self.up.vector} ({self.up.source})"
        review = self.camera_review if self.include_camera.checked else None
        coverage, manual, cloud = self.coverage, self.manual_frames, self.source
        up = None if self.up is None else np.asarray(self.up.vector, dtype=float).copy()
        cached = self.area_cache.copy() if self.area_cache_settings == settings else {}
        field, descending = self.sort_field, self.sort_descending
        directory = report_pack_path(path)

        def sort_rows(rows):
            def key(row):
                if field == "area":
                    return row.measurement.area if row.measurement.area is not None else -1
                if field == "status":
                    return row.measurement.status
                return getattr(row, field)

            return sorted(rows, key=key, reverse=descending)

        def work():
            rows = []
            for index, element in enumerate(included, 1):
                if index == 1 or index % 5 == 0:
                    message = f"Measuring element {index} of {len(included)}…"
                    self.app.post_to_main_thread(
                        self.window, lambda text=message: self._area_progress(text)
                    )
                entry = cached.get(element.id)
                if entry is None or entry[0] is not element.cloud:
                    entry = cached[element.id] = (element.cloud, estimate_area(element.cloud, settings))
                rows.append(ReportRow(
                    element.id, element.label, element.method, len(element.cloud.points),
                    entry[1], element.views,
                ))
            ordered = sort_rows(rows)
            written = {}

            def fill(staging):
                html_path = staging / "report.html"
                camera = None
                if review is not None and cloud is not None:
                    camera = export_camera_assets(
                        html_path,
                        review,
                        manual,
                        coverage,
                        cloud,
                        up=up,
                        contributing={view for row in ordered for view in row.views},
                    )
                gallery = export_element_assets(
                    html_path, included, ordered, up=up, units=settings.units,
                )
                write_report(html_path, ordered, settings, metadata, camera=camera, gallery=gallery)
                written["camera"] = camera

            publish_report_directory(directory, fill)
            camera = written.get("camera")
            incomplete = (
                sum(view.photo is None or view.cloud is None for view in camera.views)
                if camera
                else 0
            )
            return directory, incomplete, rows, cached

        def apply(result):
            folder, incomplete, rows, cache = result
            self.area_cache = cache
            self.area_cache_settings = settings
            self.rows = rows
            self.measured_settings = settings
            self.report_page = 0
            measured = sum(row.measurement.area is not None for row in rows)
            self.area_status.text = (
                f"{settings.mode} | {measured}/{len(rows)} measured | {settings.units}"
            )
            self._refresh_area()
            self.status.text = f"Exported {folder.name}. Zip that folder and open report.html."
            if incomplete:
                self.status.text += f" | {incomplete} incomplete camera pairs (details in HTML)"

        self._task("Exporting one report folder…", work, apply)

    def _choose_camera_report(self):
        if (
            self.source is None
            or self.camera_review is None
            or self.camera_review.trajectory is None
        ):
            self._error("Load COLMAP on the Trajectory tab before exporting camera analysis.")
            return
        REPORTS.mkdir(parents=True, exist_ok=True)
        self._choose(
            "Export camera folder",
            ".html",
            self.export_camera_report,
            save=True,
            default=REPORTS / "camera_report.html",
        )

    def export_camera_report(self, path):
        review, coverage, manual, cloud = (
            self.camera_review,
            self.coverage,
            self.manual_frames,
            self.source,
        )
        up = self.up.vector if self.up else None
        metadata = {"Source cloud": str(self.source_path)}
        if self.vision_path is not None:
            metadata["Vision fusion manifest"] = str(self.vision_path)
        directory = report_pack_path(path)

        def work():
            def fill(staging):
                html_path = staging / "report.html"
                assets = export_camera_assets(html_path, review, manual, coverage, cloud, up=up)
                write_report(
                    html_path, (), AreaSettings(0.18), metadata, camera=assets, include_csv=False
                )

            return publish_report_directory(directory, fill)

        self._task(
            "Exporting one camera folder…",
            work,
            lambda folder: setattr(
                self.status, "text", f"Exported {folder.name}. Zip that folder and open report.html."
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcd", type=Path, default=SOURCE)
    parser.add_argument("--fusion", type=Path, help="Fusion manifest with per-element PCDs")
    parser.add_argument("--images-txt", type=Path, help="Override COLMAP camera poses")
    parser.add_argument("--cameras-txt", type=Path, help="Override COLMAP camera intrinsics")
    parser.add_argument("--image-dir", type=Path, help="Override source photo directory")
    args = parser.parse_args()
    gui.Application.instance.initialize()
    review = ReviewApp(
        images_txt=args.images_txt, cameras_txt=args.cameras_txt, image_dir=args.image_dir
    )
    fusion = resolve_startup_fusion(args.pcd, args.fusion)
    if args.pcd.is_file() or args.fusion is not None:
        review.open_source(args.pcd, fusion)
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
