import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote
from unittest.mock import patch

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pointcloud_extract_pcd as fusion
import pointcloud_crop as crop
import pointcloud_geometry as geometry
import pointcloud_gui as review
import pointcloud_report as report
import pointcloud_trajectory as trajectory
import yolo_segment_images as yolo
import pointcloud_vision_run as vision_run


IRISH_LABELS = {
    0: "windows", 1: "wooden floor", 2: "green panel", 3: "lights",
    4: "walls", 5: "ceiling", 6: "human", 7: "furnitures",
}


def cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=float)))


def sheet(a, b, constant, axis=2):
    a, b = np.meshgrid(a, b)
    points = np.column_stack([a.ravel(), b.ravel()])
    return np.insert(points, axis, constant, axis=1)


def cylinder_patch(count, height):
    rng = np.random.default_rng(42)
    angle, z = np.meshgrid(np.linspace(-0.9, 0.9, count), np.linspace(0, height, count))
    # Break the exact co-circular grid inside the patch, keeping its known boundary.
    angle[:, 1:-1] += rng.uniform(-0.16, 0.16, (count, count - 2)) * 1.8 / (count - 1)
    z[1:-1, :] += rng.uniform(-0.16, 0.16, (count - 2, count)) * height / (count - 1)
    return np.column_stack([np.cos(angle.ravel()), np.sin(angle.ravel()), z.ravel()])


class VisionTests(unittest.TestCase):
    def test_labels_are_model_specific(self):
        self.assertIn("Irish-Demo", str(yolo.DEFAULT_WEIGHTS))
        self.assertEqual(yolo.parse_class_filter(["windows", "wooden floor", "7"], IRISH_LABELS), {0, 1, 7})
        old = {"0": "wood", "1": "windows"}
        new = {str(k): v for k, v in IRISH_LABELS.items()}
        self.assertTrue(fusion.detection_allowed({"cls_id": 1, "cls_name": "windows"},
                                                fusion.parse_class_filter(["windows"], old)))
        self.assertTrue(fusion.detection_allowed({"cls_id": 0, "cls_name": "windows"},
                                                fusion.parse_class_filter(["windows"], new)))

    def test_unique_view_support_and_transitive_grouping(self):
        def det(image, ids, label="windows"):
            return {"image": image, "class": label, "point_ids": np.array(ids)}

        groups = fusion.group_detections_by_id_overlap([
            det("first", [0, 1]), det("first", [0, 1, 2]), det("second", [2, 3]),
            det("third", [3, 5]), det("unrelated", [10]), det("second", [0], "walls"),
        ])
        self.assertEqual(len(groups), 3)
        ids, counts, views = fusion.object_view_support(groups[0], min_views=2)
        np.testing.assert_array_equal(ids, [2, 3])
        np.testing.assert_array_equal(counts, [2, 2])
        self.assertEqual(views, ["first", "second", "third"])
        ids, _, _ = fusion.object_view_support(groups[1], min_views=2)
        self.assertEqual(ids.size, 0)

    def test_vision_loader_accepts_legacy_and_requires_matching_cloud(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.pcd"
            manifest = root / "fusion.json"
            instances = root / "instances"
            instances.mkdir()
            o3d.io.write_point_cloud(str(instances / "windows_01.pcd"), cloud([[0, 0, 0]]))
            payload = {"pcd": str(source), "objects": [
                {"name": "windows_01", "class": "windows", "unique_points": 1, "images": ["a.png"]}
            ]}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            element, = review.load_vision(manifest, source)
            self.assertEqual((element.label, element.views), ("windows", ("a.png",)))
            with self.assertRaisesRegex(ValueError, "different source"):
                review.load_vision(manifest, root / "other.pcd")
            payload["version"] = 2
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No per-element"):
                review.load_vision(manifest, source)


class LastFusionTests(unittest.TestCase):
    def _write_fusion(self, path, source):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pcd": str(source), "objects": []}), encoding="utf-8")
        return path

    def test_remember_last_fusion_and_prefer_it_on_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "all_raw_points.pcd"
            default = self._write_fusion(root / "pointcloud_extract" / "fusion.json", source)
            latest = self._write_fusion(root / "vision_runs" / "run_latest" / "fusion" / "fusion.json", source)
            pointer = root / "last_fusion.json"
            with patch.object(review, "SOURCE", source):
                self.assertEqual(review.remember_fusion(source, latest, pointer), pointer)
                saved = json.loads(pointer.read_text(encoding="utf-8"))
                self.assertEqual(Path(saved["pcd"]), source.resolve())
                self.assertEqual(Path(saved["fusion"]), latest.resolve())
                self.assertEqual(
                    review.resolve_startup_fusion(source, default=default, pointer=pointer),
                    latest.resolve(),
                )

    def test_missing_remembered_fusion_falls_back_to_default_extract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "all_raw_points.pcd"
            default = self._write_fusion(root / "pointcloud_extract" / "fusion.json", source)
            latest = self._write_fusion(root / "vision_runs" / "run_latest" / "fusion" / "fusion.json", source)
            pointer = root / "last_fusion.json"
            with patch.object(review, "SOURCE", source):
                review.remember_fusion(source, latest, pointer)
                latest.unlink()
                self.assertEqual(
                    review.resolve_startup_fusion(source, default=default, pointer=pointer),
                    default,
                )
                pointer.write_text("{", encoding="utf-8")
                self.assertEqual(
                    review.resolve_startup_fusion(source, default=default, pointer=pointer),
                    default,
                )

    def test_explicit_fusion_overrides_remembered_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "all_raw_points.pcd"
            default = self._write_fusion(root / "pointcloud_extract" / "fusion.json", source)
            latest = self._write_fusion(root / "vision_runs" / "run_latest" / "fusion" / "fusion.json", source)
            explicit = self._write_fusion(root / "manual" / "fusion.json", source)
            pointer = root / "last_fusion.json"
            with patch.object(review, "SOURCE", source):
                review.remember_fusion(source, latest, pointer)
                self.assertEqual(
                    review.resolve_startup_fusion(
                        source, explicit, default=default, pointer=pointer
                    ),
                    explicit,
                )
                self.assertIsNone(
                    review.resolve_startup_fusion(
                        root / "other.pcd", default=default, pointer=pointer
                    )
                )


class CropTests(unittest.TestCase):
    def test_incoming_fusion_can_be_valid_but_entirely_outside_crop(self):
        source = review.Element("V:one", "wall", "vision", cloud([[5, 0, 0]]))
        with patch.object(review, "load_vision", return_value=[source]):
            box = crop.crop_box((0, 0, 0), (2, 2, 2), 0, (0, 0, 1))
            elements, total = review.load_vision_for_review(None, None, box, require_elements=True)
        self.assertEqual((elements, total), ([], 1))
        self.assertIn("0/1", review.vision_load_message(elements, total, box))
        self.assertEqual(len(source.cloud.points), 1)

    def test_rotated_box_crops_detached_points_and_preserves_colors(self):
        rotation = crop.box_rotation((0, 1, 0), 32)
        center = np.array([4.0, -3.0, 7.0])
        points = np.array([[0, 0, 0], [1.9, 0.9, 0.4], [2.4, 0, 0], [0, 0, 0.8]])
        source = cloud(points @ rotation.T + center)
        colors = np.arange(12, dtype=float).reshape((4, 3)) / 12
        source.colors = o3d.utility.Vector3dVector(colors)
        result = source.crop(crop.crop_box(center, (4, 2, 1), 32, (0, 1, 0)))
        np.testing.assert_allclose(np.asarray(result.points), np.asarray(source.points)[:2])
        np.testing.assert_allclose(np.asarray(result.colors), colors[:2])
        self.assertEqual(len(source.points), 4)

    def test_fit_tracks_dominant_yaw_without_fitting_isolated_points(self):
        surface = sheet(np.linspace(-4, 4, 65), np.linspace(-1, 1, 21), 0)
        points = surface @ crop.box_rotation((0, 0, 1), 35).T + [1, 2, 0]
        points = np.concatenate((points, [[60, 70, 50], [-40, -40, 100]]))
        center, size, yaw = crop.fit_crop_box(points, (0, 0, 1))
        self.assertAlmostEqual(yaw, 35, delta=2)
        self.assertLess(size[0], 9)
        result = cloud(points).crop(crop.crop_box(center, size, yaw, (0, 0, 1)))
        self.assertGreater(len(result.points), len(surface) * 0.94)
        self.assertLess(len(result.points), len(points))
        with self.assertRaisesRegex(ValueError, "positive"):
            crop.crop_box(center, (4, 0, 1), yaw, (0, 0, 1))


class GeometryTests(unittest.TestCase):
    def test_calibrated_and_manual_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            samples = [[i, 1 if i < 10 else 8, 0, 0] for i in range(12)]
            np.savetxt(folder / "imu.txt", samples)
            data = {
                "log": "imu.txt", "time_column": 0, "accel_columns": [1, 2, 3],
                "stationary_interval": [1, 8],
                "sensor_to_cloud_rotation": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
            }
            config = folder / "imu.json"
            config.write_text(json.dumps(data), encoding="utf-8")
            np.testing.assert_allclose(geometry.calibrated_up(config).vector, [0, 0, 1])
            data["stationary_interval"] = [5, 11]
            config.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "too variable"):
                geometry.calibrated_up(config)
            data["sensor_to_cloud_rotation"][0][2] = 1
            config.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rotation"):
                geometry.calibrated_up(config)
        np.testing.assert_allclose(geometry.manual_up([0, 10, 0]).vector, [0, 1, 0])
        with self.assertRaises(ValueError):
            geometry.manual_up([0, 0, 0])

    def test_rotated_room_structural_patches(self):
        x, y = np.linspace(0, 4, 45), np.linspace(0, 3, 34)
        z = np.linspace(0.10, 2.90, 32)
        rotated = Rotation.from_euler("xy", [34, 20], degrees=True)
        beam = sheet(np.linspace(0.8, 3.2, 36), np.linspace(1.38, 1.62, 5), 2.65)
        points = np.vstack([
            sheet(x, y, 0), sheet(x, y, 3), sheet(y, z, 0, axis=0),
            sheet(y, z, 4, axis=0), beam,
        ])
        original = cloud(rotated.apply(points))
        o3d.utility.random.seed(11)
        settings = geometry.GeometrySettings(0.04, 0.02, 0.16, 20, 12)
        results = geometry.segment_structure(original, geometry.manual_up(rotated.apply([0, 0, 1])), settings)
        self.assertTrue({"floor", "wall", "ceiling", "beam candidate"} <= {r.label for r in results})
        self.assertEqual(sum(len(r.cloud.points) for r in results), len(original.voxel_down_sample(0.04).points))

    def test_clustering_separates_disconnected_points_and_noise(self):
        points = sheet(np.linspace(0, 0.2, 5), np.linspace(0, 0.2, 5), 0)
        groups, noise = geometry.cluster_indices(cloud(np.vstack([points, points + 2, [[9, 9, 9]]])), 0.08, 3)
        self.assertEqual([len(g) for g in groups], [25, 25])
        np.testing.assert_array_equal(noise, [50])


class AreaTests(unittest.TestCase):
    def test_observed_area_excludes_opening_and_scales_quadratically(self):
        points = sheet(np.linspace(0, 2, 41), np.linspace(0, 2, 41), 0)
        hole = np.all((points[:, :2] > 0.50001) & (points[:, :2] < 1.49999), axis=1)
        samples = cloud(Rotation.from_euler("y", 35, degrees=True).apply(points[~hole]))
        for mode in report.AREA_MODES:
            with self.subTest(mode=mode):
                native = report.estimate_area(samples, report.AreaSettings(0.085, mode=mode))
                metric = report.estimate_area(samples, report.AreaSettings(0.085, 0.5, mode))
                self.assertAlmostEqual(native.area, 3.0, delta=0.015)
                self.assertAlmostEqual(metric.area, 0.75, delta=0.004)
        self.assertEqual(report.AreaSettings(0.085, 0.5).units, "m²")

    def test_curved_area_uses_3d_after_fast_thinning(self):
        samples = cloud(cylinder_patch(55, 1.3))
        detailed = report.estimate_area(samples, report.AreaSettings(0.14, mode="Detailed"))
        with patch.object(report, "FAST_3D_BUDGET", 1700):
            fast = report.estimate_area(samples, report.AreaSettings(0.14))
            repeated = report.estimate_area(samples, report.AreaSettings(0.14))
        self.assertEqual(fast, repeated)
        self.assertEqual(fast.estimator, "local 3D ball pivoting")
        self.assertIn("Fast thinning:", fast.detail)
        self.assertLessEqual(fast.sample_points, 1700)
        self.assertGreater(detailed.sample_points, fast.sample_points)
        self.assertAlmostEqual(detailed.area, 2.34, delta=0.03)
        self.assertAlmostEqual(fast.area, 2.34, delta=0.08)
        self.assertFalse(samples.has_normals())

    def test_edge_limit_leaves_disconnected_patches_apart(self):
        plane = sheet(np.linspace(0, 1, 45), np.linspace(0, 1, 45), 0)
        curved = cylinder_patch(45, 1)
        for mode in report.AREA_MODES:
            for patch_points, offset, expected in ((plane, [1.5, 0, 0], 2.0), (curved, [0, 0, 1.5], 3.6)):
                with self.subTest(mode=mode, expected=expected):
                    samples = cloud(np.vstack([patch_points, patch_points + offset]))
                    measured = report.estimate_area(samples, report.AreaSettings(0.14, mode=mode))
                    self.assertAlmostEqual(measured.area, expected, delta=0.05)

    def test_fast_planar_edges_must_also_be_supported_in_3d(self):
        vertices = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
        triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        original = np.column_stack([vertices, [0, 0.1, 0, 0, 0]])
        self.assertAlmostEqual(report._supported_area(vertices, triangles, 1.0), 1.0)
        self.assertIsNone(report._supported_area(vertices, triangles, 1.0, support_vertices=original))

    def test_fast_over_budget_does_not_run_unbounded_reconstruction(self):
        samples = cloud(sheet(np.linspace(0, 2, 50), np.linspace(0, 2, 50), 0))
        with patch.object(report, "FAST_PLANAR_BUDGET", 50), patch.object(report, "Delaunay") as triangulate:
            result = report.estimate_area(samples, report.AreaSettings(0.14))
            triangulate.assert_not_called()
        self.assertIsNone(result.area)
        self.assertIn("budget exceeded", result.detail)
        self.assertIn("Detailed", result.detail)

    def test_no_area_for_collinear_or_sparse_samples(self):
        line = np.column_stack([np.linspace(0, 1, 35), np.zeros((35, 2))])
        self.assertIsNone(report.estimate_area(cloud(line), report.AreaSettings(0.1)).area)
        sparse = sheet(np.arange(5), np.arange(5), 0)
        self.assertIsNone(report.estimate_area(cloud(sparse), report.AreaSettings(0.1)).area)

    def test_exports_measurements_with_separate_method_subtotals(self):
        rows = [
            report.ReportRow("V:1", "<wall>", "vision", 200, report.Measurement(5.5, "test")),
            report.ReportRow("G:1", "floor", "geometry", 300, report.Measurement(2.5, "test")),
            report.ReportRow("G:2", "ceiling", "geometry", 10, report.Measurement(None, "none", "sparse")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            html, csv_path = report.write_report(Path(tmp) / "area", rows, report.AreaSettings(0.1))
            page = html.read_text(encoding="utf-8")
            self.assertIn("<dt>Area mode</dt><dd>Fast</dd>", page)
            self.assertIn("&lt;wall&gt;", page)
            self.assertIn("<td>geometry</td><td>1 of 2</td><td>2.5</td>", page)
            self.assertIn("<td>vision</td><td>1 of 1</td><td>5.5</td>", page)
            with csv_path.open(encoding="utf-8-sig", newline="") as file:
                data = list(csv.DictReader(file))
            self.assertEqual(data[0]["units"], "native units²")
            self.assertEqual(data[0]["area_mode"], "Fast")
            self.assertEqual(data[-1]["observed_area"], "")
            self.assertEqual(data[-1]["status"], "unmeasurable")
            self.assertIn("Class comparison", page)
            self.assertIn("<th>vision area</th>", page)
            self.assertIn("<th>geometry area</th>", page)
            self.assertNotIn("Overall observed area", page)
            self.assertNotIn(">8<", page)

    def _gallery_page(self, elements, rows):
        hold = tempfile.TemporaryDirectory()
        self.addCleanup(hold.cleanup)
        root = Path(hold.name)
        html_path = root / "report.html"
        gallery = report.export_element_assets(
            html_path, elements, rows, up=(0, 0, 1), units="native units²",
        )
        html, _ = report.write_report(html_path, rows, report.AreaSettings(0.1), gallery=gallery)
        return root, gallery, html.read_text(encoding="utf-8")

    def test_single_method_report_states_the_overall_area(self):
        points = sheet(np.linspace(0, 1, 8), np.linspace(0, 1, 8), 0)
        rows = [
            report.ReportRow("V:1", "wooden floor", "vision", len(points), report.Measurement(3.5, "test")),
            report.ReportRow("V:2", "wooden floor", "vision", len(points), report.Measurement(None, "none", "sparse")),
        ]
        elements = [
            review.Element("V:1", "wooden floor", "vision", cloud(points)),
            review.Element("V:2", "wooden floor", "vision", cloud(points + (2, 0, 0))),
        ]
        root, gallery, page = self._gallery_page(elements, rows)
        self.assertEqual(gallery.shots[0].image, "assets/class_vision_wooden_floor.png")
        self.assertIn("Overall observed area", page)
        self.assertIn("<strong>3.5</strong>", page)
        self.assertIn("1 of 2", page)
        self.assertNotIn("Class comparison", page)
        self.assertIn("assets/overview.png", page)
        self.assertIn('href="included.pcd"', page)
        self.assertTrue((root / "included.pcd").is_file())
        loaded = o3d.io.read_point_cloud(str(root / "included.pcd"))
        self.assertEqual(len(loaded.points), len(points) * 2)
        image = cv2.imdecode(np.frombuffer((root / "assets" / "overview.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        painted = np.rint(np.array(report.class_color("wooden floor", "vision")[::-1]) * 255).astype(np.uint8)
        self.assertGreater(int(np.count_nonzero(np.all(image == painted, axis=2))), 0)

    def test_two_methods_keep_separate_class_pictures_and_colors(self):
        floor = sheet(np.linspace(0, 1, 6), np.linspace(0, 1, 6), 0)
        wall = sheet(np.linspace(0, 1, 6), np.linspace(0, 1, 6), 0, axis=0)
        rows = [
            report.ReportRow("V:1", "wall", "vision", len(wall), report.Measurement(5.5, "test")),
            report.ReportRow("G:1", "wall", "geometry", len(wall), report.Measurement(2.5, "test")),
            report.ReportRow("G:2", "ceiling", "geometry", len(floor), report.Measurement(None, "none", "sparse")),
        ]
        elements = [
            review.Element("V:1", "wall", "vision", cloud(wall)),
            review.Element("G:1", "wall", "geometry", cloud(wall + (0, 0, 0.2))),
            review.Element("G:2", "ceiling", "geometry", cloud(floor + (0, 0, 1))),
        ]
        root, gallery, page = self._gallery_page(elements, rows)
        self.assertEqual(
            {Path(shot.image).name for shot in gallery.shots},
            {"class_vision_wall.png", "class_geometry_wall.png", "class_geometry_ceiling.png"},
        )
        self.assertIn("class_geometry_wall.png", page)
        self.assertNotIn("Overall observed area", page)
        loaded = o3d.io.read_point_cloud(str(root / "included.pcd"))
        colors = np.asarray(loaded.colors)
        self.assertEqual(len(loaded.points), len(wall) * 2 + len(floor))
        self.assertGreater(colors[:len(wall)].mean(), colors[len(wall):len(wall) * 2].mean())
        self.assertEqual(report.class_color("wall", "vision"), report.class_color("wall", "vision"))
        self.assertGreater(sum(report.class_color("wall", "vision")), sum(report.class_color("wall", "geometry")))


class ViewportTests(unittest.TestCase):
    def test_cluster_hues_survive_selection_and_geometry_replacement(self):
        colors = [review.cluster_color(i) for i in range(24)]
        self.assertEqual(len(set(colors)), len(colors))
        app = object.__new__(review.ReviewApp)
        original = review.Element("C1.1", "cluster", "cluster", cloud([[0, 0, 0]]), color=colors[0])
        app.elements = {original.id: original}
        unselected = app._element_material(original.id, 0, False)
        app.elements[original.id] = review.replace(original, cloud=cloud([[1, 0, 0]]))
        selected = app._element_material(original.id, 18, True)
        np.testing.assert_allclose(unselected.base_color, selected.base_color)
        np.testing.assert_allclose(selected.base_color[:3], colors[0])
        self.assertGreater(selected.point_size, unselected.point_size)

    def test_picking_prefers_front_point_and_ignores_points_behind_camera(self):
        perspective = np.array([
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -0.5], [0, 0, -1, 0],
        ])
        points = np.array([[0, 0, -4], [0, 0, -2], [0, 0, 2], [1, 0, -1]])
        self.assertEqual(review.pick_depth(points, perspective, 50, 50, 100, 100, 3), 2)
        self.assertEqual(review.pick_depth(points, perspective, 10, 50, 100, 100, 3), np.inf)


class TrajectoryTests(unittest.TestCase):
    @staticmethod
    def poses():
        # Deliberately unordered, with unpadded frame names and nontrivial R.
        rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        return {
            f"frame{i}.png": {"R": rot, "t": -rot @ coords, "cam_id": 1}
            for i, coords in ((10, [6, 8, 0]), (11, [6, 9, 0]), (1, [0, 0, 0]),
                              (2, [0, 3, 0]), (3, [0, 8, 0]), (4, [1, 8, 0]))
        }

    def test_orders_camera_centers_and_accumulates_3d_distance(self):
        data = trajectory.Trajectory.from_poses(self.poses())
        self.assertEqual(data.names, tuple(f"frame{i}.png" for i in [1, 2, 3, 4, 10, 11]))
        np.testing.assert_allclose(data.centers[4], [6, 8, 0], atol=1e-10)
        np.testing.assert_allclose(data.distance, [0, 3, 8, 9, 14, 15])
        self.assertNotAlmostEqual(data.distance[4], np.linalg.norm(data.centers[4]))
        self.assertEqual(trajectory.trajectory_plot(data, up=(0, 1, 0)).shape, (670, 1000, 3))

    def test_suggestions_keep_anchors_and_skip_missing_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for n in (1, 2, 4, 10, 11):
                (path / f"frame{n}.png").touch()
            data = trajectory.Trajectory.from_poses(self.poses(), path)
            manual = ("frame11.png", "frame2.png", "frame2.png")
            coverage = trajectory.plan_coverage(data, manual, "frame1.png", "frame10.png", 9)
            self.assertEqual(coverage.manual, ("frame2.png", "frame11.png"))
            self.assertEqual(coverage.suggested, ("frame4.png",))
            np.testing.assert_allclose([x[2] for x in coverage.before], [3, 11])
            np.testing.assert_allclose([x[2] for x in coverage.after], [3, 6, 5])
            self.assertNotIn("frame3.png", data.available)
            self.assertIn("'frame2.png' 'frame4.png' 'frame11.png'",
                          trajectory.yolo_command((*coverage.suggested, *coverage.manual)))
            self.assertIn("--image-dir 'custom'' scan' --images",
                          trajectory.yolo_command(coverage.suggested, Path("custom' scan")))

    def test_spacing_stops_when_only_repeated_positions_remain(self):
        names = ("1.png", "2.png", "3.png", "4.png", "5.png")
        distance = np.array([0, 0, 3, 3, 6], dtype=float)
        data = trajectory.Trajectory(names, {}, np.empty((5, 3)), distance, frozenset(names))
        coverage = trajectory.plan_coverage(data, (names[0], names[-1]), names[0], names[-1], 3)
        self.assertEqual(coverage.suggested, (names[2],))
        self.assertEqual(max(gap[2] for gap in coverage.after), 3)

    def test_library_budget_keeps_manual_and_covers_usable_endpoints(self):
        names = tuple(f"{i}.png" for i in range(12))
        distance = np.array([0, 1, 2, 3, 4, 5, 6, 12, 21, 22, 23, 24], dtype=float)
        eligible = frozenset(names[1:-1])
        data = trajectory.Trajectory(names, {}, np.empty((len(names), 3)), distance, eligible)
        baseline = (names[2], "absent.png")
        coverage = trajectory.plan_library_coverage(data, baseline, 2)
        self.assertEqual(coverage.manual, baseline)
        self.assertEqual(coverage.suggested, (names[1], names[7], names[8], names[10]))
        self.assertEqual(len(set(coverage.suggested + coverage.manual) & eligible), 5)
        self.assertEqual(coverage.interval, (1, 10))
        self.assertLess(max(g[2] for g in coverage.after), max(g[2] for g in coverage.before))
        no_room = trajectory.plan_library_coverage(data, baseline, 50)
        self.assertEqual(no_room.suggested, ())

    def test_camera_and_cloud_share_the_confirmed_up_projection(self):
        cameras = np.array([[0, 0, 0], [1, 0, 3], [2, 0, 6]])
        cloud_xyz = np.array([[0, 50, 0], [1, -5, 3], [2, 200, 6], [10, 0, 2]])
        projected, background = trajectory.top_down_pixels(cameras, cloud_xyz, up=(0, 1, 0))
        np.testing.assert_allclose(projected, background[:3])
        path = trajectory.Trajectory(("a", "b", "c"), {}, cameras, np.array([0, 1, 2]), frozenset())
        empty = trajectory.trajectory_plot(path, up=(0, 1, 0))
        with_cloud = trajectory.trajectory_plot(path, up=(0, 1, 0), cloud_points=cloud_xyz)
        self.assertFalse(np.array_equal(empty[80:451], with_cloud[80:451]))

    def test_analysis_distinguishes_zero_unknown_and_fused(self):
        review_data = trajectory.CameraReview(
            None, ("manual.png",), frozenset({"positive.png"}), None, None,
            detection_counts={"positive.png": 4, "zero.png": 0},
        )
        data = {frame.name: frame for frame in trajectory.frame_analysis(
            review_data, ("manual.png",), ("future.png", "zero.png"),
        )}
        self.assertEqual(data["zero.png"].yolo_status, "0 detections")
        self.assertEqual(data["future.png"].yolo_status, "Not recorded")
        self.assertTrue(data["manual.png"].manual)
        self.assertNotEqual(data["zero.png"].fused, data["positive.png"].fused)

    def test_between_frame_details_distinguish_skipped_and_unavailable_photos(self):
        names = ("1.png", "2.png", "3.png", "4.png", "5.png", "6.png", "7.tiff", "8.png")
        path = trajectory.Trajectory(
            names, {}, np.zeros((8, 3)), np.array([0, 1, 2, 4, 8, 9, 10, 11], dtype=float),
            frozenset((names[0], names[1], names[3], names[5], names[6], names[7])),
        )
        shown = (names[0], names[3], names[5], names[7], "unknown.png")
        data = trajectory.CameraReview(path, shown, frozenset(), None, None)
        frames = trajectory.frame_analysis(data, shown, ())
        self.assertIsNone(frames[0].previous_gap)
        self.assertEqual((frames[1].distance, frames[1].previous_gap.distance), (4, 4))
        self.assertEqual((frames[1].previous_gap.poses, frames[1].previous_gap.usable_photos), (2, 1))
        self.assertIn("usable", frames[1].previous_gap.availability)
        self.assertEqual((frames[2].distance, frames[2].previous_gap.distance), (9, 5))
        self.assertEqual(frames[2].previous_gap.availability, "No local photos")
        self.assertEqual(frames[3].previous_gap.availability, "No YOLO-compatible local photos")
        self.assertIsNone(frames[4].previous_gap)
        with tempfile.TemporaryDirectory() as tmp:
            camera = trajectory.CameraReport(None, None, (), (), None, frames)
            html, _ = report.write_report(Path(tmp) / "coverage", (), report.AreaSettings(0.1), camera=camera)
            page = html.read_text(encoding="utf-8")
            self.assertIn("4.png → 5.000", page)
            self.assertIn("1 local / 1 usable", page)
            self.assertIn("No local photos", page)

    def test_irish_demo_observed_gap(self):
        if not fusion.DEFAULT_IMAGES_TXT.is_file() or not (fusion.DEFAULT_IMAGE_DIR / "00350.png").is_file():
            self.skipTest("Irish Demo COLMAP scan is not installed")
        path = trajectory.Trajectory.from_poses(fusion.read_image_poses(fusion.DEFAULT_IMAGES_TXT), fusion.DEFAULT_IMAGE_DIR)
        key = ("00350.png", "01607.png")
        gap = trajectory.camera_gaps(path, [key])[key]
        self.assertEqual((gap.poses, gap.local_photos, gap.usable_photos), (1256, 0, 0))
        self.assertAlmostEqual(gap.distance, 46.176, places=3)

    def test_failed_vision_run_is_isolated_and_never_activates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scan.pcd"
            intrinsics, poses = root / "cameras.txt", root / "images.txt"
            frame = "1.png"
            prior = root / "fusion.json"
            prior.write_text("unchanged", encoding="utf-8")
            for path in (source, intrinsics, poses, root / frame):
                path.touch()
            data = trajectory.Trajectory((frame,), {}, np.zeros((1, 3)), np.zeros(1), frozenset({frame}))
            app = trajectory.CameraReview(data, (frame,), frozenset(), root, intrinsics, images_txt=poses)
            for fail_stage in (1, 2):
                executed = []
                loaded = []

                def fake_stage(args, log, on_line):
                    executed.append(args)
                    on_line(f"=== {frame} ===")
                    log.write("fake failure context\n")
                    if len(executed) == fail_stage:
                        raise RuntimeError("test failure")

                with self.assertRaisesRegex(RuntimeError, r"(?s)test failure.*pipeline.log"):
                    vision_run.run_vision(
                        source, app, (frame,), (frame,), lambda _: None, loaded.append,
                        root=root / "runs", run_stage=fake_stage,
                    )
                self.assertEqual(len(executed), fail_stage)
                self.assertFalse(loaded)
                self.assertEqual(prior.read_text(encoding="utf-8"), "unchanged")
            runs = list((root / "runs").iterdir())
            self.assertEqual(len(runs), 2)
            self.assertTrue(all((run / "pipeline.log").is_file() for run in runs))

    def test_completed_vision_run_validates_output_before_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, intrinsics, poses = (root / n for n in ("scan.pcd", "cameras.txt", "images.txt"))
            frame = "1.png"
            for path in (source, intrinsics, poses, root / frame):
                path.touch()
            data = trajectory.Trajectory((frame,), {}, np.zeros((1, 3)), np.zeros(1), frozenset({frame}))
            app = trajectory.CameraReview(data, (frame,), frozenset(), root, intrinsics, images_txt=poses)

            def fake_stage(args, log, on_line):
                if "--images" in args:
                    self.assertEqual(args[-1], frame)
                    return
                self.assertEqual(args[args.index("--images-txt") + 1], str(poses))
                output = Path(args[args.index("--output-dir") + 1])
                output.mkdir()
                for name in ("element.pcd", "element.npy"):
                    (output / name).touch()
                (output / "fusion.json").write_text(json.dumps({
                    "selected_images": [frame], "detection_counts": {frame: 2},
                    "objects": [{"pcd_path": "element.pcd", "ids_path": "element.npy"}],
                }), encoding="utf-8")

            validate = lambda path: json.loads(path.read_text(encoding="utf-8"))["manual_images"]
            path, result = vision_run.run_vision(
                source, app, (frame,), (frame,), lambda _: None, validate,
                root=root / "runs", run_stage=fake_stage,
            )
            self.assertEqual(result, [frame])
            self.assertEqual(path.parent.name, "fusion")
            self.assertTrue((path.parent.parent / "pipeline.log").is_file())

    def test_successful_run_removes_earlier_run_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, intrinsics, poses = (root / n for n in ("scan.pcd", "cameras.txt", "images.txt"))
            frame = "1.png"
            for path in (source, intrinsics, poses, root / frame):
                path.touch()
            data = trajectory.Trajectory((frame,), {}, np.zeros((1, 3)), np.zeros(1), frozenset({frame}))
            app = trajectory.CameraReview(data, (frame,), frozenset(), root, intrinsics, images_txt=poses)
            runs = root / "runs"
            for name in ("run_old", "run_failed"):
                folder = runs / name
                folder.mkdir(parents=True)
                (folder / "pipeline.log").write_text(name, encoding="utf-8")

            def fake_stage(args, log, on_line):
                if "--images" in args:
                    return
                output = Path(args[args.index("--output-dir") + 1])
                output.mkdir()
                for name in ("element.pcd", "element.npy"):
                    (output / name).touch()
                (output / "fusion.json").write_text(json.dumps({
                    "selected_images": [frame], "detection_counts": {frame: 1},
                    "objects": [{"pcd_path": "element.pcd", "ids_path": "element.npy"}],
                }), encoding="utf-8")

            path, _ = vision_run.run_vision(
                source, app, (frame,), (), lambda _: None, lambda manifest: manifest,
                root=runs, run_stage=fake_stage,
            )
            self.assertEqual([item.name for item in runs.iterdir()], [path.parent.parent.name])
            self.assertTrue((path.parent.parent / "pipeline.log").is_file())

    def test_prune_working_snapshots_keeps_named_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            current = folder / "all_raw_points_20261218_155803_123456.pcd"
            older = folder / "all_raw_points_20261218_140000_000001.pcd"
            saved = folder / "all_raw_points_working.pcd"
            for path in (current, older, saved):
                path.write_bytes(b"pcd")
            removed = review.prune_working_snapshots(current, folder)
            self.assertEqual(removed, (older,))
            self.assertTrue(current.is_file())
            self.assertTrue(saved.is_file())
            self.assertFalse(older.exists())

    def test_new_calibration_metadata_and_custom_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poses = root / "images.txt"
            poses.write_text("1 1 0 0 0 0 0 0 1 frame one.png\n\n", encoding="utf-8")
            photo = root / "frame one.png"
            photo.touch()
            intrinsics = root / "cameras.txt"
            intrinsics.write_text("1 SIMPLE_PINHOLE 8 8 4 4 4\n", encoding="utf-8")
            manifest = root / "fusion.json"
            payload = {"images": [photo.name], "per_image_points": {}, "selected_images": [photo.name]}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            custom = trajectory.load_camera_review(root / "custom.pcd", manifest)
            self.assertIsNone(custom.trajectory)
            self.assertTrue(any("--images-txt" in note for note in custom.notes))
            self.assertTrue(any("Load COLMAP" in note for note in custom.notes))
            payload.update(images_txt=str(poses), cameras_txt=str(intrinsics), image_dir=str(root))
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            custom = trajectory.load_camera_review(root / "custom.pcd", manifest)
            self.assertEqual(custom.trajectory.names, (photo.name,))
            self.assertEqual(custom.trajectory.available, {photo.name})
            self.assertEqual(custom.manual, (photo.name,))
            self.assertFalse(custom.fused)
            self.assertTrue(np.allclose(fusion.read_cameras(intrinsics)[1]["K"],
                                        [[4, 0, 4], [0, 4, 4], [0, 0, 1]]))

    def test_resolve_colmap_folder_and_model_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Colmap"
            model = root / "sparse" / "0"
            images = root / "images"
            model.mkdir(parents=True)
            images.mkdir()
            (model / "images.txt").write_text("1 1 0 0 0 0 0 0 1 1.png\n\n", encoding="utf-8")
            (model / "cameras.txt").write_text("1 SIMPLE_PINHOLE 8 8 4 4 4\n", encoding="utf-8")
            self.assertEqual(
                trajectory.resolve_colmap_folder(root),
                ((model / "images.txt").resolve(), (model / "cameras.txt").resolve(), images.resolve()),
            )
            self.assertEqual(
                trajectory.resolve_colmap_folder(model),
                ((model / "images.txt").resolve(), (model / "cameras.txt").resolve(), images.resolve()),
            )
            self.assertEqual(
                trajectory.resolve_colmap_model_file(model / "cameras.txt"),
                ((model / "images.txt").resolve(), (model / "cameras.txt").resolve(), images.resolve()),
            )
            with self.assertRaisesRegex(ValueError, "COLMAP folder not found"):
                trajectory.resolve_colmap_folder(Path(tmp) / "missing")
            loaded = trajectory.load_camera_review(
                Path(tmp) / "custom.pcd",
                images_txt=model / "images.txt",
                cameras_txt=model / "cameras.txt",
                image_dir=images,
            )
            self.assertEqual(loaded.trajectory.names, ("1.png",))

    def test_camera_render_occludes_farther_points_across_chunks(self):
        points = np.array([[0, 0, 3], [0, 0, 1], [1, 0, 1], [0, 0, -1]], dtype=float)
        colors = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=float)
        pose = {"R": np.eye(3), "t": np.zeros(3)}
        camera = {"K": np.array([[2, 0, 3], [0, 2, 3], [0, 0, 1]]), "height": 8, "width": 8}
        image, pixels = trajectory.render_camera_cloud(points, colors, pose, camera, chunk_size=1)
        self.assertEqual(pixels, 2)
        np.testing.assert_array_equal(image[3, 3], [0, 0, 255])
        np.testing.assert_array_equal(image[3, 5], [0, 255, 0])

    def test_portable_gallery_links_and_missing_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = "frame&1.png"
            png = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))[1].tobytes()
            (root / frame).write_bytes(png)
            cameras = root / "cameras.txt"
            cameras.write_text("1 PINHOLE 8 8 4 4 4 4\n", encoding="utf-8")
            poses = {frame: {"R": np.eye(3), "t": np.zeros(3), "cam_id": 1}}
            data = trajectory.Trajectory.from_poses(poses, root)
            review_data = trajectory.CameraReview(data, (frame,), frozenset({frame}), root, cameras)
            output = root / "area report.html"
            gallery = trajectory.export_camera_assets(
                output, review_data, [frame, "missing.png"], None, cloud([[0, 0, 2]]),
            )
            view, missing = gallery.views
            self.assertIsNone(missing.photo)
            self.assertIn("unavailable", missing.note)
            for url in (gallery.plot, view.photo, view.cloud):
                self.assertTrue((root / unquote(url)).is_file())
            self.assertEqual((root / unquote(view.photo)).read_bytes(), png)
            rows = [report.ReportRow("V:1", "wall", "vision", 1, report.Measurement(None, "none"), (frame,))]
            html, csv_path = report.write_report(output, rows, report.AreaSettings(0.1), camera=gallery)
            page = html.read_text(encoding="utf-8")
            self.assertIn(f'href="#{view.anchor}">frame&amp;1.png</a>', page)
            self.assertIn(f'id="{view.anchor}"', page)
            self.assertIn(view.cloud, page)
            self.assertIn("Not used in fusion", page)
            _, baseline = report.write_report(root / "without views", rows, report.AreaSettings(0.1))
            self.assertEqual(csv_path.read_bytes(), baseline.read_bytes())
            expected_csv = csv_path.read_bytes()
            html, no_csv = report.write_report(output, (), report.AreaSettings(0.1), camera=gallery, include_csv=False)
            self.assertIsNone(no_csv)
            self.assertEqual(csv_path.read_bytes(), expected_csv)
            self.assertIn("Per-frame analysis status", html.read_text(encoding="utf-8"))

    def _fill_pack(self, staging, review_data, rows, marker):
        html = staging / "report.html"
        gallery = trajectory.export_camera_assets(
            html, review_data, ["frame.png"], None, cloud([[0, 0, 2]]),
        )
        report.write_report(html, rows, report.AreaSettings(0.1), camera=gallery)
        (staging / "marker.txt").write_text(marker, encoding="utf-8")
        return gallery

    def test_publish_replaces_one_pack_and_keeps_the_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = "frame.png"
            png = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))[1].tobytes()
            (root / frame).write_bytes(png)
            cameras = root / "cameras.txt"
            cameras.write_text("1 PINHOLE 8 8 4 4 4 4\n", encoding="utf-8")
            poses = {frame: {"R": np.eye(3), "t": np.zeros(3), "cam_id": 1}}
            data = trajectory.Trajectory.from_poses(poses, root)
            review_data = trajectory.CameraReview(data, (frame,), frozenset({frame}), root, cameras)
            rows = [report.ReportRow("V:1", "wall", "vision", 1, report.Measurement(None, "none"), (frame,))]
            pack = root / "area_report"
            other = root / "camera_report"

            report.publish_report_directory(pack, lambda staging: self._fill_pack(staging, review_data, rows, "first"))
            report.publish_report_directory(other, lambda staging: self._fill_pack(staging, review_data, rows, "other"))
            report.publish_report_directory(pack, lambda staging: self._fill_pack(staging, review_data, rows, "second"))

            self.assertEqual((pack / "marker.txt").read_text(encoding="utf-8"), "second")
            self.assertEqual((other / "marker.txt").read_text(encoding="utf-8"), "other")
            page = (pack / "report.html").read_text(encoding="utf-8")
            self.assertIn("assets/trajectory.png", page)
            self.assertTrue((pack / "report.csv").is_file())
            self.assertTrue((pack / "assets" / "trajectory.png").is_file())
            self.assertTrue((other / "assets" / "trajectory.png").is_file())
            self.assertFalse(any("assets_" in path.name for path in root.iterdir()))
            self.assertEqual(report.report_pack_path(root / "area_report.html"), pack)

    def test_failed_publish_keeps_the_previous_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = "frame.png"
            png = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))[1].tobytes()
            (root / frame).write_bytes(png)
            cameras = root / "cameras.txt"
            cameras.write_text("1 PINHOLE 8 8 4 4 4 4\n", encoding="utf-8")
            poses = {frame: {"R": np.eye(3), "t": np.zeros(3), "cam_id": 1}}
            data = trajectory.Trajectory.from_poses(poses, root)
            review_data = trajectory.CameraReview(data, (frame,), frozenset({frame}), root, cameras)
            rows = [report.ReportRow("V:1", "wall", "vision", 1, report.Measurement(None, "none"), (frame,))]
            pack = root / "area_report"
            report.publish_report_directory(pack, lambda staging: self._fill_pack(staging, review_data, rows, "kept"))
            previous = (pack / "report.html").read_text(encoding="utf-8")

            def fail(staging):
                (staging / "report.html").write_text("replacement", encoding="utf-8")
                raise OSError("disk full")

            with self.assertRaises(OSError):
                report.publish_report_directory(pack, fail)
            self.assertEqual((pack / "report.html").read_text(encoding="utf-8"), previous)
            self.assertTrue((pack / "assets" / "trajectory.png").is_file())
            self.assertFalse(any(path.name.startswith(".area_report") for path in root.iterdir()))


class WorkingCloudSaveTests(unittest.TestCase):
    def _colored_cloud(self):
        sample = cloud([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        sample.colors = o3d.utility.Vector3dVector(np.tile([0.2, 0.4, 0.6], (3, 1)))
        return sample

    def test_write_working_cloud_keeps_colors_and_refuses_the_source_path(self):
        sample = self._colored_cloud()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scan.pcd"
            saved = root / "scan_working.pcd"
            self.assertTrue(o3d.io.write_point_cloud(str(source), sample))
            original = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "not overwritten"):
                review.write_working_cloud(sample, source, source)
            self.assertEqual(source.read_bytes(), original)
            written = review.write_working_cloud(sample, saved, source)
            loaded = review.read_cloud(written)
            self.assertEqual(written, saved.resolve())
            self.assertEqual(len(loaded.points), 3)
            np.testing.assert_allclose(np.asarray(loaded.colors), np.asarray(sample.colors), atol=1 / 255)
            self.assertEqual(source.read_bytes(), original)

    def test_snapshot_path_uses_the_source_stem(self):
        path = review.working_snapshot_path(Path("all_raw_points.pcd"), folder=Path("working_clouds"))
        self.assertEqual(path.parent, Path("working_clouds"))
        self.assertTrue(path.name.startswith("all_raw_points_"))
        self.assertEqual(path.suffix, ".pcd")


if __name__ == "__main__":
    unittest.main()
