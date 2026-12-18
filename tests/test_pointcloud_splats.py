"""Checks for scan-initialized Gaussian PLY export."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pointcloud_crop as crop
import pointcloud_splats as splats


def colored_plane():
    axis = np.linspace(0, 1.2, 25)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    colors = np.column_stack((
        np.full(len(points), 0.2),
        np.full(len(points), 0.5),
        np.full(len(points), 0.8),
    ))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


class SplatExportTests(unittest.TestCase):
    def test_plane_gaussians_keep_color_and_thin_along_the_normal(self):
        cloud = colored_plane()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "plane.pcd"
            self.assertTrue(o3d.io.write_point_cloud(str(source), cloud))
            loaded = splats.load_colored_cloud(source)
            sidecar = splats.convert_cloud(source, Path(tmp) / "preview", target=10_000)
            data = splats.read_splat_ply(Path(tmp) / "preview" / "scene.ply")
            page = (Path(tmp) / "preview" / "index.html").read_text(encoding="utf-8")
            settings = json.loads((Path(tmp) / "preview" / "settings.json").read_text(encoding="utf-8"))

        self.assertEqual(sidecar["retained_points"], len(data))
        self.assertEqual(sidecar["source_points"], len(loaded.points))
        self.assertEqual(sidecar["retained_points"], len(loaded.points))
        self.assertEqual(sidecar["voxel"], 0.0)
        self.assertTrue(np.isfinite(np.column_stack([data[name] for name in splats.SPLAT_FIELDS])).all())

        colors = np.column_stack((data["f_dc_0"], data["f_dc_1"], data["f_dc_2"])) * splats.SH_C0 + 0.5
        np.testing.assert_allclose(colors, np.asarray(loaded.colors), atol=1e-5)

        scales = np.exp(np.column_stack((data["scale_0"], data["scale_1"], data["scale_2"])))
        self.assertTrue(np.all(scales > 0))
        self.assertTrue(np.all(scales[:, 2] < scales[:, 0]))
        self.assertTrue(np.all(scales[:, 2] < scales[:, 1]))

        normals = np.column_stack((data["nx"], data["ny"], data["nz"]))
        self.assertGreater(np.median(np.abs(normals[:, 2])), 0.95)
        rotations = Rotation_matrices(data)
        alignment = np.abs(np.sum(rotations[:, :, 2] * normals, axis=1))
        self.assertGreater(np.median(alignment), 0.98)

        opacity = 1.0 / (1.0 + np.exp(-data["opacity"]))
        np.testing.assert_allclose(opacity, splats.OPACITY, atol=1e-5)
        self.assertIn(f"{len(data):,} initialized Gaussians", page)
        self.assertIn("scene.ply", page)
        self.assertEqual(settings["version"], 2)
        self.assertTrue((Path(splats.VIEWER) / "index.js").is_file())

    def test_crop_drops_outliers_before_gaussian_export(self):
        plane = colored_plane()
        points = np.vstack((np.asarray(plane.points), [[8.0, 8.0, 8.0], [8.1, 8.0, 8.0], [8.0, 8.1, 8.0]]))
        colors = np.vstack((np.asarray(plane.colors), np.full((3, 3), 0.9)))
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.colors = o3d.utility.Vector3dVector(colors)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "noisy.pcd"
            crop_file = Path(tmp) / "crop.json"
            self.assertTrue(o3d.io.write_point_cloud(str(source), cloud))
            crop.save_crop(crop_file, [0.6, 0.6, 0.0], [1.6, 1.6, 0.4], 0.0, [0, 0, 1])
            sidecar = splats.convert_cloud(source, Path(tmp) / "preview", target=10_000, crop=crop.load_crop(crop_file))
            data = splats.read_splat_ply(Path(tmp) / "preview" / "scene.ply")
        self.assertTrue(sidecar["cropped"])
        self.assertEqual(sidecar["source_points"], len(points))
        self.assertEqual(sidecar["cropped_points"], len(plane.points))
        self.assertEqual(len(data), len(plane.points))
        self.assertLess(float(np.max(data["x"])), 2.0)

    def test_missing_colors_are_rejected(self):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.eye(3)))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "plain.pcd"
            self.assertTrue(o3d.io.write_point_cloud(str(source), cloud))
            with self.assertRaises(ValueError):
                splats.convert_cloud(source, Path(tmp) / "preview")


def Rotation_matrices(data):
    from scipy.spatial.transform import Rotation

    quat = np.column_stack((data["rot_1"], data["rot_2"], data["rot_3"], data["rot_0"]))
    return Rotation.from_quat(quat).as_matrix()


if __name__ == "__main__":
    unittest.main()
