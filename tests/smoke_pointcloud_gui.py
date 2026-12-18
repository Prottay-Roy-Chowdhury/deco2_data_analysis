"""Desktop smoke test using the local Irish Demo scan and vision output."""

import csv
import faulthandler
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import unquote
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pointcloud_gui as gui_app
from test_pointcloud_review import IRISH_LABELS, cloud, sheet


def wait(app, predicate, description, timeout=60):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline or not app.run_one_tick():
            raise RuntimeError(f"Timed out or window closed while {description}")


def check_cluster_display(review, app, path):
    patch_points = sheet(np.linspace(-0.2, 0.2, 9), np.linspace(-0.2, 0.2, 9), 0)
    sample = cloud(np.vstack([patch_points - [1, 0, 0], patch_points + [1, 0, 0], [[0, 0, 0]]]))
    sample.paint_uniform_color([0.1, 0.2, 0.3])
    assert gui_app.o3d.io.write_point_cloud(str(path), sample)
    review.open_source(path)
    wait(app, lambda: not review.busy, "loading synthetic clusters")
    review.target.selected_index = 0
    review.voxel.set_value(0.02)
    review.cluster_radius.set_value(0.08)
    review.cluster_min.set_value(3)
    review.show_geometry.checked = False
    review.isolate.checked = True
    review._split()
    wait(app, lambda: not review.busy, "clustering the working cloud")
    first, second, noise = review.elements.values()
    assert review.active == first.id and review._visible_ids() == [first.id, second.id]
    assert not review.show_source.checked and review.show_geometry.checked and not review.isolate.checked
    assert first.color != second.color and not noise.included and noise.color == gui_app.CLUSTER_NOISE_COLOR
    np.testing.assert_allclose(np.asarray(first.cloud.colors), np.tile([0.1, 0.2, 0.3], (81, 1)), atol=1/255)

    app.run_one_tick()
    frame = review.viewport.frame
    camera = review.viewport.scene.camera
    point = np.asarray(review.drawn[second.id].points)[0]
    clip = camera.get_projection_matrix() @ camera.get_view_matrix() @ np.r_[point, 1]
    x, y = clip[:2] / clip[3]
    picked = review._pick_at((x + 1) * frame.width / 2, (1 - y) * frame.height / 2)
    assert picked == second.id and review.active == second.id
    color = second.color
    review.target.selected_index = 1
    review.voxel.set_value(0.1)
    review._downsample()
    wait(app, lambda: not review.busy, "downsampling a colored cluster")
    assert len(second.cloud.points) < 81 and second.color == color
    np.testing.assert_allclose(review._element_material(second.id, 0, True).base_color[:3], color)

    review.show_source.checked = True
    review._layer_changed()
    review.cluster_min.set_value(1000)
    with patch.object(review, "_error") as on_error:
        review._split()
        wait(app, lambda: not review.busy, "handling a split with no clusters")
        on_error.assert_called_once()
    assert review.show_source.checked and review.active == second.id and review.elements[second.id] is second
    review.show_source.checked = False
    review._layer_changed()
    review._reset_working()
    assert not review.elements and review.working is review.source and review.show_source.checked


def main():
    assert gui_app.SOURCE.is_file(), "Local source PCD is required"
    assert gui_app.FUSION.is_file(), "Run both Irish Demo vision scripts first"
    manifest = json.loads(gui_app.FUSION.read_text(encoding="utf-8"))
    assert manifest["class_names"] == {str(key): label for key, label in IRISH_LABELS.items()}
    for obj in manifest["objects"]:
        ids = np.load(gui_app.FUSION.parent / obj["ids_path"], allow_pickle=False)
        assert len(ids) == obj["unique_points"] and np.all(ids[1:] > ids[:-1])
        assert obj["images"]

    app = gui_app.gui.Application.instance
    faulthandler.dump_traceback_later(35, repeat=True)
    app.initialize()
    remember_patch = patch.object(gui_app, "remember_fusion")
    remember_patch.start()
    try:
        review = gui_app.ReviewApp()
        print("Created review window", flush=True)
        app.run_one_tick()
        review.open_source(gui_app.SOURCE, gui_app.FUSION)
        wait(app, lambda: not review.busy, "loading scan and vision results")
        assert len(review.source.points) > 1_000_000, review.status.text
        assert len(review.elements) == len(manifest["objects"]), review.status.text
        print(f"Loaded {len(review.source.points):,} source points and {len(review.elements)} elements", flush=True)
        assert review.trajectory_chart.visible and review.camera_review.trajectory is not None, review.trajectory_note.text
        assert len(review.camera_review.trajectory.names) == 3962
        frames, omitted = review._planned_frames()
        assert len(frames) == 23 and not omitted
        assert frames[0] == "00001.png" and frames[-1] == "03962.png"
        assert review.vision_path == gui_app.FUSION, "Opening the app must not launch inference"
        old_elements, old_working, old_camera = review.elements, review.working, review.camera_review
        old_source_path = review.source_path
        fused_sources = []
        errors = []

        def fail_unedited(source, *_args, **_kwargs):
            fused_sources.append(Path(source).resolve())
            raise RuntimeError("test stage failure")

        with patch.object(gui_app, "run_vision", side_effect=fail_unedited), \
                patch.object(review, "_error", side_effect=errors.append):
            review._run_vision()
            wait(app, lambda: not review.busy, "handling a failed vision run")
        assert errors == ["test stage failure"] and review.vision_path == gui_app.FUSION
        assert fused_sources == [old_source_path.resolve()]
        assert review.source_path == old_source_path
        assert review.elements is old_elements and review.working is old_working and review.camera_review is old_camera
        review._suggest_frames()
        assert review.coverage.manual == ("03522.png", "03594.png", "03961.png")
        assert review.coverage.suggested == ("03783.png",)
        output_dir = gui_app.FUSION.parent.parent
        names_output = output_dir / "camera_frames_smoke.txt"
        review.save_frame_list(names_output)
        wait(app, lambda: not review.busy, "saving frame list")
        assert "'03522.png' '03594.png' '03783.png' '03961.png'" in names_output.read_text(encoding="utf-8")
        print(f"Suggested frame: {review.coverage.suggested[0]}", flush=True)
        review.show_source.checked = False
        review._layer_changed()
        app.run_one_tick()
        frame = review.viewport.frame
        camera = review.viewport.scene.camera
        points = np.vstack([np.asarray(cloud.points)[::100] for cloud in review.drawn.values()])
        clip = np.column_stack((points, np.ones(len(points)))) @ (
            camera.get_projection_matrix() @ camera.get_view_matrix()
        ).T
        inside = (clip[:, 3] > 0) & (np.abs(clip[:, :3]) < clip[:, 3, None]).all(axis=1)
        assert inside.any(), "No vision cloud visible in viewport"
        ndc = clip[inside, :2] / clip[inside, 3, None]
        x, y = ndc[np.argmin(np.linalg.norm(ndc, axis=1))]
        picked = review._pick_at((x + 1) * frame.width / 2, (1 - y) * frame.height / 2)
        assert picked in review.elements and review.active == picked, "Visible pixel did not select an element"
        print(f"Viewport picked {review.active}", flush=True)

        review.isolate.checked = True
        review._layer_changed()
        assert review._visible_ids() == [review.active]
        review.isolate.checked = False
        review._layer_changed()
        review._confirm_up()
        review._segment()
        wait(app, lambda: not review.busy, "segmenting structure")
        labels = {e.label for e in review.elements.values() if e.method == "geometry"}
        assert {"floor", "wall", "ceiling", "beam candidate"} <= labels, review.status.text
        print(f"Geometry labels: {sorted(labels)}", flush=True)
        for element in review.elements.values():
            element.included = False
        vision = next(e for e in review.elements.values() if e.label == "windows" and len(e.cloud.points) > 1000)
        structural = max((e for e in review.elements.values() if e.label == "wall"), key=lambda e: len(e.cloud.points))
        for element in (vision, structural):
            review.elements_list.selected_index = review.list_ids.index(element.id)
            review._list_selected("", False)
            assert review.active == element.id
            review._set_included(True)
        with patch.object(gui_app, "estimate_area", wraps=gui_app.estimate_area) as measure:
            review._measure()
            wait(app, lambda: not review.busy, "measuring selected elements")
            assert measure.call_count == 2
            review._set_many_included([vision.id], False)
            review._measure()
            wait(app, lambda: not review.busy, "reusing the included wall measurement")
            assert measure.call_count == 2 and len(review.rows) == 1
            review._set_many_included([vision.id], True)
            review._measure()
            wait(app, lambda: not review.busy, "reusing the re-included vision measurement")
            assert measure.call_count == 2
        assert len(review.rows) == 2, review.status.text
        assert all(row.measurement.area is not None for row in review.rows), review.rows
        review._sort_area("area")
        assert review._sorted_rows()[0].measurement.area <= review._sorted_rows()[1].measurement.area
        output = output_dir / "camera_coverage_smoke.html"
        review.export_to(output)
        wait(app, lambda: not review.busy, "exporting table")
        pack = output.with_suffix("")
        html = pack / "report.html"
        with (pack / "report.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        assert {row["method"] for row in rows} == {"vision", "geometry"}, review.status.text
        assert {row["units"] for row in rows} == {"native units²"}
        assert {row["area_mode"] for row in rows} == {"Fast"}
        page = html.read_text(encoding="utf-8")
        images = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', page)
        assert "assets/overview.png" in images, review.status.text
        assert any("class_vision_windows.png" in url for url in images), images
        assert any("class_geometry_wall.png" in url for url in images), images
        assert (pack / "included.pcd").is_file()
        assert "Class comparison" in page and "Overall observed area" not in page
        assert all((html.parent / unquote(url)).is_file() for url in images)
        assert "03783.png" in page and "Suggested · Not used in fusion" in page
        assert "Per-frame analysis status" in page and "4 planned" in page
        assert 'href="#camera-' in page
        print(f"Exported {output}", flush=True)

        review.target.selected_index = 1
        before = len(structural.cloud.points)
        review.voxel.set_value(0.1)
        review._downsample()
        wait(app, lambda: not review.busy, "downsampling selected wall")
        assert len(structural.cloud.points) < before and not review.rows, review.status.text
        assert set(review.area_cache) == {vision.id}
        review.area_mode.selected_index = 1
        review._area_options_changed()
        assert not review.area_cache and review._area_settings().mode == "Detailed"
        review.area_mode.selected_index = 0
        review._area_options_changed()
        before = len(structural.cloud.points)
        review._clean()
        wait(app, lambda: not review.busy, "cleaning selected wall")
        assert len(structural.cloud.points) < before, review.status.text
        review._split()
        wait(app, lambda: not review.busy, "clustering selected wall")
        assert structural.id not in review.elements and review.active == f"{structural.id}.1", review.status.text
        assert review.elements[review.active].method == "geometry" and not review.show_source.checked
        assert review.working is review.source
        review.crop_target.selected_index = 0
        review._fit_crop()
        wait(app, lambda: not review.busy, "fitting rotated crop box")
        assert review.crop_preview.checked and review.viewport.scene.has_geometry(gui_app.CROP_WIREFRAME)
        review._crop_top_view()
        app.run_one_tick()
        source = review.source
        original_count = len(source.points)
        original_vision = sum(len(e.cloud.points) for e in review.elements.values() if e.method == "vision")
        review.crop_size.vector_value = np.asarray(review.crop_size.vector_value) * 0.8
        review._refresh_crop_preview()
        review._apply_crop()
        wait(app, lambda: not review.busy, "cropping working cloud and vision overlays")
        assert review.source is source and len(source.points) == original_count
        assert 0 < len(review.working.points) < original_count, review.status.text
        assert {e.method for e in review.elements.values()} == {"vision"}
        assert 0 < sum(len(e.cloud.points) for e in review.elements.values()) < original_vision
        assert review.viewport.scene.has_geometry(gui_app.CROP_WIREFRAME)
        assert gui_app.crop_path_for(review.source_path).is_file()
        applied = review.vision_crop
        applied_center = applied.center.copy()
        cropped_sizes = {key: len(e.cloud.points) for key, e in review.elements.items()}
        review.crop_center.vector_value = applied_center + 1000
        review._refresh_crop_preview()
        assert review.vision_crop is applied
        np.testing.assert_array_equal(applied.center, applied_center)
        with patch.object(review, "_error") as on_error:
            review.open_vision(output_dir / "missing_fusion.json")
            wait(app, lambda: not review.busy, "handling failed vision reload")
            on_error.assert_called_once()
        assert review.vision_crop is applied
        assert {k: len(e.cloud.points) for k, e in review.elements.items()} == cropped_sizes
        review.open_vision(gui_app.FUSION)
        wait(app, lambda: not review.busy, "reloading vision with the retained crop")
        assert "Applied session crop" in review.status.text
        assert {k: len(e.cloud.points) for k, e in review.elements.items()} == cropped_sizes

        cropped_working = review.working
        cropped_count = len(cropped_working.points)
        original_source_path = review.source_path
        failed_sources = []
        crop_errors = []

        def fail_edited(source, *_args, **_kwargs):
            failed_sources.append(Path(source).resolve())
            raise RuntimeError("edited vision failure")

        with patch.object(gui_app, "run_vision", side_effect=fail_edited), \
                patch.object(review, "_error", side_effect=crop_errors.append):
            review._run_vision()
            wait(app, lambda: not review.busy, "handling a failed vision run on the cropped cloud")
        assert crop_errors == ["edited vision failure"]
        assert failed_sources and failed_sources[0] != original_source_path.resolve()
        assert failed_sources[0].is_file()
        assert review.source_path == original_source_path and review.working is cropped_working
        assert review.camera_review.trajectory is not None

        matched_fusion = gui_app.FUSION.with_name("fusion_smoke_working.json")

        def replay_fusion(source, _review, _frames, _manual, _progress, validate):
            payload = json.loads(gui_app.FUSION.read_text(encoding="utf-8"))
            payload["pcd"] = str(Path(source).resolve())
            matched_fusion.write_text(json.dumps(payload), encoding="utf-8")
            return matched_fusion, validate(matched_fusion)

        try:
            with patch.object(gui_app, "run_vision", side_effect=replay_fusion):
                review._run_vision()
                wait(app, lambda: not review.busy, "reapplying crop after a successful vision run")
            assert review.vision_crop is applied
            assert review.source_path != original_source_path and review.source_path.is_file()
            assert review.working is review.source and len(review.working.points) == cropped_count
            assert "Applied session crop" in review.status.text
            assert {k: len(e.cloud.points) for k, e in review.elements.items()} == cropped_sizes
            assert review.camera_review.trajectory is not None
            review._clear_crop_reuse()
            assert review.vision_crop is None
            assert not gui_app.crop_path_for(review.source_path).is_file()
            review.open_vision(matched_fusion)
            wait(app, lambda: not review.busy, "restoring uncropped vision")
            assert sum(len(e.cloud.points) for e in review.elements.values()) == original_vision
        finally:
            matched_fusion.unlink(missing_ok=True)

        with TemporaryDirectory() as tmp:
            saved = Path(tmp) / "saved_working.pcd"
            original_stat = original_source_path.stat()
            review.save_working_cloud(saved)
            wait(app, lambda: not review.busy, "saving the working cloud")
            assert saved.is_file() and review.source_path == saved.resolve()
            assert original_source_path.stat().st_mtime_ns == original_stat.st_mtime_ns
            assert original_source_path.stat().st_size == original_stat.st_size
            assert review.camera_review.trajectory is not None
            refused = []
            with patch.object(review, "_error", side_effect=refused.append):
                review.save_working_cloud(review.source_path)
                wait(app, lambda: not review.busy, "refusing to overwrite the active source")
            assert refused and "not overwritten" in refused[0]
            other = Path(tmp) / "other.pcd"
            sample = source.uniform_down_sample(10_000)
            assert gui_app.o3d.io.write_point_cloud(str(other), sample)
            review.open_source(other)
            wait(app, lambda: not review.busy, "switching to another source scan")
            assert review.vision_crop is None and not review.clear_vision_crop.enabled
            check_cluster_display(review, app, Path(tmp) / "clusters.pcd")
        print("Desktop smoke test passed", flush=True)
    finally:
        remember_patch.stop()
        app.quit()
        app.run_one_tick()
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
