"""Isolated YOLO and point-cloud fusion runs for the desktop app."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from pointcloud_extract_pcd import REPO_ROOT
from pointcloud_trajectory import local_image
from yolo_segment_images import DEFAULT_WEIGHTS


RUN_ROOT = REPO_ROOT / "outputs" / "irish_demo" / "vision_runs"


def prune_vision_runs(keep, root=RUN_ROOT):
    """Keep one successful run folder and delete the other run directories."""
    keep_run = Path(keep).resolve()
    if keep_run.name == "fusion.json":
        keep_run = keep_run.parent.parent
    root = Path(root).resolve()
    inside = os.path.normcase(str(keep_run.parent)) == os.path.normcase(str(root))
    if not root.is_dir() or not inside:
        return ()
    removed = []
    kept = os.path.normcase(str(keep_run))
    for path in list(root.iterdir()):
        if not path.is_dir() or os.path.normcase(str(path.resolve())) == kept:
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            removed.append(path)
    return tuple(removed)


def stream_stage(args, log, on_line):
    log.write(f"\n{args!r}\n")
    log.flush()
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    with subprocess.Popen(
        args, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        **options,
    ) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            on_line(line.strip())
        if process.wait():
            raise RuntimeError(f"Exited with code {process.returncode}")


def run_vision(source, review, frames, manual, progress, validate, *, root=RUN_ROOT, run_stage=stream_stage):
    """Run and validate both stages before returning any result to the UI."""
    frames = tuple(frames)
    if not frames or review.trajectory is None or len(frames) != len(set(frames)):
        raise ValueError("Select at least one usable camera frame without duplicates")
    if not set(frames).issubset(review.trajectory.yolo_frames):
        raise ValueError("Some selected frames lack a usable local image or pose")
    if any(local_image(review.image_dir, name) is None for name in frames):
        raise ValueError("A selected image is no longer available; reload the cloud and camera inputs")
    for path, label in ((source, "Source cloud"), (review.images_txt, "COLMAP poses"),
                        (review.cameras_txt, "COLMAP intrinsics"), (DEFAULT_WEIGHTS, "YOLO weights")):
        if path is None or not path.is_file():
            raise ValueError(f"{label} unavailable: {path}")

    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run_", dir=root))
    seg_dir, fusion_dir = run / "segmentation", run / "fusion"
    manifest_path = fusion_dir / "fusion.json"
    log_path = run / "pipeline.log"
    python = [sys.executable, "-u", "-B"]
    stages = (
        ("YOLO segmentation", [
            *python, str(REPO_ROOT / "scripts" / "yolo_segment_images.py"),
            "--image-dir", str(review.image_dir), "--weights", str(DEFAULT_WEIGHTS),
            "--output-dir", str(seg_dir), "--images", *frames,
        ]),
        ("Point-cloud fusion", [
            *python, str(REPO_ROOT / "scripts" / "pointcloud_extract_pcd.py"),
            "--pcd", str(source), "--image-dir", str(review.image_dir),
            "--images-txt", str(review.images_txt), "--cameras-txt", str(review.cameras_txt),
            "--seg-dir", str(seg_dir), "--output-dir", str(fusion_dir),
            "--min-depth", str(review.min_depth), "--save-instances",
        ]),
    )
    stage = "Starting vision analysis"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            for stage, args in stages:
                num = 0
                progress(f"{stage} • {len(frames)} frames")

                def on_line(line):
                    nonlocal num
                    match = re.fullmatch(r"=== (.+) ===", line)
                    if match and match[1] in frames:
                        num += 1
                        progress(f"{stage} • {num}/{len(frames)}: {match[1]}")
                    elif line.startswith("=== Combine IDs"):
                        progress("Point-cloud fusion • grouping and writing results")

                run_stage(args, log, on_line)
            stage = "Validating results"
            progress(stage)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if tuple(manifest["selected_images"]) != frames or set(manifest["detection_counts"]) != set(frames):
                raise ValueError("Fusion manifest does not describe the requested frame set")
            if not manifest["objects"]:
                raise ValueError("No reviewable elements found; the existing vision layer was not replaced")
            if any(not obj.get(key) or not (fusion_dir / obj[key]).is_file()
                   for obj in manifest["objects"] for key in ("pcd_path", "ids_path")):
                raise ValueError("Fusion did not export all element files")
            manifest["manual_images"] = list(dict.fromkeys(manual))
            temp = manifest_path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            temp.replace(manifest_path)
            result = validate(manifest_path)
    except Exception as exc:
        raise RuntimeError(f"{stage} failed: {exc}\nRun log: {log_path}") from exc
    prune_vision_runs(manifest_path, root)
    return manifest_path, result
