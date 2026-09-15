# deco2_data_analysis

Segment facade objects in COLMAP images with a trained YOLO11m model, then crop the matching 3D points from the reconstructed point cloud. Same-class detections are merged into one PCD per category.

The working two-step pipeline is:

1. `scripts/yolo_segment_images.py` — run YOLO, write masks / polygons / `detections.json`
2. `scripts/pointcloud_extract_pcd.py` — project the PCD into those views and crop by mask

## Data layout

Place the scan next to the model weights:

```text
deco2_data_analysis/
  data/
    PCD/
      all_raw_points.pcd
    Colmap/
      images/                 # e.g. 03522.png
      sparse/0/
        cameras.txt
        images.txt
  deco2_segmentation_yolo11m/
    weights/
      best.pt
  scripts/
  outputs/
```

`data/` is gitignored. The bundled model classes are:

| id | name |
|---:|------|
| 0 | wood |
| 1 | windows |
| 2 | green panel |
| 3 | lights |

## Setup

Python 3.10+ with the packages in `requirements.txt`:

```text
numpy
opencv-python
ultralytics
open3d
scipy
```

From the repo root, with the project environment (this repo uses `vision/`):

```bat
vision\Scripts\python.exe -m pip install -r requirements.txt
```

Or any other environment:

```bat
python -m pip install -r requirements.txt
```

## 1. Segment images

Edit the list at the top of `scripts/yolo_segment_images.py`, or pass `--images`:

```python
IMAGE_NAMES = [
    "03522.png",
]
```

```bat
vision\Scripts\python.exe scripts\yolo_segment_images.py
```

Useful flags:

```bat
vision\Scripts\python.exe scripts\yolo_segment_images.py --images 03522.png 00190.png
vision\Scripts\python.exe scripts\yolo_segment_images.py --classes windows wood
vision\Scripts\python.exe scripts\yolo_segment_images.py --conf 0.25 --device 0
```

If both `IMAGE_NAMES` and `--images` are empty, an OpenCV picker opens (`a`/`d` prev/next, space toggle, enter confirm).

Writes `outputs/yolo_segmentation/`:

```text
detections.json
masks/03522_01_green_panel.png
polygons/03522_01_green_panel.json
previews/03522.png
```

## 2. Extract point clouds

Uses the segmentation manifest plus COLMAP poses. Default paths already match the layout above.

```bat
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py
```

Useful flags:

```bat
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --classes windows
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --min-views 2
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --save-instances
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --depth-margin 0.15
```

| flag | effect |
|------|--------|
| `--classes` | keep only these class names or ids |
| `--min-views` | keep a 3D point only if it is selected in at least N images (default `1`) |
| `--save-instances` | also write one PCD per detection, plus a merged per-view PCD |
| `--depth-margin` | after masking, keep points within this many meters of the median masked depth |
| `--no-zbuffer` | keep every in-frustum point inside a mask, not only the closest per pixel |
| `--use-polygons` | rasterize saved polygons instead of loading mask PNGs |

Writes `outputs/pointcloud_extract/`:

```text
classes/
  green_panel.pcd
  windows.pcd
  wood.pcd
  *_ids.npy
views/
  03522/
    03522_preview.png
    03522_merged_mask.png
summary.txt
```

`--save-instances` adds `instances/*.pcd` and `views/<stem>/<stem>_merged.pcd`.

Example from `03522.png` (12 detections, `min_views=1`):

| class | detections | points | file |
|-------|------------|--------|------|
| green panel | 3 | 63,850 | `outputs/pointcloud_extract/classes/green_panel.pcd` |
| windows | 8 | 93,903 | `outputs/pointcloud_extract/classes/windows.pcd` |
| wood | 1 | 85,432 | `outputs/pointcloud_extract/classes/wood.pcd` |

`lights` is only written when that class is detected.

## How extraction works

For each segmented image that has a COLMAP pose:

1. Transform world points with `X_cam = R * X_world + t` (`images.txt` quaternion `qw qx qy qz`).
2. Project with the pinhole `K` from `cameras.txt`.
3. Keep the closest point per pixel (z-buffer) unless `--no-zbuffer`.
4. Keep points whose pixel falls inside a YOLO mask.
5. Vote those point ids per class; `--min-views` fuses multi-image detections.

## Older scripts

These are earlier experiments and still use hardcoded absolute paths:

- `scripts/test_project_pcd_to_image.py` — project the full PCD onto one image
- `scripts/select_polygon_extract_pcd.py` — click one polygon, crop 3D points
- `scripts/select_polygon_extract_pcd_multi.py` — same, several polygons
