# deco2_data_analysis

Segment facade objects in selected COLMAP images with a trained YOLO11m model, then crop the matching 3D points from the reconstructed point cloud. Detections of the same class are merged into one PCD per category.

Run the two scripts in order, from the repo root:

1. `scripts/yolo_segment_images.py` — segment a chosen subset of images and write masks, polygons, and `detections.json`
2. `scripts/pointcloud_extract_pcd.py` — project the point cloud into those views and crop by mask

The second script reads whatever the first script wrote. Changing the image list means re-running both.

## File structure

```text
deco2_data_analysis/
  README.md
  requirements.txt
  scripts/
    yolo_segment_images.py       # step 1: YOLO segmentation
    pointcloud_extract_pcd.py    # step 2: crop the point cloud
  deco2_segmentation_yolo11m/    # trained model and training plots
    weights/
      best.pt                    # weights used by default
      last.pt
    args.yaml
    results.csv
    *.png                        # training / validation curves
  data/                          # local scan, gitignored
    PCD/
      all_raw_points.pcd
    Colmap/
      images/                    # sequential frames, e.g. 03522.png
      sparse/0/
        cameras.txt              # intrinsics
        images.txt               # poses (name must match the image file)
  outputs/                       # generated, gitignored
    yolo_segmentation/
    pointcloud_extract/
  vision/                        # optional local environment, gitignored
```

`data/` and `outputs/` are not in git. Place the scan in `data/` before the first run. Image file names in `Colmap/images/` must match the `NAME` column in `sparse/0/images.txt`.

Model classes in `best.pt`:

| id | name |
|---:|------|
| 0 | wood |
| 1 | windows |
| 2 | green panel |
| 3 | lights |

`lights` is written only when that class is actually detected.

## Setup

Python 3.10+ and the packages in `requirements.txt`:

```text
numpy
opencv-python
ultralytics
open3d
scipy
```

This repo uses a local environment at `vision/`:

```bat
vision\Scripts\python.exe -m pip install -r requirements.txt
```

Any other environment works the same way:

```bat
python -m pip install -r requirements.txt
```

Commands below use `vision\Scripts\python.exe`. Replace that with `python` if you use another environment.

## Choosing images

The COLMAP folder is a dense sampling of a circular walk around the facade. Frame numbers increase along that path, so `03522.png` and `03523.png` are neighboring cameras, not two independent views.

Use a small subset. A full pass over every frame repeats the same facade, projects the whole cloud once per frame, and lets near-duplicate views count as separate observations when you later raise `--min-views`.

Pick frames with these properties:

1. **Semantic content.** The frame should show recognizable facade objects — windows, wood cladding, green panels, lights — large enough to segment and mostly complete inside the image. Skip sky, ground, blur, and frames filled by a blank wall or a single cropped patch.
2. **Farther standoff.** Prefer a view taken back from the wall, still on the scan path, over a close-up. A farther frame shows a whole part of the elevation, so one detection corresponds to an object. A close frame crops that object, and one mask often mixes the near wall with whatever is visible through an opening.
3. **Spaced along the circle.** Walk the sequence and keep a frame only when the camera has moved to a new part of the facade. Cover each side with a few such views. Leave enough shared content that the same window or panel can appear in two chosen frames, which is what `--min-views 2` uses, and leave a clear gap so those two frames are not neighbors.
4. **Facing the facade.** Prefer a view aimed at an elevation. At a corner the camera looks along the wall, objects become thin, and a mask spills onto the next face.

A practical start is a handful of frames per facade side, then add a frame only when the segmentation preview shows an object or a face the current set misses. The default list in `scripts/yolo_segment_images.py` is one such subset:

```python
IMAGE_NAMES = [
    "03522.png",
    "03594.png",
    "03961.png",
]
```

After step 1, open `outputs/yolo_segmentation/previews/`. Drop a name from the list when the overlay is fragmented, low-confidence, or mostly one close surface, then run both steps again.

Three ways to set the list, in this order of priority:

| method | when it is used |
|--------|-----------------|
| `--images 03522.png 03594.png` | always overrides the list in the script |
| `IMAGE_NAMES` at the top of `yolo_segment_images.py` | used when `--images` is omitted |
| interactive picker | used only when `--images` is omitted and `IMAGE_NAMES` is empty |

Picker keys: `a` / `d` previous and next frame, `[` / `]` jump 10 frames along the path, `space` toggle the current frame, `enter` confirm, `q` quit with nothing selected.

## 1. Segment images

```bat
vision\Scripts\python.exe scripts\yolo_segment_images.py
```

```bat
vision\Scripts\python.exe scripts\yolo_segment_images.py --images 03522.png 03594.png 03961.png
vision\Scripts\python.exe scripts\yolo_segment_images.py --classes windows wood
vision\Scripts\python.exe scripts\yolo_segment_images.py --conf 0.25 --device 0
```

| flag | default | effect |
|------|---------|--------|
| `--images` | `IMAGE_NAMES` in the script | file names to segment |
| `--image-dir` | `data/Colmap/images` | folder of COLMAP images |
| `--weights` | `deco2_segmentation_yolo11m/weights/best.pt` | YOLO weights |
| `--output-dir` | `outputs/yolo_segmentation` | where masks and the manifest are written |
| `--classes` | all classes | keep these class names or ids |
| `--conf` | `0.25` | detection confidence |
| `--iou` | `0.7` | NMS IoU |
| `--imgsz` | `640` | inference size |
| `--device` | auto | e.g. `0` or `cpu` |
| `--approx-eps` | `0.002` | polygon simplification, relative to contour length |

Writes `outputs/yolo_segmentation/`:

```text
detections.json                          # manifest read by step 2
masks/03522_01_green_panel.png           # one binary mask per detection
polygons/03522_01_green_panel.json       # simplified contour of that mask
previews/03522.png                       # image with masks, boxes, labels
```

Check the previews before extraction. Step 2 trusts this manifest.

## 2. Extract point clouds

```bat
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py
```

```bat
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --classes windows
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --min-views 2
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --save-instances
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py --depth-margin 0.15
```

| flag | default | effect |
|------|---------|--------|
| `--seg-dir` | `outputs/yolo_segmentation` | folder that contains `detections.json` |
| `--pcd` | `data/PCD/all_raw_points.pcd` | source cloud |
| `--image-dir` | path stored in the manifest | images used for previews |
| `--cameras-txt` | `data/Colmap/sparse/0/cameras.txt` | intrinsics |
| `--images-txt` | `data/Colmap/sparse/0/images.txt` | poses |
| `--output-dir` | `outputs/pointcloud_extract` | extraction results |
| `--classes` | all classes in the manifest | keep these class names or ids |
| `--min-views` | `1` | keep a 3D point only if at least this many selected images contain it |
| `--min-depth` | `0.1` | ignore points closer than this to the camera, in meters |
| `--depth-margin` | off | after masking, keep points within this many meters of the median masked depth |
| `--no-zbuffer` | z-buffer on | keep every in-frustum point inside a mask, including points behind the surface |
| `--save-instances` | off | also write one PCD per object group, and a merged PCD per view |
| `--use-polygons` | off | rasterize saved polygons instead of loading mask PNGs |

`--min-views 2` is useful once the chosen frames actually look at the same objects from separated positions on the circle. With a single frame, or with frames that do not overlap, it removes points.

Writes `outputs/pointcloud_extract/`:

```text
fused.pcd                    # all kept points, every class
fused_ids.npy                # row indices into the source PCD
fused_view_count.npy         # how many selected images saw each fused point
fusion.json                  # per-class counts, per-object image lists
summary.txt                  # short text report of the same run
classes/
  green_panel.pcd
  green_panel_ids.npy
  green_panel_view_count.npy
  windows.pcd
  wood.pcd
views/
  03522/
    03522_preview.png        # masks plus the projected points that were kept
    03522_merged_mask.png
```

`--save-instances` adds:

```text
instances/windows_01.pcd     # one object after merging detections that share 3D ids
instances/windows_01_ids.npy
views/03522/03522_merged.pcd
views/03522/03522_merged_ids.npy
```

On the default three images (`03522`, `03594`, `03961`) with `--min-views 1`, a recent run kept about 108k green-panel points, 171k window points, and 133k wood points. Exact counts change with the image list and the flags above. Read `summary.txt` for the run you just finished.

## How extraction works

For each image in `detections.json` that has a COLMAP pose:

1. Transform world points with `X_cam = R * X_world + t`. The quaternion in `images.txt` is `qw qx qy qz`.
2. Project with the pinhole `K` from `cameras.txt` (`fx fy cx cy`).
3. Keep the closest point per pixel, unless `--no-zbuffer` is set.
4. Keep points whose pixel lies inside a YOLO mask. `--depth-margin` can drop points far from that mask's median depth.
5. Record the source-cloud row id. The same id hit by several images of the same class is stored once.
6. `--min-views` drops ids seen in fewer images than requested. Each class is then cropped from the source cloud in one pass.

Detections of the same class that share any 3D id are treated as one object. With `--save-instances`, that group is written as its own PCD. The class PCD is the union of those groups.
