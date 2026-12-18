# deco2_data_analysis

Review building elements in Open3D. The desktop app combines two sources:

- YOLO masks fused across COLMAP views
- structural proposals from the point cloud itself

You can review geometry without images. The usual Irish Demo path starts in the GUI.

## Start

Use Python 3.10–3.12. This repo was checked on Windows with Python 3.12 and Open3D 0.19.

```bat
vision\Scripts\python.exe -m pip install -r requirements.txt
vision\Scripts\python.exe scripts\pointcloud_gui.py
```

`requirements.txt` needs `numpy`, `opencv-python`, `ultralytics`, `open3d>=0.19`, and `scipy`.

Place the scan in `data/` before the first launch. `data/` and `outputs/` are gitignored.

```text
data/
  PCD/all_raw_points.pcd
  Colmap/images/                 # frame names must match images.txt
  Colmap/sparse/0/cameras.txt
  Colmap/sparse/0/images.txt
```

The Irish Demo checkpoint labels, in ID order, are `windows`, `wooden floor`, `green panel`, `lights`, `walls`, `ceiling`, `human`, and `furnitures`. IDs come from the checkpoint. `windows` is ID 0 in this model and ID 1 in the older model. The old `wood` label is a different class from `wooden floor`.

A normal launch of the default scan reopens the last fusion that loaded successfully. The first launch, or a launch after that file is removed, opens `outputs/irish_demo/pointcloud_extract/fusion.json` when it exists.

## GUI workflow

### 1. Review the loaded fusion

The **Review** tab lists vision elements. Toggle **Source / working**, **Vision**, and **Geometry / clusters**. Select a row, or Ctrl+click a visible point. **Isolate selection** hides the other elements. **Include selected element in report**, **Include listed**, and **Exclude all** choose report rows. Layer visibility does not change report inclusion.

![Review tab with fused vision elements](docs/screenshots/review.png)

### 2. Choose camera frames

Open **Trajectory**. The map shows the COLMAP path on a sampled cloud. The strip is cumulative 3D distance in native units. The frame list marks planned picks, frames recorded by YOLO, and frames that contributed points to fusion.

The app starts with about one view per 50 usable photos. Change **Usable photos per view** and click **Sample whole library**, or set **From**, **Through**, and **Additional frames**, then click **Suggest in range**. Sampling uses pose and photo availability. It does not judge photo quality, heading, or overlap.

Prefer frames that show a whole element, stand farther from the wall, face an elevation, and are spaced along the walk. Neighboring frames such as `03522.png` and `03523.png` repeat the same facade.

![Trajectory tab with the camera path and frame list](docs/screenshots/trajectory.png)

### 3. Run segmentation and fusion

Click **Run segmentation + fusion**. Opening the GUI does not run inference. Progress appears in the status bar. Each attempt is saved under `outputs/irish_demo/vision_runs/run_<id>/` with a `pipeline.log`.

A successful run replaces the vision layer and becomes the fusion that the next launch opens. The working cloud and geometry stay as they are. A failed run, or a run with no reviewable elements, leaves the current vision layer in place.

**Load fusion.json** opens an older run. **Export YOLO list** writes the selected frames for a separate segmentation command.

### 4. Crop detached points

Open **Crop box**. Choose **Working cloud + vision**, click **Fit box to target**, then adjust center, size, and rotation until the yellow box encloses the region to keep. **Top view** looks down the up axis used at fit time. Click **Keep points inside box** only after checking the preview.

![Crop box fitted around the scan](docs/screenshots/crop.png)

A **Working cloud + vision** or **Vision elements** crop is reused for new vision results during this session. The status reports how many elements remain inside. **Clear crop reuse**, then reload fusion, restores the uncropped elements. Restarting the app clears that reuse. The box is also written to `outputs/irish_demo/crop.json` for Gaussian preview.

Cropping changes the current review. It does not edit the original PCD or fusion files. **Reset working cloud** restores the working points.

### 5. Propose structure

Open **Processing**. Confirm an up direction with **Manual up XYZ** (`0, 0, 1` is only a starting value) or **Load calibrated IMU JSON**, then click **Segment structure**.

The same tab can downsample, remove statistical outliers, or split the working cloud or a selected element with DBSCAN. Working-cloud clustering uses a voxelized copy. Splitting an element replaces it with clusters. Gray noise is hidden and excluded by default. Editing the working cloud drops stale geometry proposals and leaves the vision results and the original source in place.

![Processing tab for cleanup and structure proposals](docs/screenshots/processing.png)

Geometry proposals are walls, floors, ceilings, and beam candidates. They are review labels, not verified building components. Unclassified points are hidden and excluded by default.

### 6. Measure and export areas

Open **Area report**. Choose **Fast** or **Detailed**, set the maximum triangle edge, and set meters per cloud unit only when the scan scale is known (`1` for meters, `0.001` for millimeters, `0` when unknown). Click **Calculate areas**, then **Export HTML + CSV**.

![Area report controls](docs/screenshots/area.png)

Both modes use planar triangulation for nearly flat surfaces and 3D ball pivoting for curved surfaces. **Detailed** uses the consolidated samples. **Fast** thins only enough to stay within 60,000 planar or 24,000 non-planar samples, and it does not increase the edge limit. If Fast still cannot measure an element, try Detailed or split the element. Areas describe observed surfaces. They do not fill hidden surfaces. Subtotals stay separate by method.

Hover a status cell for the estimator and any thinning note. Recalculation reuses unchanged measurements at the same settings.

Keep **Include trajectory and camera views in HTML** enabled when the report should link area rows to frames. Keep the sibling `*_assets_*` folder with any HTML you still want to open. Re-exporting the same HTML name replaces that folder. **Export camera analysis** on the Trajectory tab exports the camera report without calculating areas.

### 7. Preview Gaussians

On **Crop box**, click **Preview Gaussians** after cropping outliers. The preview uses the current working cloud. You can also run:

```bat
vision\Scripts\python.exe scripts\pointcloud_splats.py --view
```

That writes `outputs/irish_demo/splats/scene.ply`, `scene.json`, and `index.html`, then opens a local viewer. `--downsampled` uses `data/PCD/all_downsampled_points.pcd` and writes `outputs/irish_demo/splats_downsampled/`. Close the Python process to stop the server.

## What the next launch restores

The last successful fusion for the default scan is stored in `outputs/irish_demo/last_fusion.json`. The next `scripts/pointcloud_gui.py` launch opens that manifest when the file still exists and matches the source cloud. If it is missing or invalid, the app falls back to `outputs/irish_demo/pointcloud_extract/fusion.json`.

These stay in the current session:

- working-cloud edits
- geometry proposals and clusters
- the confirmed up direction
- report include and exclude choices
- calculated areas
- vision crop reuse

`--fusion path\to\fusion.json` still overrides the remembered file. A custom `--pcd` does not load the Irish Demo pointer.

## Optional command-line batch

Use these when you want a fixed image list outside the GUI. The GUI run is the normal path.

```bat
vision\Scripts\python.exe scripts\yolo_segment_images.py --images 03522.png 03594.png 03961.png
vision\Scripts\python.exe scripts\pointcloud_extract_pcd.py
```

Segmentation writes `outputs/irish_demo/yolo_segmentation/`:

```text
detections.json
masks/03522_01_green_panel.png
polygons/03522_01_green_panel.json
previews/03522.png
```

Extraction writes `outputs/irish_demo/pointcloud_extract/`:

```text
fusion.json
fused.pcd
classes/windows.pcd
instances/windows_01.pcd
views/03522/03522_preview.png
```

Useful flags:

| script | flag | default | effect |
|--------|------|---------|--------|
| segment | `--images` | `IMAGE_NAMES` in the script | frames to segment |
| segment | `--classes` | all classes | keep these names or ids |
| segment | `--conf` | `0.25` | detection confidence |
| extract | `--min-views` | `1` | keep a point only when this many selected images see it |
| extract | `--depth-margin` | off | keep points near the median masked depth |
| extract | `--no-save-instances` | instances on | skip the per-element PCDs the GUI needs |

`--min-views 2` needs frames that actually see the same objects from separated positions. One frame, or frames with no overlap, removes the points.

For each image with a COLMAP pose, extraction transforms world points into the camera, projects them with the pinhole `K`, keeps the closest point per pixel, and keeps points inside a YOLO mask. Shared 3D IDs of the same class are grouped. Two masks from the same frame cannot satisfy `--min-views 2`. The cloud must already be aligned with the COLMAP poses.

## Calibrated IMU up

Use this only when the log columns, a stationary interval, and the sensor-to-cloud rotation are known for this scan. Do not reuse an example calibration.

```json
{
  "log": "imu.txt",
  "time_column": 0,
  "accel_columns": [4, 5, 6],
  "stationary_interval": [10.0, 11.0],
  "sensor_to_cloud_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "acceleration_to_up_sign": 1
}
```

`log` is relative to the JSON file, or absolute. The default input is numeric and whitespace-delimited. Set `"delimiter": ","` for CSV. `+1` means stationary acceleration points up. The app derives only the up direction.

## Files

```text
scripts/pointcloud_gui.py            # desktop review
scripts/pointcloud_vision_run.py     # GUI-triggered YOLO and fusion
scripts/yolo_segment_images.py       # optional batch segmentation
scripts/pointcloud_extract_pcd.py    # optional batch fusion
scripts/pointcloud_geometry.py
scripts/pointcloud_report.py
scripts/pointcloud_trajectory.py
scripts/pointcloud_splats.py
docs/screenshots/                    # workflow images in this README
outputs/irish_demo/last_fusion.json  # last fusion opened by the GUI
outputs/irish_demo/vision_runs/      # one folder per GUI run
```

## Verification

```bat
vision\Scripts\python.exe -B -m unittest discover -s tests -v
vision\Scripts\python.exe -B tests\smoke_pointcloud_gui.py
```

The smoke test needs the local scan and the original Irish Demo vision output. It loads that default extract directly.

To compare area runtime on a saved run:

```bat
vision\Scripts\python.exe -B tests\benchmark_pointcloud_area.py --fusion outputs\irish_demo\vision_runs\run_mc8kwrtc\fusion\fusion.json --element wooden_floor_03 --element windows_02
```

In one local run at a maximum edge of 0.18 cloud units:

- Dense plane, 160,000 points: Fast 0.59 s / 40,401 samples; Detailed 1.67 s / 160,000 samples. Both returned 144.
- Open cylindrical patch, 160,000 points: Fast 2.95 s / 23,868 samples, area 40.69; Detailed 24.04 s / 86,112 samples, area 30.74. The known area is 42.
- Irish Demo `wooden_floor_03`, 135,881 points: Fast 22.05; Detailed 22.17.
- Irish Demo `windows_02`, 302,719 points: Fast 44.21; Detailed 44.09.
- Irish Demo `walls_01`, 837,482 points: Fast returned no area. 72,985 samples remained at the coarsest supported voxel.
