# yolo_segment_images.py
#
# Run the trained YOLO segmentation model on selected COLMAP images
# and export instance masks, polygons, class names, and a detections
# manifest. The manifest is the input for pointcloud_extract_pcd.py.
#
# Dependencies: ultralytics, opencv-python, numpy

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_IMAGE_DIR = REPO_ROOT / "data" / "Colmap" / "images"
DEFAULT_WEIGHTS = (
    REPO_ROOT / "deco2_segmentation_Irish-Demo-(yolo11m-seg-100 epochs)" / "weights" / "best.pt"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "irish_demo" / "yolo_segmentation"

# Edit this list to process specific images by file name.
# --images on the command line still overrides this list.
IMAGE_NAMES = [
    "03522.png",
    "03594.png",
    "03961.png",
]

MASK_COLORS = [
    (0, 255, 255),
    (0, 165, 255),
    (0, 255, 0),
    (255, 0, 255),
    (255, 255, 0),
    (255, 128, 0),
    (128, 0, 255),
    (0, 128, 255),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Segment COLMAP images with YOLO and export masks, polygons, "
            "and object names for later point-cloud extraction."
        )
    )
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Image file names to process, e.g. 00001.png 00010.png",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional class names or class ids to keep",
    )
    parser.add_argument(
        "--device",
        default="",
        help="YOLO device string, e.g. 0, cpu. Empty lets ultralytics choose.",
    )
    parser.add_argument(
        "--approx-eps",
        type=float,
        default=0.002,
        help="Polygon simplification factor relative to contour arc length",
    )
    return parser.parse_args()


def safe_name(text):
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))
    return cleaned.strip("_") or "object"


def mask_to_image_size(mask, height, width):
    mask_np = np.asarray(mask)
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze()
    if mask_np.shape[0] != height or mask_np.shape[1] != width:
        mask_np = cv2.resize(
            mask_np.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
    return (mask_np > 0.5).astype(np.uint8) * 255


def mask_to_polygons(mask, approx_eps=0.002, min_area=20):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = approx_eps * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        poly = approx.reshape(-1, 2).astype(int).tolist()
        if len(poly) >= 3:
            polygons.append(poly)
    return polygons


def parse_class_filter(raw_classes, model_names):
    if not raw_classes:
        return None

    name_to_id = {str(name).lower(): int(cls_id) for cls_id, name in model_names.items()}
    keep = set()
    for item in raw_classes:
        key = str(item).strip().lower()
        if key.lstrip("-").isdigit():
            keep.add(int(key))
        elif key in name_to_id:
            keep.add(name_to_id[key])
        else:
            raise RuntimeError(f"Unknown class '{item}'. Available: {list(model_names.values())}")
    return keep


def run_yolo(model, image_bgr, conf, iou, imgsz, device, class_ids):
    predict_kwargs = {
        "source": image_bgr,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "verbose": False,
        "retina_masks": True,
    }
    if device:
        predict_kwargs["device"] = device
    if class_ids is not None:
        predict_kwargs["classes"] = sorted(class_ids)

    result = model.predict(**predict_kwargs)[0]
    detections = []
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return detections

    height, width = image_bgr.shape[:2]
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(np.int32)
    confs = result.boxes.conf.cpu().numpy().astype(np.float32)
    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
    names = result.names

    for i, mask in enumerate(masks):
        cls_id = int(classes[i])
        detections.append(
            {
                "index": i,
                "cls_id": cls_id,
                "cls_name": str(names.get(cls_id, cls_id)),
                "conf": float(confs[i]),
                "bbox_xyxy": [float(v) for v in boxes[i]],
                "mask": mask_to_image_size(mask, height, width),
            }
        )
    return detections


def draw_preview(image, detections):
    preview = image.copy()
    overlay = preview.copy()

    for i, det in enumerate(detections):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        mask = det["mask"] > 0
        overlay[mask] = color

        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)

        for poly in det["polygons"]:
            pts = np.array(poly, dtype=np.int32)
            cv2.polylines(preview, [pts], True, color, 2)

        label = f"{i + 1}:{det['cls_name']} {det['conf']:.2f}"
        cv2.putText(
            preview,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return cv2.addWeighted(overlay, 0.35, preview, 0.65, 0)


def list_image_files(image_dir):
    names = sorted(
        p.name
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not names:
        raise RuntimeError(f"No images found in {image_dir}")
    return names


def select_images_interactive(image_dir, available):
    selected = set()
    index = 0
    window = "Select COLMAP images  |  a/d prev/next  [/] jump  space toggle  enter confirm  q quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 1024)

    while True:
        name = available[index]
        image = cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_dir / name}")

        display = image.copy()
        mark = "[SELECTED]" if name in selected else "[ ]"
        info = [
            f"{mark}  {name}   {index + 1}/{len(available)}",
            f"Selected: {len(selected)}",
            "a/d: prev/next   [/]: jump 10   space: toggle   enter: confirm   q: quit",
        ]
        y0 = 30
        for text in info:
            cv2.putText(
                display,
                text,
                (20, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y0 += 28

        if name in selected:
            cv2.rectangle(
                display,
                (8, 8),
                (display.shape[1] - 8, display.shape[0] - 8),
                (0, 255, 255),
                4,
            )

        cv2.imshow(window, display)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("d"), 83):
            index = (index + 1) % len(available)
        elif key in (ord("a"), 81):
            index = (index - 1) % len(available)
        elif key == ord("]"):
            index = min(len(available) - 1, index + 10)
        elif key == ord("["):
            index = max(0, index - 10)
        elif key == ord(" "):
            if name in selected:
                selected.remove(name)
            else:
                selected.add(name)
            print(f"{'Selected' if name in selected else 'Unselected'}: {name}")
        elif key in (13, 10):
            break
        elif key in (ord("q"), 27):
            selected = set()
            break

    cv2.destroyWindow(window)
    return [name for name in available if name in selected]


def resolve_image_list(requested, image_dir):
    available = list_image_files(image_dir)
    available_set = set(available)

    if requested:
        source = requested
    elif IMAGE_NAMES:
        source = IMAGE_NAMES
    else:
        print("No IMAGE_NAMES or --images given. Opening interactive image selector.")
        names = select_images_interactive(image_dir, available)
        if not names:
            raise RuntimeError("No images selected")
        return names

    names = []
    for item in source:
        name = Path(item).name
        if name not in available_set:
            raise RuntimeError(f"Image file not found: {image_dir / name}")
        names.append(name)
    return list(dict.fromkeys(names))


def main():
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required. Install it in the environment you use "
            "for the YOLO model, e.g. pip install ultralytics"
        ) from exc

    if not args.weights.is_file():
        raise RuntimeError(f"YOLO weights not found: {args.weights}")
    if not args.image_dir.is_dir():
        raise RuntimeError(f"Image directory not found: {args.image_dir}")

    image_names = resolve_image_list(args.images, args.image_dir)
    print(f"Processing {len(image_names)} image(s): {', '.join(image_names)}")

    print(f"Loading YOLO model: {args.weights}")
    model = YOLO(str(args.weights))
    class_ids = parse_class_filter(args.classes, model.names)
    if class_ids is not None:
        kept = [f"{i}:{model.names[i]}" for i in sorted(class_ids)]
        print(f"Class filter: {', '.join(kept)}")

    output_dir = args.output_dir
    masks_dir = output_dir / "masks"
    polygons_dir = output_dir / "polygons"
    previews_dir = output_dir / "previews"
    for folder in (masks_dir, polygons_dir, previews_dir):
        folder.mkdir(parents=True, exist_ok=True)

    # A previous manifest must not advertise artifacts being replaced by this run.
    manifest_path = output_dir / "detections.json"
    manifest_path.unlink(missing_ok=True)
    manifest = {
        "weights": str(args.weights.resolve()),
        "image_dir": str(args.image_dir.resolve()),
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "class_names": {str(k): str(v) for k, v in model.names.items()},
        "images": [],
    }

    for image_name in image_names:
        image_path = args.image_dir / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        height, width = image.shape[:2]
        print(f"\n=== {image_name} ===")
        detections = run_yolo(
            model,
            image,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            class_ids=class_ids,
        )
        print(f"YOLO detections: {len(detections)}")

        image_stem = Path(image_name).stem
        image_record = {
            "image_name": image_name,
            "width": width,
            "height": height,
            "detections": [],
        }

        for det in detections:
            det["polygons"] = mask_to_polygons(det["mask"], approx_eps=args.approx_eps)
            instance_id = det["index"] + 1
            inst_stem = f"{image_stem}_{instance_id:02d}_{safe_name(det['cls_name'])}"
            mask_rel = f"masks/{inst_stem}.png"
            polygon_rel = f"polygons/{inst_stem}.json"

            if not cv2.imwrite(str(output_dir / mask_rel), det["mask"]):
                raise OSError(f"Could not write mask: {mask_rel}")
            polygon_payload = {
                "image_name": image_name,
                "instance_id": instance_id,
                "cls_id": det["cls_id"],
                "cls_name": det["cls_name"],
                "conf": det["conf"],
                "bbox_xyxy": det["bbox_xyxy"],
                "polygons": det["polygons"],
            }
            with open(output_dir / polygon_rel, "w", encoding="utf-8") as f:
                json.dump(polygon_payload, f, indent=2)

            image_record["detections"].append(
                {
                    "instance_id": instance_id,
                    "cls_id": det["cls_id"],
                    "cls_name": det["cls_name"],
                    "conf": det["conf"],
                    "bbox_xyxy": det["bbox_xyxy"],
                    "mask_path": mask_rel,
                    "polygon_path": polygon_rel,
                    "polygons": det["polygons"],
                }
            )
            print(
                f"  {instance_id:02d}  {det['cls_name']:20s}  "
                f"conf={det['conf']:.2f}  polygons={len(det['polygons'])}"
            )

        preview = draw_preview(image, detections)
        preview_rel = f"previews/{image_stem}.png"
        cv2.imwrite(str(output_dir / preview_rel), preview)
        image_record["preview_path"] = preview_rel
        manifest["images"].append(image_record)

    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    with open(temporary_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    temporary_manifest.replace(manifest_path)

    n_det = sum(len(item["detections"]) for item in manifest["images"])
    print(f"\nSaved {n_det} detection(s) for {len(image_names)} image(s)")
    print(f"Manifest: {manifest_path}")
    print("Next: python scripts/pointcloud_extract_pcd.py")


if __name__ == "__main__":
    main()
