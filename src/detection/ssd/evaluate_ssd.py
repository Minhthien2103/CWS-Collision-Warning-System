import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.ssd.config import CHECKPOINT_DIR, CLASSES
from src.detection.ssd.detector import SSDDetector
from src.evaluation.eval_metrics import compute_ap_for_class, compute_iou
from src.utils.constants import Calibration
from src.utils.depth_estimator import DepthEstimator


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "kitti"
DEFAULT_IMAGE_DIR = DEFAULT_DATA_DIR / "training" / "image_2"
DEFAULT_LABEL_DIR = DEFAULT_DATA_DIR / "training" / "label_2"
DEFAULT_CALIB_DIR = DEFAULT_DATA_DIR / "training" / "calib"
DEFAULT_SPLIT_FILE = DEFAULT_DATA_DIR / "global_splits" / "val_ids.txt"
DEFAULT_TORCHVISION_CKPT = PROJECT_ROOT / "checkpoints" / "ssd" / "ssd_torchvision_best.pth"
DEFAULT_LEGACY_CKPT = PROJECT_ROOT / "checkpoints" / "ssd" / "ssd_best.pth"
DEFAULT_OUTPUT_JSON = Path(CHECKPOINT_DIR) / "ssd_eval_metrics.json"

KITTI_ORIG_H = 375
KITTI_ORIG_W = 1242
KITTI_CAM_HEIGHT = 1.65

KITTI_TO_SSD_ID = {
    "Car": 1,
    "Van": 2,
    "Truck": 3,
    "Pedestrian": 4,
    "Cyclist": 5,
}

CLASS_NAMES = {idx: name for idx, name in enumerate(CLASSES) if idx > 0}
OBJ_HEIGHTS = {
    1.0: 1.65,
    2.0: 2.10,
    3.0: 3.50,
    4.0: 1.75,
    5.0: 1.75,
}


def _default_checkpoint() -> Path:
    if DEFAULT_TORCHVISION_CKPT.exists():
        return DEFAULT_TORCHVISION_CKPT
    return DEFAULT_LEGACY_CKPT


def _load_image_paths(image_dir: Path, split_file: Path | None) -> list[Path]:
    if split_file is not None and split_file.exists():
        stems = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        paths = [image_dir / f"{stem}.png" for stem in stems]
        return [path for path in paths if path.exists()]

    return sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))


def _load_kitti_gt(label_path: Path) -> tuple[dict, list[tuple[int, list[float], float]]]:
    boxes, classes, depth_entries = [], [], []

    if not label_path.exists():
        return {
            "boxes": np.empty((0, 4), dtype=np.float32),
            "classes": np.empty((0,), dtype=np.int32),
        }, []

    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 15:
                continue

            cls_name = parts[0]
            if cls_name not in KITTI_TO_SSD_ID:
                continue

            try:
                box = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
                depth = float(parts[13])
            except ValueError:
                continue

            cls_id = KITTI_TO_SSD_ID[cls_name]
            boxes.append(box)
            classes.append(cls_id)
            if depth > 0:
                depth_entries.append((cls_id, box, depth))

    return {
        "boxes": np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4), dtype=np.float32),
        "classes": np.array(classes, dtype=np.int32) if classes else np.empty((0,), dtype=np.int32),
    }, depth_entries


def _fallback_estimator() -> DepthEstimator:
    est = DepthEstimator(camera_height=KITTI_CAM_HEIGHT)
    est.obj_heights = OBJ_HEIGHTS
    est.set_frame_size(
        frame_height=KITTI_ORIG_H,
        frame_width=KITTI_ORIG_W,
        horizon_ratio=172.8 / KITTI_ORIG_H,
        fy_ratio=721.5 / KITTI_ORIG_H,
        fx_ratio=718.9 / KITTI_ORIG_W,
    )
    return est


def _load_kitti_estimator(calib_path: Path) -> DepthEstimator:
    if not calib_path.exists():
        return _fallback_estimator()

    try:
        calib = Calibration(str(calib_path))
        intrinsics = calib.get_camera_intrinsics(camera_id=2)
    except Exception:
        intrinsics = None

    if intrinsics is None:
        return _fallback_estimator()

    fx, fy, _, cy = intrinsics
    est = DepthEstimator(camera_height=KITTI_CAM_HEIGHT)
    est.obj_heights = OBJ_HEIGHTS
    est.set_frame_size(
        frame_height=KITTI_ORIG_H,
        frame_width=KITTI_ORIG_W,
        horizon_ratio=cy / KITTI_ORIG_H,
        fy_ratio=fy / KITTI_ORIG_H,
        fx_ratio=fx / KITTI_ORIG_W,
    )
    return est


def _prediction_from_detections(detections: np.ndarray) -> dict:
    if detections is None or len(detections) == 0:
        return {
            "boxes": np.empty((0, 4), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "classes": np.empty((0,), dtype=np.int32),
        }

    return {
        "boxes": detections[:, :4].astype(np.float32),
        "scores": detections[:, 4].astype(np.float32),
        "classes": detections[:, 5].astype(np.int32),
    }


def _compute_detection_metrics(all_preds: list[dict], all_gts: list[dict], iou_thresh: float) -> dict:
    pred_boxes_per_cls = defaultdict(list)
    pred_scores_per_cls = defaultdict(list)
    gt_boxes_per_cls = defaultdict(list)

    iou_values = []
    matched_objects = 0

    for pred, gt in zip(all_preds, all_gts):
        p_boxes = np.asarray(pred["boxes"])
        p_scores = np.asarray(pred["scores"])
        p_classes = np.asarray(pred["classes"])
        g_boxes = np.asarray(gt["boxes"])
        g_classes = np.asarray(gt["classes"])

        for cls_id in CLASS_NAMES:
            pred_boxes_per_cls[cls_id].append(p_boxes[p_classes == cls_id])
            pred_scores_per_cls[cls_id].append(p_scores[p_classes == cls_id])
            gt_boxes_per_cls[cls_id].append(g_boxes[g_classes == cls_id])

        matched_gt = set()
        order = np.argsort(-p_scores) if len(p_scores) else []
        for pred_idx in order:
            p_box = p_boxes[pred_idx]
            p_cls = int(p_classes[pred_idx])
            best_iou, best_gt_idx = 0.0, -1

            for gt_idx, g_box in enumerate(g_boxes):
                if gt_idx in matched_gt or int(g_classes[gt_idx]) != p_cls:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thresh and best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)
                iou_values.append(best_iou)
                matched_objects += 1

    per_class_ap = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        per_class_ap[cls_name] = compute_ap_for_class(
            pred_boxes_per_cls[cls_id],
            pred_scores_per_cls[cls_id],
            gt_boxes_per_cls[cls_id],
            iou_thresh=iou_thresh,
        )

    return {
        "mAP": float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0,
        "mIoU": float(np.mean(iou_values)) if iou_values else 0.0,
        "matched_objects": int(matched_objects),
        "per_class_AP": per_class_ap,
    }


def _compute_distance_metrics(
    all_preds: list[dict],
    all_depth_entries: list[list[tuple[int, list[float], float]]],
    estimators: list[DepthEstimator],
    iou_thresh: float,
) -> dict:
    errors = []

    for pred, depth_entries, estimator in zip(all_preds, all_depth_entries, estimators):
        if not depth_entries or len(pred["boxes"]) == 0:
            continue

        p_boxes = np.asarray(pred["boxes"])
        p_scores = np.asarray(pred["scores"])
        p_classes = np.asarray(pred["classes"])

        for gt_cls, gt_box, gt_depth in depth_entries:
            class_mask = p_classes == gt_cls
            if not class_mask.any():
                continue

            class_boxes = p_boxes[class_mask]
            class_scores = p_scores[class_mask]
            order = np.argsort(-class_scores)

            best_iou, best_box = 0.0, None
            for pred_idx in order:
                candidate = class_boxes[pred_idx]
                iou = compute_iou(candidate, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_box = candidate

            if best_box is not None and best_iou >= iou_thresh:
                pred_depth = estimator.estimate_depth(best_box, gt_cls)
                if pred_depth > 0:
                    errors.append(abs(float(pred_depth) - float(gt_depth)))

    if not errors:
        return {
            "distance_mae": None,
            "distance_rmse": None,
            "matched_depth_objects": 0,
        }

    errors_np = np.asarray(errors, dtype=np.float32)
    return {
        "distance_mae": float(np.mean(errors_np)),
        "distance_rmse": float(np.sqrt(np.mean(errors_np ** 2))),
        "matched_depth_objects": int(len(errors)),
    }


def evaluate_ssd_model(
    model_path: str | Path | None = None,
    image_dir: str | Path = DEFAULT_IMAGE_DIR,
    label_dir: str | Path = DEFAULT_LABEL_DIR,
    calib_dir: str | Path = DEFAULT_CALIB_DIR,
    split_file: str | Path | None = DEFAULT_SPLIT_FILE,
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.5,
) -> dict:
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    calib_dir = Path(calib_dir)
    split_file = Path(split_file) if split_file else None
    ckpt = Path(model_path) if model_path else _default_checkpoint()

    image_paths = _load_image_paths(image_dir, split_file)
    if not image_paths:
        raise FileNotFoundError(
            f"No validation images found. Checked image_dir={image_dir} split_file={split_file}"
        )
    if not ckpt.exists():
        raise FileNotFoundError(f"SSD checkpoint not found: {ckpt}")

    detector = SSDDetector(model_path=ckpt, conf_thr=conf_thresh)

    all_preds, all_gts, all_depth_entries, estimators = [], [], [], []

    for image_path in tqdm(image_paths, desc="Evaluating SSD"):
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        detections = detector.detect(image)
        all_preds.append(_prediction_from_detections(detections))

        gt, depth_entries = _load_kitti_gt(label_dir / f"{image_path.stem}.txt")
        all_gts.append(gt)
        all_depth_entries.append(depth_entries)
        estimators.append(_load_kitti_estimator(calib_dir / f"{image_path.stem}.txt"))

    metrics = _compute_detection_metrics(all_preds, all_gts, iou_thresh)
    metrics.update(_compute_distance_metrics(all_preds, all_depth_entries, estimators, iou_thresh))
    metrics.update(
        {
            "num_images": int(len(all_preds)),
            "conf_thresh": float(conf_thresh),
            "iou_thresh": float(iou_thresh),
            "model_path": str(ckpt),
        }
    )
    return metrics


def measure_latency(
    model_path: str | Path | None = None,
    image_dir: str | Path = DEFAULT_IMAGE_DIR,
    split_file: str | Path | None = DEFAULT_SPLIT_FILE,
    conf_thresh: float = 0.3,
    warmup: int = 10,
    max_images: int = 200,
) -> dict:
    image_dir = Path(image_dir)
    split_file = Path(split_file) if split_file else None
    ckpt = Path(model_path) if model_path else _default_checkpoint()

    image_paths = _load_image_paths(image_dir, split_file)[:max_images]
    if not image_paths:
        raise FileNotFoundError(f"No images found for latency benchmark: {image_dir}")

    detector = SSDDetector(model_path=ckpt, conf_thr=conf_thresh)
    images = [cv2.imread(str(path)) for path in image_paths]
    images = [image for image in images if image is not None]

    for image in images[:warmup]:
        detector.detect(image)

    start = time.perf_counter()
    for image in images:
        detector.detect(image)
    elapsed = time.perf_counter() - start

    latency_ms = elapsed / len(images) * 1000.0
    fps = len(images) / elapsed if elapsed > 0 else 0.0

    return {
        "latency_ms": float(latency_ms),
        "fps": float(fps),
        "latency_num_images": int(len(images)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SSD on KITTI and export JSON metrics.")
    parser.add_argument("--model-path", default=str(_default_checkpoint()))
    parser.add_argument("--image-dir", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--label-dir", default=str(DEFAULT_LABEL_DIR))
    parser.add_argument("--calib-dir", default=str(DEFAULT_CALIB_DIR))
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--conf-thresh", type=float, default=0.3)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--latency-max-images", type=int, default=200)
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_file = args.split_file if args.split_file else None

    metrics = evaluate_ssd_model(
        model_path=args.model_path,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        calib_dir=args.calib_dir,
        split_file=split_file,
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
    )
    metrics.update(
        measure_latency(
            model_path=args.model_path,
            image_dir=args.image_dir,
            split_file=split_file,
            conf_thresh=args.conf_thresh,
            max_images=args.latency_max_images,
        )
    )

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=4)

    print(json.dumps(metrics, indent=4))
    print(f"\nSaved SSD metrics JSON: {output_json}")


if __name__ == "__main__":
    main()
