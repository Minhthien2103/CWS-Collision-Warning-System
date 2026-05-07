import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from src.detection.yolo.constants import (
    DEMO_CLASS_NAMES,
    KITTI_TO_DEMO_CLASS_ID,
    YOLO_ID_TO_DEMO_ID,
    DEFAULT_YOLO_BEST_PATH,
    PROJECT_ROOT,
)
from src.detection.yolo.detector import YOLODetector
from src.utils.depth_estimator import DepthEstimator
from src.utils.constants import Calibration


KITTI_CAM_HEIGHT = 1.65

FALLBACK_HORIZON_RATIO = 0.50
FALLBACK_FY_RATIO = 0.85
FALLBACK_FX_RATIO = 0.35


def calculate_iou(box_a, box_b) -> float:
    x_a = max(float(box_a[0]), float(box_b[0]))
    y_a = max(float(box_a[1]), float(box_b[1]))
    x_b = min(float(box_a[2]), float(box_b[2]))
    y_b = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x_b - x_a)
    inter_h = max(0.0, y_b - y_a)
    inter = inter_w * inter_h

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))

    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Continuous AP via precision envelope, same style as common eval_metrics.py."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    changed = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def load_kitti_ground_truth(label_path: Path):
    """
    Returns:
        gt_dict:
            {'boxes': np.ndarray[N,4], 'classes': np.ndarray[N]}
        gt_depth_entries:
            list[(demo_cls_id, gt_box, depth_m)]
    """
    boxes, classes, depth_entries = [], [], []

    if not label_path.exists():
        return {
            "boxes": np.empty((0, 4), dtype=np.float32),
            "classes": np.empty((0,), dtype=np.int32),
        }, []

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue

            cls_name = parts[0]
            if cls_name not in KITTI_TO_DEMO_CLASS_ID:
                continue

            try:
                box = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
                depth = float(parts[13])
            except ValueError:
                continue

            cls_id = KITTI_TO_DEMO_CLASS_ID[cls_name]
            boxes.append(box)
            classes.append(cls_id)
            if depth > 0:
                depth_entries.append((cls_id, box, depth))

    return {
        "boxes": np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4), dtype=np.float32),
        "classes": np.array(classes, dtype=np.int32) if classes else np.empty((0,), dtype=np.int32),
    }, depth_entries


def make_depth_estimator(calib_path: Path | None, frame_height: int, frame_width: int) -> DepthEstimator:
    """
    Build per-image DepthEstimator. If calibration is available, use P2 intrinsics.
    Otherwise fallback to demo defaults.
    """
    est = DepthEstimator(camera_height=KITTI_CAM_HEIGHT)
    est.obj_heights = {
        1.0: 1.5,  # Car
        2.0: 1.8,  # Van
        3.0: 2.0,  # Truck
        4.0: 1.7,  # Pedestrian
        5.0: 1.6,  # Cyclist
    }

    if calib_path is not None and calib_path.exists():
        try:
            calib = Calibration(str(calib_path))
            intrinsics = calib.get_camera_intrinsics(camera_id=2)
            if intrinsics is not None:
                fx, fy, cx, cy = intrinsics
                est.set_frame_size(
                    frame_height=frame_height,
                    frame_width=frame_width,
                    horizon_ratio=cy / frame_height,
                    fy_ratio=fy / frame_height,
                    fx_ratio=fx / frame_width,
                )
                return est
        except Exception:
            pass

    est.set_frame_size(
        frame_height=frame_height,
        frame_width=frame_width,
        horizon_ratio=FALLBACK_HORIZON_RATIO,
        fy_ratio=FALLBACK_FY_RATIO,
        fx_ratio=FALLBACK_FX_RATIO,
    )
    return est


def yolo_result_to_prediction_dict(result) -> dict:
    if result.boxes is None or len(result.boxes) == 0:
        return {
            "boxes": np.empty((0, 4), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "classes": np.empty((0,), dtype=np.int32),
        }

    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
    scores = result.boxes.conf.cpu().numpy().astype(np.float32)
    yolo_classes = result.boxes.cls.cpu().numpy().astype(np.int32)

    demo_classes = np.array(
        [YOLO_ID_TO_DEMO_ID.get(int(c), -1) for c in yolo_classes],
        dtype=np.int32,
    )
    valid = demo_classes > 0

    return {
        "boxes": boxes[valid],
        "scores": scores[valid],
        "classes": demo_classes[valid],
    }


def compute_detection_metrics(all_preds, all_gts, iou_thresh=0.5):
    total_iou = 0.0
    matched_objects = 0

    y_true = defaultdict(list)
    y_scores = defaultdict(list)
    num_gt_per_class = defaultdict(int)

    for preds, gts in zip(all_preds, all_gts):
        p_boxes = preds["boxes"]
        p_scores = preds["scores"]
        p_classes = preds["classes"]

        g_boxes = gts["boxes"]
        g_classes = gts["classes"]

        for cls_id in g_classes:
            num_gt_per_class[int(cls_id)] += 1

        gt_matched = np.zeros(len(g_boxes), dtype=bool)

        if len(p_scores) > 0:
            order = np.argsort(-p_scores)
            p_boxes = p_boxes[order]
            p_scores = p_scores[order]
            p_classes = p_classes[order]

        for p_box, p_score, p_cls in zip(p_boxes, p_scores, p_classes):
            p_cls = int(p_cls)
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt_box in enumerate(g_boxes):
                if gt_matched[gt_idx]:
                    continue
                if int(g_classes[gt_idx]) != p_cls:
                    continue

                iou = calculate_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thresh and best_gt_idx >= 0:
                gt_matched[best_gt_idx] = True
                y_true[p_cls].append(1)
                y_scores[p_cls].append(float(p_score))
                total_iou += best_iou
                matched_objects += 1
            else:
                y_true[p_cls].append(0)
                y_scores[p_cls].append(float(p_score))

    per_class_AP = {}
    aps = []

    for cls_id, cls_name in DEMO_CLASS_NAMES.items():
        n_gt = num_gt_per_class.get(cls_id, 0)
        if n_gt == 0:
            per_class_AP[cls_name] = 0.0
            continue

        scores = np.array(y_scores.get(cls_id, []), dtype=np.float32)
        trues = np.array(y_true.get(cls_id, []), dtype=np.float32)

        if len(scores) == 0:
            ap = 0.0
        else:
            order = np.argsort(-scores)
            trues = trues[order]

            tps = np.cumsum(trues)
            fps = np.cumsum(1.0 - trues)

            recall = tps / max(n_gt, 1)
            precision = tps / (tps + fps + np.finfo(float).eps)
            ap = compute_ap(recall, precision)

        per_class_AP[cls_name] = float(ap)
        aps.append(float(ap))

    return {
        "mAP": float(np.mean(aps)) if aps else 0.0,
        "mIoU": float(total_iou / matched_objects) if matched_objects > 0 else 0.0,
        "matched_objects": int(matched_objects),
        "per_class_AP": per_class_AP,
    }


def compute_distance_metrics(all_preds, all_gt_depth_entries, all_estimators, iou_thresh=0.5):
    abs_errors = []
    squared_errors = []

    for preds, gt_entries, estimator in zip(all_preds, all_gt_depth_entries, all_estimators):
        if len(gt_entries) == 0 or len(preds["boxes"]) == 0:
            continue

        for gt_cls, gt_box, gt_depth in gt_entries:
            mask = preds["classes"] == gt_cls
            if not mask.any():
                continue

            cls_boxes = preds["boxes"][mask]
            best_iou = 0.0
            best_box = None

            for p_box in cls_boxes:
                iou = calculate_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_box = p_box

            if best_iou >= iou_thresh and best_box is not None:
                pred_depth = estimator.estimate_depth(best_box, gt_cls)
                if pred_depth > 0:
                    err = abs(float(pred_depth) - float(gt_depth))
                    abs_errors.append(err)
                    squared_errors.append(err ** 2)

    return {
        "distance_mae": float(np.mean(abs_errors)) if abs_errors else None,
        "distance_rmse": float(math.sqrt(np.mean(squared_errors))) if squared_errors else None,
        "matched_depth_objects": int(len(abs_errors)),
    }


def evaluate_yolo_model(
    model_path=DEFAULT_YOLO_BEST_PATH,
    data_yaml: str | Path | None = None,
    val_images_dir: str | Path | None = None,
    raw_label_dir: str | Path | None = None,
    calib_dir: str | Path | None = None,
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.5,
    imgsz: int = 960,
    device: str | None = None,
    save_json_path: str | Path | None = None,
):
    """
    CenterNet-like YOLO evaluation:
        - custom mAP using same prediction/GT matching style
        - mIoU over matched prediction-GT pairs
        - Distance MAE/RMSE using DepthEstimator
        - per-class AP

    Primary metrics use demo class IDs:
        1=Car, 2=Van, 3=Truck, 4=Pedestrian, 5=Cyclist
    """
    model_path = Path(model_path)
    if val_images_dir is None:
        val_images_dir = PROJECT_ROOT / "data" / "kitti" / "processed_yolo" / "valid" / "images"
    if raw_label_dir is None:
        raw_label_dir = PROJECT_ROOT / "data" / "kitti" / "training" / "label_2"
    if calib_dir is None:
        calib_dir = Path(raw_label_dir).parent / "calib"

    val_images_dir = Path(val_images_dir)
    raw_label_dir = Path(raw_label_dir)
    calib_dir = Path(calib_dir) if calib_dir is not None else None

    image_paths = sorted(list(val_images_dir.glob("*.png")) + list(val_images_dir.glob("*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No validation images found in {val_images_dir}")

    model = YOLO(str(model_path))

    all_preds = []
    all_gts = []
    all_gt_depth_entries = []
    all_estimators = []

    for img_path in tqdm(image_paths, desc=f"Evaluating YOLO: {model_path.name}"):
        img = Image.open(img_path).convert("RGB")
        frame_w, frame_h = img.size

        result = model.predict(
            source=img,
            conf=conf_thresh,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]

        pred = yolo_result_to_prediction_dict(result)
        gt, gt_depth_entries = load_kitti_ground_truth(raw_label_dir / f"{img_path.stem}.txt")
        estimator = make_depth_estimator(
            calib_path=(calib_dir / f"{img_path.stem}.txt") if calib_dir else None,
            frame_height=frame_h,
            frame_width=frame_w,
        )

        all_preds.append(pred)
        all_gts.append(gt)
        all_gt_depth_entries.append(gt_depth_entries)
        all_estimators.append(estimator)

    metrics = compute_detection_metrics(all_preds, all_gts, iou_thresh=iou_thresh)
    metrics.update(compute_distance_metrics(all_preds, all_gt_depth_entries, all_estimators, iou_thresh=iou_thresh))
    metrics["num_images"] = len(image_paths)
    metrics["conf_thresh"] = conf_thresh
    metrics["iou_thresh"] = iou_thresh
    metrics["model_path"] = str(model_path)

    # Optional Ultralytics metric, for reference only. Do not use this as primary
    # when comparing with CenterNet custom metric.
    if data_yaml is not None:
        try:
            ultra = model.val(data=str(data_yaml), split="val", imgsz=imgsz, device=device, verbose=False)
            metrics["ultralytics_mAP50"] = float(ultra.box.map50)
            metrics["ultralytics_mAP50_95"] = float(ultra.box.map)
        except Exception as e:
            metrics["ultralytics_val_error"] = str(e)

    if save_json_path is not None:
        save_json_path = Path(save_json_path)
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics


def measure_latency(
    model_path=DEFAULT_YOLO_BEST_PATH,
    val_images_dir: str | Path | None = None,
    imgsz: int = 960,
    device: str | None = None,
    conf_thresh: float = 0.3,
    warmup: int = 10,
    max_images: int = 200,
):
    if val_images_dir is None:
        val_images_dir = PROJECT_ROOT / "data" / "kitti" / "processed_yolo" / "valid" / "images"

    val_images_dir = Path(val_images_dir)
    image_paths = sorted(list(val_images_dir.glob("*.png")) + list(val_images_dir.glob("*.jpg")))[:max_images]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {val_images_dir}")

    detector = YOLODetector(
        model_path=str(model_path),
        confidence_threshold=conf_thresh,
        imgsz=imgsz,
        device=device,
    )

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]

    for img in pil_images[:warmup]:
        _ = detector.detect(img)

    start = time.perf_counter()
    for img in pil_images:
        _ = detector.detect(img)
    elapsed = time.perf_counter() - start

    latency_ms = elapsed / len(pil_images) * 1000.0
    fps = len(pil_images) / elapsed if elapsed > 0 else 0.0

    return {
        "latency_ms": float(latency_ms),
        "fps": float(fps),
        "latency_num_images": len(pil_images),
    }


if __name__ == "__main__":
    metrics = evaluate_yolo_model()
    print(json.dumps(metrics, indent=2))
