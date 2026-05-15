"""
CenterNet evaluation — mirrors src/detection/yolo/evaluate_model.py.

Runs CenterNetDetector.detect() on every validation image, matches detections
against KITTI label_2 ground-truth, and computes:
    - mAP  (per-class AP via precision/recall curve)
    - mIoU (average IoU over matched prediction-GT pairs)
    - Distance MAE / RMSE  (DepthEstimator vs. KITTI label_2 z-distance)
    - Latency / FPS

Usage (standalone):
    python -m src.detection.centernet.evaluate_model

Usage from app.py:
    python app.py --mode evaluate --model centernet
"""
import json
import math
import time
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CENTERNET_CHECKPOINT_PATH
from src.detection.centernet.detector import CenterNetDetector
from src.detection.centernet.centernet_eval import (
    load_kitti_gt_depth,
    load_kitti_calib,
    _fallback_estimator,
    CLASS_NAMES as CENTERNET_CLASS_NAMES,   # {0:'Car', 1:'Van', ...}
    _MODEL_H, _MODEL_W,
    _KITTI_ORIG_H, _KITTI_ORIG_W,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default checkpoint (auto-discovered by CenterNetDetector if None)
DEFAULT_CENTERNET_BEST_PATH = Path(CENTERNET_CHECKPOINT_PATH) / "centernet_best_weights.pth"

# Default KITTI validation images directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_VAL_IMAGES_DIR = _PROJECT_ROOT / "data" / "kitti" / "training" / "image_2"
DEFAULT_LABEL_DIR      = _PROJECT_ROOT / "data" / "kitti" / "training" / "label_2"
DEFAULT_CALIB_DIR      = _PROJECT_ROOT / "data" / "kitti" / "training" / "calib"

# CenterNet uses 0-based class IDs internally.
# For display / AP computation we keep them 0-based (same as training).
_CENTERNET_CLASS_NAMES = CENTERNET_CLASS_NAMES   # {0:'Car', ..., 5:'Other'}

# KITTI label_2 class name → CenterNet 0-based class ID
_KITTI_TO_CENTERNET_ID = {
    "Car":        0,
    "Van":        1,
    "Truck":      2,
    "Pedestrian": 3,
    "Cyclist":    4,
}


# ---------------------------------------------------------------------------
# Helpers — shared with YOLO evaluator style
# ---------------------------------------------------------------------------

def _calculate_iou(box_a, box_b) -> float:
    xa = max(float(box_a[0]), float(box_b[0]))
    ya = max(float(box_a[1]), float(box_b[1]))
    xb = min(float(box_a[2]), float(box_b[2]))
    yb = min(float(box_a[3]), float(box_b[3]))

    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    denom  = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the precision-recall curve (continuous envelope)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _load_kitti_gt(label_path: Path):
    """
    Parse a KITTI label_2 file.

    Returns
    -------
    gt_dict : dict
        {'boxes': np.ndarray[N,4], 'classes': np.ndarray[N]}
        Boxes are in **original KITTI pixel space** (1242×375).
    depth_entries : list of (centernet_cls_id, gt_box, depth_m)
    """
    boxes, classes, depth_entries = [], [], []

    if not label_path.exists():
        return {
            "boxes":   np.empty((0, 4), dtype=np.float32),
            "classes": np.empty((0,),   dtype=np.int32),
        }, []

    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            cls_name = parts[0]
            if cls_name not in _KITTI_TO_CENTERNET_ID:
                continue
            try:
                box   = [float(parts[4]), float(parts[5]),
                         float(parts[6]), float(parts[7])]
                depth = float(parts[13])
            except ValueError:
                continue

            cls_id = _KITTI_TO_CENTERNET_ID[cls_name]
            boxes.append(box)
            classes.append(cls_id)
            if depth > 0:
                depth_entries.append((cls_id, box, depth))

    return {
        "boxes":   np.array(boxes,   dtype=np.float32) if boxes   else np.empty((0, 4), dtype=np.float32),
        "classes": np.array(classes, dtype=np.int32)   if classes else np.empty((0,),   dtype=np.int32),
    }, depth_entries


def _centernet_det_to_pred_dict(detections: np.ndarray) -> dict:
    """
    Convert CenterNetDetector.detect() output ([N,6] array) to a prediction
    dict compatible with the metric helpers.

    detections columns: x1, y1, x2, y2, score, class_id
    class_id is 0-based (0=Car … 5=Other).
    """
    if detections is None or len(detections) == 0:
        return {
            "boxes":   np.empty((0, 4), dtype=np.float32),
            "scores":  np.empty((0,),   dtype=np.float32),
            "classes": np.empty((0,),   dtype=np.int32),
        }
    return {
        "boxes":   detections[:, :4].astype(np.float32),
        "scores":  detections[:, 4].astype(np.float32),
        "classes": detections[:, 5].astype(np.int32),
    }


def _get_estimator(stem: str, calib_dir: Path | None, cache: dict):
    """Return a per-image DepthEstimator (cached)."""
    if stem in cache:
        return cache[stem]
    est = None
    if calib_dir is not None:
        calib_path = calib_dir / f"{stem}.txt"
        est = load_kitti_calib(str(calib_path))
    if est is None:
        est = _fallback_estimator()
    cache[stem] = est
    return est


# ---------------------------------------------------------------------------
# Detection-metric computation (same logic as YOLO evaluator)
# ---------------------------------------------------------------------------

def _compute_detection_metrics(all_preds, all_gts, iou_thresh=0.5):
    total_iou      = 0.0
    matched_count  = 0
    y_true         = defaultdict(list)
    y_scores       = defaultdict(list)
    num_gt_per_cls = defaultdict(int)

    for preds, gts in zip(all_preds, all_gts):
        p_boxes   = preds["boxes"]
        p_scores  = preds["scores"]
        p_classes = preds["classes"]
        g_boxes   = gts["boxes"]
        g_classes = gts["classes"]

        for c in g_classes:
            num_gt_per_cls[int(c)] += 1

        gt_matched = np.zeros(len(g_boxes), dtype=bool)

        if len(p_scores) > 0:
            order     = np.argsort(-p_scores)
            p_boxes   = p_boxes[order]
            p_scores  = p_scores[order]
            p_classes = p_classes[order]

        for p_box, p_score, p_cls in zip(p_boxes, p_scores, p_classes):
            p_cls    = int(p_cls)
            best_iou = 0.0
            best_idx = -1

            for gt_idx, gt_box in enumerate(g_boxes):
                if gt_matched[gt_idx]:
                    continue
                if int(g_classes[gt_idx]) != p_cls:
                    continue
                iou = _calculate_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx

            if best_iou >= iou_thresh and best_idx >= 0:
                gt_matched[best_idx] = True
                y_true[p_cls].append(1)
                y_scores[p_cls].append(float(p_score))
                total_iou    += best_iou
                matched_count += 1
            else:
                y_true[p_cls].append(0)
                y_scores[p_cls].append(float(p_score))

    per_class_AP = {}
    aps          = []

    for cls_id, cls_name in _CENTERNET_CLASS_NAMES.items():
        n_gt = num_gt_per_cls.get(cls_id, 0)
        if n_gt == 0:
            per_class_AP[cls_name] = 0.0
            continue

        scores = np.array(y_scores.get(cls_id, []), dtype=np.float32)
        trues  = np.array(y_true.get(cls_id,   []), dtype=np.float32)

        if len(scores) == 0:
            ap = 0.0
        else:
            order  = np.argsort(-scores)
            trues  = trues[order]
            tps    = np.cumsum(trues)
            fps    = np.cumsum(1.0 - trues)
            recall    = tps / max(n_gt, 1)
            precision = tps / (tps + fps + np.finfo(float).eps)
            ap        = _compute_ap(recall, precision)

        per_class_AP[cls_name] = float(ap)
        aps.append(float(ap))

    return {
        "mAP":             float(np.mean(aps)) if aps else 0.0,
        "mIoU":            float(total_iou / matched_count) if matched_count > 0 else 0.0,
        "matched_objects": int(matched_count),
        "per_class_AP":    per_class_AP,
    }


def _compute_distance_metrics(all_preds_512, all_gt_depth_entries, all_estimators,
                               iou_thresh=0.5):
    """
    Compute depth error metrics.

    Predictions come in 512×512 pixel space (detector output).
    GT boxes come in original KITTI pixel space (1242×375).
    We scale predictions to KITTI space for IoU matching, then estimate depth
    using the 512×512 box (DepthEstimator is configured for 512×512).
    """
    scale_x = _KITTI_ORIG_W / _MODEL_W
    scale_y = _KITTI_ORIG_H / _MODEL_H

    abs_errors     = []
    squared_errors = []

    for preds, gt_entries, est in zip(all_preds_512, all_gt_depth_entries, all_estimators):
        if not gt_entries or len(preds["boxes"]) == 0:
            continue

        # Scale predicted boxes to KITTI original space for IoU comparison
        boxes_kitti = preds["boxes"].copy()
        boxes_kitti[:, [0, 2]] *= scale_x
        boxes_kitti[:, [1, 3]] *= scale_y

        for gt_cls, gt_box, gt_depth in gt_entries:
            mask = preds["classes"] == gt_cls
            if not mask.any():
                continue

            cls_boxes_kitti = boxes_kitti[mask]
            cls_boxes_512   = preds["boxes"][mask]

            best_iou = 0.0
            best_idx = -1
            for i, p_box in enumerate(cls_boxes_kitti):
                iou = _calculate_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= iou_thresh and best_idx >= 0:
                pred_depth = est.estimate_depth(cls_boxes_512[best_idx], gt_cls)
                if pred_depth > 0:
                    err = abs(float(pred_depth) - float(gt_depth))
                    abs_errors.append(err)
                    squared_errors.append(err ** 2)

    return {
        "distance_mae":           float(np.mean(abs_errors))                    if abs_errors else None,
        "distance_rmse":          float(math.sqrt(np.mean(squared_errors)))     if squared_errors else None,
        "matched_depth_objects":  int(len(abs_errors)),
    }


# ---------------------------------------------------------------------------
# Main evaluation function  (mirrors evaluate_yolo_model)
# ---------------------------------------------------------------------------

def evaluate_centernet_model(
    model_path=None,
    val_images_dir=None,
    label_dir=None,
    calib_dir=None,
    conf_thresh: float = 0.3,   # thống nhất với FRCNN/SSD/HOG (đổi từ 0.3)
    iou_thresh: float = 0.5,
    device: str | None = None,
    save_json_path=None,
) -> dict:
    """
    Full CenterNet evaluation on the KITTI validation split.

    Returns a metrics dict compatible with app.print_metrics():
        mAP, mIoU, distance_mae, distance_rmse, per_class_AP,
        num_images, conf_thresh, iou_thresh, model_path
    """
    # ── Resolve paths ──────────────────────────────────────────────────────
    val_images_dir = Path(val_images_dir) if val_images_dir else DEFAULT_VAL_IMAGES_DIR
    label_dir      = Path(label_dir)      if label_dir      else DEFAULT_LABEL_DIR
    calib_dir      = Path(calib_dir)      if calib_dir      else DEFAULT_CALIB_DIR

    # Load val_ids.txt để đảm bảo đánh giá đúng tập val (đồng bộ với FRCNN/HOG/SSD)
    val_ids_file = _PROJECT_ROOT / "data" / "kitti" / "global_splits" / "val_ids.txt"
    if not val_ids_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {val_ids_file}. Hãy chạy YOLO prepare_data trước."
        )
    with open(val_ids_file, "r", encoding="utf-8") as fh:
        val_ids = [line.strip() for line in fh if line.strip()]

    image_paths = [val_images_dir / f"{stem}.png" for stem in val_ids]
    image_paths = [p for p in image_paths if p.exists()]
    if not image_paths:
        raise FileNotFoundError(f"No validation images found in {val_images_dir}")

    # ── Load detector ──────────────────────────────────────────────────────
    ckpt = str(model_path) if model_path else (
        str(DEFAULT_CENTERNET_BEST_PATH) if DEFAULT_CENTERNET_BEST_PATH.exists() else None
    )
    detector = CenterNetDetector(model_path=ckpt)
    # Override confidence threshold if caller requested a different one
    detector.confidence_threshold = conf_thresh

    # ── Inference loop ─────────────────────────────────────────────────────
    all_preds_512       = []
    all_gts             = []
    all_gt_depth_entries = []
    all_estimators      = []
    calib_cache         = {}
    total_time          = 0.0   # đo latency inline, đồng nhất với FRCNN/HOG/SSD

    for img_path in tqdm(image_paths, desc=f"Evaluating CenterNet"):
        img = Image.open(img_path).convert("RGB")

        # detector.detect() returns [N,6]: x1,y1,x2,y2,score,class_id
        # boxes are in 512×512 pixel space (model input size)
        t0 = time.perf_counter()
        raw_det  = detector.detect(img)
        total_time += time.perf_counter() - t0
        pred     = _centernet_det_to_pred_dict(raw_det)

        gt, gt_depth_entries = _load_kitti_gt(label_dir / f"{img_path.stem}.txt")
        est = _get_estimator(img_path.stem, calib_dir, calib_cache)

        all_preds_512.append(pred)
        all_gts.append(gt)
        all_gt_depth_entries.append(gt_depth_entries)
        all_estimators.append(est)

    # ── Compute metrics ────────────────────────────────────────────────────
    # mAP / mIoU: GT boxes from KITTI labels are in original (1242×375) space.
    # Predicted boxes are in 512×512 space. We need them in the same space for IoU.
    # Scale GT boxes down to 512×512 for the detection metrics.
    scale_x = _MODEL_W / _KITTI_ORIG_W
    scale_y = _MODEL_H / _KITTI_ORIG_H

    all_gts_512 = []
    for gt in all_gts:
        if gt["boxes"].shape[0] == 0:
            all_gts_512.append(gt)
            continue
        boxes_512 = gt["boxes"].copy()
        boxes_512[:, [0, 2]] *= scale_x
        boxes_512[:, [1, 3]] *= scale_y
        all_gts_512.append({"boxes": boxes_512, "classes": gt["classes"]})

    metrics = _compute_detection_metrics(all_preds_512, all_gts_512, iou_thresh=iou_thresh)
    metrics.update(_compute_distance_metrics(
        all_preds_512, all_gt_depth_entries, all_estimators, iou_thresh=iou_thresh
    ))

    metrics["num_images"]  = len(image_paths)
    metrics["conf_thresh"] = conf_thresh
    metrics["iou_thresh"]  = iou_thresh
    metrics["model_path"]  = str(ckpt or "auto-discovered")
    metrics["latency_ms"]  = (total_time / len(image_paths)) * 1000 if image_paths else 0.0
    metrics["fps"]         = len(image_paths) / total_time if total_time > 0 else 0.0

    if save_json_path is not None:
        save_json_path = Path(save_json_path)
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"[CenterNet] Metrics saved to {save_json_path}")

    return metrics


# ---------------------------------------------------------------------------
# Latency benchmark  (mirrors measure_latency in yolo/evaluate_model.py)
# ---------------------------------------------------------------------------

def measure_latency(
    model_path=None,
    val_images_dir=None,
    conf_thresh: float = 0.3,
    warmup: int = 10,
    max_images: int = 200,
) -> dict:
    val_images_dir = Path(val_images_dir) if val_images_dir else DEFAULT_VAL_IMAGES_DIR
    image_paths = sorted(
        list(val_images_dir.glob("*.png")) +
        list(val_images_dir.glob("*.jpg"))
    )[:max_images]

    if not image_paths:
        raise FileNotFoundError(f"No images found in {val_images_dir}")

    ckpt = str(model_path) if model_path else (
        str(DEFAULT_CENTERNET_BEST_PATH) if DEFAULT_CENTERNET_BEST_PATH.exists() else None
    )
    detector = CenterNetDetector(model_path=ckpt)
    detector.confidence_threshold = conf_thresh

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]

    # Warm-up
    for img in pil_images[:warmup]:
        _ = detector.detect(img)

    start = time.perf_counter()
    for img in pil_images:
        _ = detector.detect(img)
    elapsed = time.perf_counter() - start

    latency_ms = elapsed / len(pil_images) * 1000.0
    fps        = len(pil_images) / elapsed if elapsed > 0 else 0.0

    return {
        "latency_ms":        float(latency_ms),
        "fps":               float(fps),
        "latency_num_images": len(pil_images),
    }


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    metrics = evaluate_centernet_model()
    latency = measure_latency()
    metrics.update(latency)
    print(json.dumps(metrics, indent=2))
