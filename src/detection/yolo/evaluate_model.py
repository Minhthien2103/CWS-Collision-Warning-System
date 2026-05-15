import json
import math
import time
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

# ── Import từ eval_metrics để dùng chung, tránh trùng lặp ──────────────────
from src.evaluation.eval_metrics import (
    compute_iou,           # thay thế calculate_iou()
    compute_ap_for_class,  # thay thế compute_ap()
)


KITTI_CAM_HEIGHT = 1.65

FALLBACK_HORIZON_RATIO = 0.50
FALLBACK_FY_RATIO = 0.85
FALLBACK_FX_RATIO = 0.35


# ---------------------------------------------------------------------------
# KITTI-specific helpers (không có trong eval_metrics)
# ---------------------------------------------------------------------------

def load_kitti_ground_truth(label_path: Path):
    """
    Parse một file label KITTI (.txt) thành GT dict và danh sách depth.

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
    Build DepthEstimator per-image. Dùng intrinsics từ P2 nếu có calib,
    ngược lại fallback về demo defaults.

    Hàm này giữ nguyên vì eval_metrics dùng single estimator,
    còn KITTI cần per-image estimator do mỗi ảnh có calib riêng.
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
    """Chuyển YOLO output sang format chuẩn (boxes/scores/classes)."""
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


# ---------------------------------------------------------------------------
# Detection metrics — dùng compute_iou + compute_ap_for_class từ eval_metrics
# ---------------------------------------------------------------------------

def compute_detection_metrics(all_preds, all_gts, iou_thresh=0.5):
    """
    Tính mAP, mIoU, per-class AP cho toàn bộ validation set.
    """
    pred_boxes_per_cls: dict = defaultdict(list)   # cls_id -> [np.ndarray[N,4], ...]
    pred_scores_per_cls: dict = defaultdict(list)  # cls_id -> [np.ndarray[N], ...]
    gt_boxes_per_cls: dict = defaultdict(list)     # cls_id -> [np.ndarray[M,4], ...]

    total_iou = 0.0
    matched_objects = 0

    for preds, gts in zip(all_preds, all_gts):
        p_boxes = preds["boxes"]
        p_scores = preds["scores"]
        p_classes = preds["classes"]
        g_boxes = gts["boxes"]
        g_classes = gts["classes"]

        # ── Per-class lists cho AP ──
        for cls_id in DEMO_CLASS_NAMES:
            mask_p = p_classes == cls_id
            mask_g = g_classes == cls_id
            pred_boxes_per_cls[cls_id].append(p_boxes[mask_p])
            pred_scores_per_cls[cls_id].append(p_scores[mask_p])
            gt_boxes_per_cls[cls_id].append(g_boxes[mask_g])

        # ── mIoU: match prediction → GT theo score descending ──
        gt_matched = np.zeros(len(g_boxes), dtype=bool)
        if len(p_scores) > 0:
            order = np.argsort(-p_scores)
            p_boxes_s = p_boxes[order]
            p_scores_s = p_scores[order]
            p_classes_s = p_classes[order]
        else:
            p_boxes_s, p_scores_s, p_classes_s = p_boxes, p_scores, p_classes

        for p_box, _, p_cls in zip(p_boxes_s, p_scores_s, p_classes_s):
            p_cls = int(p_cls)
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt_box in enumerate(g_boxes):
                if gt_matched[gt_idx]:
                    continue
                if int(g_classes[gt_idx]) != p_cls:
                    continue
                iou = compute_iou(p_box, gt_box)  # ← dùng eval_metrics
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thresh and best_gt_idx >= 0:
                gt_matched[best_gt_idx] = True
                total_iou += best_iou
                matched_objects += 1

    # ── AP per class dùng eval_metrics.compute_ap_for_class ──
    per_class_AP = {}
    aps = []

    for cls_id, cls_name in DEMO_CLASS_NAMES.items():
        has_gt = any(len(g) > 0 for g in gt_boxes_per_cls[cls_id])
        if not has_gt:
            per_class_AP[cls_name] = 0.0
            continue

        ap = compute_ap_for_class(   # ← dùng eval_metrics
            pred_boxes=pred_boxes_per_cls[cls_id],
            pred_scores=pred_scores_per_cls[cls_id],
            gt_boxes=gt_boxes_per_cls[cls_id],
            iou_thresh=iou_thresh,
        )
        per_class_AP[cls_name] = float(ap)
        aps.append(float(ap))

    return {
        "mAP": float(np.mean(aps)) if aps else 0.0,
        "mIoU": float(total_iou / matched_objects) if matched_objects > 0 else 0.0,
        "matched_objects": int(matched_objects),
        "per_class_AP": per_class_AP,
    }


# ---------------------------------------------------------------------------
# Distance metrics
# ---------------------------------------------------------------------------

def compute_distance_metrics(all_preds, all_gt_depth_entries, all_estimators, iou_thresh=0.5):
    """Tính Distance MAE và RMSE dùng DepthEstimator per-image."""
    abs_errors = []
    squared_errors = []

    for preds, gt_entries, estimator in zip(all_preds, all_gt_depth_entries, all_estimators):
        if len(gt_entries) == 0 or len(preds["boxes"]) == 0:
            continue
            
        # Thêm mảng đánh dấu prediction đã được dùng để tính sai số cho 1 GT box
        num_preds = len(preds["boxes"])
        pred_matched = np.zeros(num_preds, dtype=bool)

        for gt_cls, gt_box, gt_depth in gt_entries:
            best_iou = 0.0
            best_box = None

            for p_box in cls_boxes:
                iou = compute_iou(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_idx = p_idx

            # Nếu tìm thấy một box đủ tốt và chưa match với GT nào khác
            if best_iou >= iou_thresh and best_pred_idx >= 0:
                pred_matched[best_pred_idx] = True # Đánh dấu là đã match
                best_box = preds["boxes"][best_pred_idx]
                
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


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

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
    """Đánh giá YOLO model trên KITTI validation set."""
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

    image_paths = sorted(
        list(val_images_dir.glob("*.png")) + list(val_images_dir.glob("*.jpg"))
    )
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
    metrics.update(
        compute_distance_metrics(all_preds, all_gt_depth_entries, all_estimators, iou_thresh=iou_thresh)
    )
    metrics["num_images"] = len(image_paths)
    metrics["conf_thresh"] = conf_thresh
    metrics["iou_thresh"] = iou_thresh
    metrics["model_path"] = str(model_path)

    if save_json_path is not None:
        save_json_path = Path(save_json_path)
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def measure_latency(
    model_path=DEFAULT_YOLO_BEST_PATH,
    val_images_dir: str | Path | None = None,
    imgsz: int = 960,
    device: str | None = None,
    conf_thresh: float = 0.5,
    warmup: int = 10,
    max_images: int = 200,
):
    """
    Đo latency và FPS của YOLO detector.
    """
    if val_images_dir is None:
        val_images_dir = PROJECT_ROOT / "data" / "kitti" / "processed_yolo" / "valid" / "images"

    val_images_dir = Path(val_images_dir)
    image_paths = sorted(
        list(val_images_dir.glob("*.png")) + list(val_images_dir.glob("*.jpg"))
    )[:max_images]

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
    latency = measure_latency()
    metrics.update(latency)
    print(json.dumps(metrics, indent=2))