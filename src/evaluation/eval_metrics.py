"""
Generic object detection evaluation metrics.
This module is model-agnostic and dataset-agnostic.
"""
import numpy as np
from collections import defaultdict
from src.utils.depth_estimator import DepthEstimator

def compute_iou(box1, box2) -> float:
    ix1, iy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    ix2, iy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-6
    return inter / union

def compute_ap_for_class(pred_boxes, pred_scores, gt_boxes, iou_thresh: float = 0.5) -> float:
    total_gt = sum(len(g) for g in gt_boxes)
    if total_gt == 0: return 0.0
    all_scores, all_tp = [], []
    for pboxes, pscores, gboxes in zip(pred_boxes, pred_scores, gt_boxes):
        matched_gt = set()
        order = np.argsort(-np.asarray(pscores)) if len(pscores) else []
        for idx in order:
            pb, ps = pboxes[idx], pscores[idx]
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gboxes):
                if j in matched_gt: continue
                iou = compute_iou(pb, gb)
                if iou > best_iou: best_iou, best_j = iou, j
            if best_iou >= iou_thresh and best_j != -1:
                all_tp.append(1)
                matched_gt.add(best_j)
            else:
                all_tp.append(0)
            all_scores.append(float(ps))
    if not all_scores: return 0.0
    order = np.argsort(-np.array(all_scores))
    tp_sorted = np.array(all_tp)[order]
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(1 - tp_sorted)
    precision = cum_tp / (cum_tp + cum_fp + 1e-6)
    recall = cum_tp / (total_gt + 1e-6)
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        p_at_r = precision[recall >= r]
        ap += p_at_r.max() if p_at_r.size > 0 else 0.0
    return ap / 11.0

def compute_distance_mae(all_preds: list, gt_depths: list, depth_estimator: DepthEstimator, iou_thresh: float = 0.5) -> float | None:
    if depth_estimator is None: return None
    abs_errors = []
    for pred, img_gt_depths in zip(all_preds, gt_depths):
        if not img_gt_depths: continue
        p_boxes = np.asarray(pred['boxes']) if len(pred['boxes']) else np.empty((0, 4))
        p_scores = np.asarray(pred['scores']) if len(pred['scores']) else np.empty((0,))
        p_classes = np.asarray(pred['classes']) if len(pred['classes']) else np.empty((0,), dtype=int)
        for gt_item in img_gt_depths:
            cls_id, gt_depth = gt_item[0], gt_item[-1]
            cls_mask = p_classes == cls_id
            cls_boxes, cls_scores = p_boxes[cls_mask], p_scores[cls_mask]
            if len(cls_boxes) == 0: continue
            best_idx = int(np.argmax(cls_scores))
            pred_depth = depth_estimator.estimate_depth(cls_boxes[best_idx], cls_id)
            if pred_depth > 0: abs_errors.append(abs(pred_depth - gt_depth))
    return float(np.mean(abs_errors)) if abs_errors else None

def compute_metrics(all_preds: list, all_gts: list, num_classes: int, class_names: dict,
                    iou_thresh: float = 0.5, depth_estimator: DepthEstimator | None = None,
                    gt_depths: list | None = None) -> dict:
    pred_boxes_per_cls = defaultdict(list)
    pred_scores_per_cls = defaultdict(list)
    gt_boxes_per_cls = defaultdict(list)
    all_iou_vals = []
    valid_class_ids = sorted(class_names.keys())

    for pred, gt in zip(all_preds, all_gts):
        p_boxes = np.asarray(pred['boxes']) if len(pred['boxes']) else np.empty((0, 4))
        p_scores = np.asarray(pred['scores']) if len(pred['scores']) else np.empty((0,))
        p_classes = np.asarray(pred['classes']) if len(pred['classes']) else np.empty((0,), dtype=int)
        g_boxes = np.asarray(gt['boxes']) if len(gt['boxes']) else np.empty((0, 4))
        g_classes = np.asarray(gt['classes']) if len(gt['classes']) else np.empty((0,), dtype=int)

        for cls_id in valid_class_ids:
            pb, ps = p_boxes[p_classes == cls_id], p_scores[p_classes == cls_id]
            gb = g_boxes[g_classes == cls_id]
            pred_boxes_per_cls[cls_id].append(pb)
            pred_scores_per_cls[cls_id].append(ps)
            gt_boxes_per_cls[cls_id].append(gb)
            matched_g = set()
            for box in pb:
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(gb):
                    if j in matched_g: continue
                    v = compute_iou(box, gbox)
                    if v > best_iou: best_iou, best_j = v, j
                if best_j != -1 and best_iou >= iou_thresh:
                    matched_g.add(best_j)
                    all_iou_vals.append(best_iou)

    aps = {}
    for cls_id in valid_class_ids:
        cls_name = class_names.get(cls_id, str(cls_id))
        aps[cls_name] = compute_ap_for_class(
            pred_boxes_per_cls[cls_id], pred_scores_per_cls[cls_id],
            gt_boxes_per_cls[cls_id], iou_thresh=iou_thresh
        )
    mean_ap = float(np.mean(list(aps.values()))) if aps else 0.0
    mean_iou = float(np.mean(all_iou_vals)) if all_iou_vals else 0.0

    dist_mae = compute_distance_mae(all_preds, gt_depths, depth_estimator, iou_thresh) if depth_estimator and gt_depths else None
    return {'mAP': mean_ap, 'per_class_AP': aps, 'mIoU': mean_iou, 'distance_mae': dist_mae}