"""
Generic object detection evaluation metrics.

This module is model-agnostic and dataset-agnostic.
It operates entirely on already-decoded bounding boxes and scores —
no knowledge of any specific model architecture or label format.

Metrics
-------
- IoU            : Intersection-over-Union between two boxes
- AP (per class) : 11-point interpolated Average Precision
- mAP            : mean AP across all classes
- mIoU           : mean IoU over matched prediction–GT pairs
- Distance MAE   : mean |pred_depth − gt_depth| using a DepthEstimator

Input contract
--------------
All functions expect boxes in [x1, y1, x2, y2] format in **image pixel space**
(or any consistent coordinate space for mAP/mIoU — the depth estimator requires
image-pixel boxes).

Prediction dicts
~~~~~~~~~~~~~~~~
    {
        'boxes'   : np.ndarray [N, 4]       (x1, y1, x2, y2)
        'scores'  : np.ndarray [N]          confidence scores
        'classes' : np.ndarray [N] int      class indices
    }

GT dicts (for mAP / mIoU)
~~~~~~~~~~~~~~~~~~~~~~~~~~
    {
        'boxes'   : np.ndarray [M, 4]
        'classes' : np.ndarray [M] int
    }

GT depth list (for Distance MAE)  — one list per image
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    [ (class_id: int, depth_m: float), ... ]
    Provide None / [] to skip depth for that image.

Usage
-----
    from src.evaluation.eval_metrics import compute_metrics
    from src.utils.depth_estimator import DepthEstimator

    de = DepthEstimator()
    de.set_frame_size(frame_height=375, frame_width=1242)

    results = compute_metrics(
        all_preds     = [...],
        all_gts       = [...],
        num_classes   = 5,
        class_names   = {0: 'Car', 1: 'Van', ...},
        iou_thresh    = 0.5,
        depth_estimator = de,
        gt_depths     = [[...], ...],   # one list per image
    )
    # results keys: 'mAP', 'per_class_AP', 'mIoU', 'distance_mae'
"""
import numpy as np

from src.utils.depth_estimator import DepthEstimator


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def compute_iou(box1, box2) -> float:
    """
    Compute Intersection-over-Union for two boxes in [x1, y1, x2, y2] format.

    Args:
        box1, box2 : array-like of length 4

    Returns:
        float in [0, 1]
    """
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-6

    return inter / union


# ---------------------------------------------------------------------------
# Per-class Average Precision (11-point interpolation)
# ---------------------------------------------------------------------------

def compute_ap_for_class(pred_boxes, pred_scores, gt_boxes,
                         iou_thresh: float = 0.5) -> float:
    """
    Compute Average Precision for a single class over a full dataset.

    Args:
        pred_boxes  : list of np.ndarray [N_i, 4] — one array per image
        pred_scores : list of np.ndarray [N_i]    — confidence scores
        gt_boxes    : list of np.ndarray [M_i, 4] — one array per image
        iou_thresh  : float — IoU threshold to count a detection as TP

    Returns:
        float AP in [0, 1]
    """
    total_gt = sum(len(g) for g in gt_boxes)
    if total_gt == 0:
        return 0.0

    all_scores: list = []
    all_tp: list     = []

    for pboxes, pscores, gboxes in zip(pred_boxes, pred_scores, gt_boxes):
        matched_gt: set = set()

        # Sort predictions by descending score for this image
        order = np.argsort(-np.asarray(pscores)) if len(pscores) else []
        for idx in order:
            pb = pboxes[idx]
            ps = pscores[idx]

            best_iou = 0.0
            best_j   = -1
            for j, gb in enumerate(gboxes):
                if j in matched_gt:
                    continue
                iou = compute_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_j   = j

            if best_iou >= iou_thresh and best_j != -1:
                all_tp.append(1)
                matched_gt.add(best_j)
            else:
                all_tp.append(0)
            all_scores.append(float(ps))

    if not all_scores:
        return 0.0

    order     = np.argsort(-np.array(all_scores))
    tp_sorted = np.array(all_tp)[order]
    cum_tp    = np.cumsum(tp_sorted)
    cum_fp    = np.cumsum(1 - tp_sorted)

    precision = cum_tp / (cum_tp + cum_fp + 1e-6)
    recall    = cum_tp / (total_gt + 1e-6)

    # 11-point interpolation
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        p_at_r = precision[recall >= r]
        ap += p_at_r.max() if p_at_r.size > 0 else 0.0
    return ap / 11.0


# ---------------------------------------------------------------------------
# Distance MAE using DepthEstimator
# ---------------------------------------------------------------------------

def compute_distance_mae(all_preds: list,
                         gt_depths: list,
                         depth_estimator: DepthEstimator,
                         iou_thresh: float = 0.5) -> float | None:
    """
    Compute mean absolute error between predicted and ground-truth depth.

    Depth is estimated by calling ``depth_estimator.estimate_depth(bbox, class_id)``
    on the best-matching predicted box for each GT object.

    Args:
        all_preds       : list of prediction dicts (one per image)
                          Each dict: {'boxes': [N,4], 'scores': [N], 'classes': [N]}
                          Boxes must be in image-pixel space so that the
                          DepthEstimator can interpret them correctly.
        gt_depths       : list of lists (one per image).
                          Each inner list: [(class_id: int, depth_m: float), ...]
                          Use [] or None to skip an image.
        depth_estimator : a DepthEstimator instance (must have set_frame_size()
                          called before use).
        iou_thresh      : float — minimum IoU for a prediction to be matched to a GT

    Returns:
        float MAE in metres, or None if no valid predictions were found.
    """
    if depth_estimator is None:
        return None

    abs_errors: list = []

    for pred, img_gt_depths in zip(all_preds, gt_depths):
        if not img_gt_depths:
            continue

        p_boxes   = np.asarray(pred['boxes'])   if len(pred['boxes'])   else np.empty((0, 4))
        p_scores  = np.asarray(pred['scores'])  if len(pred['scores'])  else np.empty((0,))
        p_classes = np.asarray(pred['classes']) if len(pred['classes']) else np.empty((0,), dtype=int)

        for gt_item in img_gt_depths:
            cls_id = gt_item[0]
            gt_depth = gt_item[-1]
            
            # Filter predictions to this class
            cls_mask   = p_classes == cls_id
            cls_boxes  = p_boxes[cls_mask]
            cls_scores = p_scores[cls_mask]

            if len(cls_boxes) == 0:
                continue

            # Pick the highest-confidence prediction for this class
            best_idx  = int(np.argmax(cls_scores))
            best_box  = cls_boxes[best_idx]

            # Estimate depth via the shared DepthEstimator
            pred_depth = depth_estimator.estimate_depth(best_box, cls_id)
            if pred_depth < 0:  # estimator returns -1.0 on failure
                continue

            abs_errors.append(abs(pred_depth - gt_depth))

    return float(np.mean(abs_errors)) if abs_errors else None


# ---------------------------------------------------------------------------
# Aggregate metrics over a full val set
# ---------------------------------------------------------------------------

def compute_metrics(all_preds: list,
                    all_gts: list,
                    num_classes: int,
                    class_names: dict,
                    iou_thresh: float = 0.5,
                    depth_estimator: DepthEstimator | None = None,
                    gt_depths: list | None = None) -> dict:
    """
    Compute mAP, mIoU, and optionally Distance MAE over a validation set.

    Args:
        all_preds       : list of prediction dicts (one per image)
                          {'boxes': [N,4], 'scores': [N], 'classes': [N]}
        all_gts         : list of GT dicts (one per image)
                          {'boxes': [M,4], 'classes': [M]}
        num_classes     : total number of classes
        class_names     : dict {int_id -> str_name}
        iou_thresh      : IoU threshold for TP/FP
        depth_estimator : optional DepthEstimator instance.
                          If provided together with gt_depths, Distance MAE
                          is computed.
        gt_depths       : optional list of per-image GT depth lists.
                          Each inner list: [(class_id: int, depth_m: float), ...]

    Returns:
        dict:
            'mAP'          : float
            'per_class_AP' : dict {class_name: float}
            'mIoU'         : float
            'distance_mae' : float or None
    """
    # ── mAP + mIoU accumulators ───────────────────────────────────────────
    pred_boxes_per_cls  = {c: [] for c in range(num_classes)}
    pred_scores_per_cls = {c: [] for c in range(num_classes)}
    gt_boxes_per_cls    = {c: [] for c in range(num_classes)}
    all_iou_vals: list  = []

    for pred, gt in zip(all_preds, all_gts):
        p_boxes   = np.asarray(pred['boxes'])    if len(pred['boxes'])   else np.empty((0, 4))
        p_scores  = np.asarray(pred['scores'])   if len(pred['scores'])  else np.empty((0,))
        p_classes = np.asarray(pred['classes'])  if len(pred['classes']) else np.empty((0,), dtype=int)
        g_boxes   = np.asarray(gt['boxes'])      if len(gt['boxes'])     else np.empty((0, 4))
        g_classes = np.asarray(gt['classes'])    if len(gt['classes'])   else np.empty((0,), dtype=int)

        for cls_id in range(num_classes):
            pb = p_boxes[p_classes == cls_id]
            ps = p_scores[p_classes == cls_id]
            gb = g_boxes[g_classes == cls_id]

            pred_boxes_per_cls[cls_id].append(pb)
            pred_scores_per_cls[cls_id].append(ps)
            gt_boxes_per_cls[cls_id].append(gb)

            # mIoU — accumulate IoU for matched pairs
            matched_g: set = set()
            for box in pb:
                best_iou = 0.0
                best_j   = -1
                for j, gbox in enumerate(gb):
                    if j in matched_g:
                        continue
                    v = compute_iou(box, gbox)
                    if v > best_iou:
                        best_iou = v
                        best_j   = j
                if best_j != -1 and best_iou >= iou_thresh:
                    matched_g.add(best_j)
                    all_iou_vals.append(best_iou)

    # ── AP per class ─────────────────────────────────────────────────────
    aps: dict = {}
    for cls_id in range(num_classes):
        cls_name = class_names.get(cls_id, str(cls_id))
        aps[cls_name] = compute_ap_for_class(
            pred_boxes_per_cls[cls_id],
            pred_scores_per_cls[cls_id],
            gt_boxes_per_cls[cls_id],
            iou_thresh=iou_thresh,
        )

    mean_ap  = float(np.mean(list(aps.values()))) if aps else 0.0
    mean_iou = float(np.mean(all_iou_vals)) if all_iou_vals else 0.0

    # ── Distance MAE ─────────────────────────────────────────────────────
    dist_mae = None
    if depth_estimator is not None and gt_depths is not None:
        dist_mae = compute_distance_mae(
            all_preds       = all_preds,
            gt_depths       = gt_depths,
            depth_estimator = depth_estimator,
            iou_thresh      = iou_thresh,
        )

    return {
        'mAP':          mean_ap,
        'per_class_AP': aps,
        'mIoU':         mean_iou,
        'distance_mae': dist_mae,
    }
