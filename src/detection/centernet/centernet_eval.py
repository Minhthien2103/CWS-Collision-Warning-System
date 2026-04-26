"""
CenterNet-specific evaluation utilities.

This module handles everything that is specific to:
  - CenterNet model output format  (hm / wh / reg tensors)
  - KITTI dataset label format     (label_2/*.txt, column 13 = depth)

It uses the generic metrics from src.evaluation.eval_metrics and adds:
  - decode_centernet()          — heatmap → bounding boxes
  - load_kitti_gt_depth()       — parse KITTI label_2 for ground-truth depths
  - predict_distance_from_box() — monocular depth estimate from box height
  - evaluate_centernet_model()  — full val-loop: mAP + mIoU + Distance MAE

Usage
-----
    from src.detection.centernet.centernet_eval import evaluate_centernet_model

    results = evaluate_centernet_model(model, val_loader, label_dir, device)
    # results = {'mAP': ..., 'per_class_AP': {...}, 'mIoU': ..., 'distance_mae': ...}
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.eval_metrics import compute_metrics, compute_iou


# ---------------------------------------------------------------------------
# CenterNet class constants
# ---------------------------------------------------------------------------

CLASS_NAMES: dict = {
    0: 'Car',
    1: 'Van',
    2: 'Truck',
    3: 'Pedestrian',
    4: 'Cyclist',
}
CLASS_IDS: dict = {v: k for k, v in CLASS_NAMES.items()}
NUM_CLASSES: int = len(CLASS_NAMES)

# Approximate real-world heights per class (metres) — for monocular depth
_OBJECT_HEIGHTS: dict = {
    'Car':        1.65,
    'Van':        2.10,
    'Truck':      3.50,
    'Pedestrian': 1.75,
    'Cyclist':    1.75,
}

# KITTI camera focal length (fy) divided by CenterNet down-ratio (4)
# Used to convert heatmap-space box height → metric distance.
_FY_HEATMAP: float = 721.5 / 4.0


# ---------------------------------------------------------------------------
# CenterNet output decoding
# ---------------------------------------------------------------------------

def decode_centernet(hm: torch.Tensor,
                     wh: torch.Tensor,
                     reg: torch.Tensor,
                     threshold: float = 0.3,
                     top_k: int = 100) -> list:
    """
    Decode raw CenterNet model outputs into bounding boxes.

    Args:
        hm        : Tensor [B, C, H, W] — class heatmap (after sigmoid)
        wh        : Tensor [B, 2, H, W] — predicted width & height
        reg       : Tensor [B, 2, H, W] — sub-pixel centre offset
        threshold : float — minimum score to keep a detection
        top_k     : int   — maximum detections per image before thresholding

    Returns:
        List of dicts, one per image in the batch:
            {
                'boxes'   : np.ndarray [N, 4]  (x1, y1, x2, y2) in heatmap pixels
                'scores'  : np.ndarray [N]
                'classes' : np.ndarray [N]  (int class index)
            }
    """
    batch, num_cls, H, W = hm.shape

    # Local-maximum suppression via max-pool (keeps only peak positions)
    hm_pad = F.pad(hm, (1, 1, 1, 1), mode='constant', value=-1)
    hm_max = F.max_pool2d(hm_pad, kernel_size=3, stride=1, padding=0)
    hm = hm * (hm_max <= hm).float()

    results = []
    for b in range(batch):
        hm_flat = hm[b].view(num_cls, -1)               # [C, H*W]
        scores_all, _ = hm_flat.max(dim=0)               # best-class score per position

        topk_scores, topk_pos = torch.topk(
            scores_all, min(top_k, scores_all.numel())
        )
        topk_cls = hm_flat[:, topk_pos].argmax(dim=0)    # class index for each top-k pos

        ys = topk_pos.float() // W
        xs = topk_pos.float() % W

        reg_b = reg[b].view(2, -1).permute(1, 0)         # [H*W, 2]
        wh_b  = wh[b].view(2, -1).permute(1, 0)          # [H*W, 2]

        reg_k = reg_b[topk_pos]                           # [K, 2]
        wh_k  = torch.clamp(wh_b[topk_pos], min=0.0)     # [K, 2]

        cx = xs + reg_k[:, 0]
        cy = ys + reg_k[:, 1]

        x1 = cx - wh_k[:, 0] / 2
        y1 = cy - wh_k[:, 1] / 2
        x2 = cx + wh_k[:, 0] / 2
        y2 = cy + wh_k[:, 1] / 2

        mask    = topk_scores > threshold
        boxes   = torch.stack([x1, y1, x2, y2], dim=1)[mask].cpu().numpy()
        scores  = topk_scores[mask].cpu().numpy()
        classes = topk_cls[mask].cpu().numpy()

        results.append({'boxes': boxes, 'scores': scores, 'classes': classes})

    return results


# ---------------------------------------------------------------------------
# KITTI ground-truth depth loader
# ---------------------------------------------------------------------------

def load_kitti_gt_depth(label_path: str) -> list:
    """
    Parse a KITTI label_2 file and return ground-truth depths.

    KITTI label_2 format (space-separated, 15 fields):
        type  truncated  occluded  alpha  x1  y1  x2  y2  h  w  l  x  y  z  rotation_y
        [0]   [1]        [2]       [3]    [4] [5] [6] [7] [8][9][10][11][12][13][14]

    Field [13] is location_z — distance from the camera centre in metres.

    Args:
        label_path : str — absolute path to a *.txt KITTI label file

    Returns:
        List of (class_name: str, depth_m: float) for supported classes.
        Returns [] if the file does not exist or has no valid entries.
    """
    entries = []
    if not os.path.exists(label_path):
        return entries

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue
            cls_name = parts[0]
            if cls_name not in CLASS_IDS:
                continue
            try:
                depth = float(parts[13])
            except ValueError:
                continue
            if depth > 0:
                entries.append((cls_name, depth))

    return entries


# ---------------------------------------------------------------------------
# Monocular distance from box height
# ---------------------------------------------------------------------------

def predict_distance_from_box(box_h_px: float,
                               class_name: str,
                               fy: float = _FY_HEATMAP) -> float | None:
    """
    Estimate object distance using the pinhole camera model:
        depth = (real_height * fy) / pixel_height

    Args:
        box_h_px   : float — predicted box height in heatmap pixels
        class_name : str   — one of CLASS_NAMES values
        fy         : float — focal length in heatmap pixels (default: KITTI fy / 4)

    Returns:
        float depth in metres, or None if box_h_px is too small
    """
    if box_h_px < 1e-3:
        return None
    real_h = _OBJECT_HEIGHTS.get(class_name, 1.65)
    return (real_h * fy) / box_h_px


# ---------------------------------------------------------------------------
# Full CenterNet validation evaluation
# ---------------------------------------------------------------------------

def evaluate_centernet_model(model,
                              val_loader,
                              label_dir: str,
                              device,
                              iou_thresh: float = 0.5,
                              score_thresh: float = 0.3) -> dict:
    """
    Run a full validation pass for a CenterNet model and return all metrics.

    Computes:
        - mAP  (and per-class AP) via 11-point interpolation
        - mIoU over matched prediction–GT pairs
        - Distance MAE using KITTI label_2 ground-truth depths

    Args:
        model        : CenterNet model (returns dict with 'hm', 'wh', 'reg')
        val_loader   : DataLoader — each batch must contain:
                         'image'    Tensor [B, 3, H, W]
                         'hm'       Tensor [B, C, h, w]  (GT heatmap)
                         'wh'       Tensor [B, 2, h, w]
                         'reg'      Tensor [B, 2, h, w]
                         'reg_mask' Tensor [B, 1, h, w]
                         'img_stem' list[str]  — filename without extension
                                                 (e.g. '000001'), used for
                                                 matching KITTI label files.
                                                 If missing, Distance MAE
                                                 is skipped.
        label_dir    : str — path to the KITTI label_2 directory
        device       : torch.device
        iou_thresh   : float
        score_thresh : float — prediction confidence threshold

    Returns:
        dict:
            'mAP'          : float
            'per_class_AP' : dict {class_name: float}
            'mIoU'         : float
            'distance_mae' : float or None
    """
    model.eval()

    all_preds: list       = []
    all_gts: list         = []
    dist_abs_errors: list = []

    with torch.no_grad():
        for batch in val_loader:
            imgs      = batch['image'].to(device)
            gt_hm     = batch['hm'].to(device)
            gt_wh     = batch['wh'].to(device)
            gt_reg    = batch['reg'].to(device)
            img_stems = batch.get('img_stem', [None] * imgs.shape[0])

            outputs = model(imgs)

            # Decode model predictions and GT heatmaps into box lists
            preds_batch = decode_centernet(
                outputs['hm'], outputs['wh'], outputs['reg'],
                threshold=score_thresh,
            )
            gts_batch = decode_centernet(
                gt_hm, gt_wh, gt_reg,
                threshold=0.3,
            )

            for b_idx, (pred, gt) in enumerate(zip(preds_batch, gts_batch)):
                all_preds.append(pred)
                all_gts.append(gt)

                # ── Distance MAE ──────────────────────────────────────────
                stem = img_stems[b_idx]
                if stem is None or label_dir is None:
                    continue

                label_path = os.path.join(label_dir, f'{stem}.txt')
                gt_depths  = load_kitti_gt_depth(label_path)

                for cls_name, gt_depth in gt_depths:
                    cls_id      = CLASS_IDS[cls_name]
                    cls_mask    = pred['classes'] == cls_id
                    cls_boxes   = pred['boxes'][cls_mask]
                    cls_scores  = pred['scores'][cls_mask]

                    if len(cls_boxes) == 0:
                        continue

                    # Use highest-confidence prediction for this class
                    best_idx  = int(np.argmax(cls_scores))
                    best_box  = cls_boxes[best_idx]
                    box_h     = max(0.0, float(best_box[3] - best_box[1]))
                    pred_depth = predict_distance_from_box(box_h, cls_name)

                    if pred_depth is not None:
                        dist_abs_errors.append(abs(pred_depth - gt_depth))

    # ── Generic mAP + mIoU ───────────────────────────────────────────────
    metrics = compute_metrics(
        all_preds   = all_preds,
        all_gts     = all_gts,
        num_classes = NUM_CLASSES,
        class_names = CLASS_NAMES,
        iou_thresh  = iou_thresh,
    )

    dist_mae = float(np.mean(dist_abs_errors)) if dist_abs_errors else None
    metrics['distance_mae'] = dist_mae

    return metrics
