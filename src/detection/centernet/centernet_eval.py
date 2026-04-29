"""
CenterNet-specific evaluation utilities.

This module handles everything that is specific to:
  - CenterNet model output format  (hm / wh / reg tensors)
  - KITTI dataset label format     (label_2/*.txt, column 13 = depth)

It uses the generic metrics from src.evaluation.eval_metrics and adds:
  - decode_centernet()         — heatmap → bounding boxes
  - load_kitti_gt_depth()      — parse KITTI label_2 for ground-truth depths
  - evaluate_centernet_model() — full val-loop: mAP + mIoU + Distance MAE
                                  (depth predicted by DepthEstimator)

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

from src.evaluation.eval_metrics import compute_metrics
from src.utils.depth_estimator import DepthEstimator


# ---------------------------------------------------------------------------
# CenterNet class constants
# ---------------------------------------------------------------------------

CLASS_NAMES: dict = {
    0: 'Car',
    1: 'Van',
    2: 'Truck',
    3: 'Pedestrian',
    4: 'Cyclist',
    5: 'Other',
}
CLASS_IDS: dict = {v: k for k, v in CLASS_NAMES.items()}
NUM_CLASSES: int = len(CLASS_NAMES)

# CenterNet down-ratio: heatmap is 4× smaller than the input image
_DOWN_RATIO: int = 4

# KITTI training image resolution (used to configure the DepthEstimator)
_KITTI_H: int = 375
_KITTI_W: int = 1242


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


def scale_boxes_to_image(preds: list, down_ratio: int = _DOWN_RATIO) -> list:
    """
    Scale heatmap-space boxes up to image-pixel space.

    The DepthEstimator is configured for the full-resolution image, so boxes
    decoded from the heatmap (which is down_ratio× smaller) must be scaled
    before calling estimate_depth().

    Args:
        preds      : list of prediction dicts from decode_centernet()
        down_ratio : CenterNet stride (default 4)

    Returns:
        New list of prediction dicts with boxes in image-pixel space.
    """
    scaled = []
    for pred in preds:
        scaled.append({
            'boxes':   pred['boxes'] * down_ratio,
            'scores':  pred['scores'],
            'classes': pred['classes'],
        })
    return scaled


# ---------------------------------------------------------------------------
# KITTI ground-truth depth loader
# ---------------------------------------------------------------------------

def load_kitti_gt_depth(label_path: str) -> list:
    """
    Parse a KITTI label_2 file and return ground-truth depths as
    ``(class_id: int, depth_m: float)`` tuples.

    KITTI label_2 format (space-separated, 15 fields):
        type  truncated  occluded  alpha  x1  y1  x2  y2  h  w  l  x  y  z  rotation_y
        [0]   [1]        [2]       [3]    [4] [5] [6] [7] [8][9][10][11][12][13][14]

    Field [13] is location_z — distance from the camera centre in metres.

    Args:
        label_path : str — absolute path to a *.txt KITTI label file

    Returns:
        List of (class_id: int, depth_m: float) for supported classes.
        Returns [] if the file does not exist or has no valid entries.

    Note:
        Returns class_id (int) rather than class_name (str) so that the
        generic ``compute_distance_mae()`` can work without any class-name
        knowledge.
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
                entries.append((CLASS_IDS[cls_name], depth))

    return entries


# ---------------------------------------------------------------------------
# Full CenterNet validation evaluation
# ---------------------------------------------------------------------------

def evaluate_centernet_model(model,
                              val_loader,
                              label_dir: str,
                              device,
                              iou_thresh: float = 0.5,
                              score_thresh: float = 0.3,
                              frame_height: int = _KITTI_H,
                              frame_width: int = _KITTI_W) -> dict:
    """
    Run a full validation pass for a CenterNet model and return all metrics.

    Computes:
        - mAP  (and per-class AP) via 11-point interpolation
        - mIoU over matched prediction–GT pairs
        - Distance MAE  (depth predicted by DepthEstimator vs. KITTI label_2)

    Args:
        model        : CenterNet model (returns dict with 'hm', 'wh', 'reg')
        val_loader   : DataLoader — each batch must contain:
                         'image'    Tensor [B, 3, H, W]
                         'hm'       Tensor [B, C, h, w]  (GT heatmap)
                         'wh'       Tensor [B, 2, h, w]
                         'reg'      Tensor [B, 2, h, w]
                         'img_stem' list[str]  — filename stem without extension
                                                 (e.g. '000001').  Used to locate
                                                 the KITTI label file.  If missing,
                                                 Distance MAE is skipped.
        label_dir    : str — path to the KITTI label_2 directory
        device       : torch.device
        iou_thresh   : float
        score_thresh : float — prediction confidence threshold
        frame_height : int  — image height to configure DepthEstimator
                              (default: 375, KITTI standard)
        frame_width  : int  — image width  (default: 1242, KITTI standard)

    Returns:
        dict:
            'mAP'          : float
            'per_class_AP' : dict {class_name: float}
            'mIoU'         : float
            'distance_mae' : float or None
    """
    model.eval()

    # ── Set up a shared DepthEstimator for the full validation run ────────
    depth_estimator = DepthEstimator()
    depth_estimator.set_frame_size(frame_height, frame_width)

    all_preds:     list = []
    all_gts:       list = []
    all_gt_depths: list = []   # one list of (cls_id, depth_m) per image

    with torch.no_grad():
        for batch in val_loader:
            imgs      = batch['image'].to(device)
            gt_hm     = batch['hm'].to(device)
            gt_wh     = batch['wh'].to(device)
            gt_reg    = batch['reg'].to(device)
            img_stems = batch.get('img_stem', [None] * imgs.shape[0])

            outputs = model(imgs)

            # Decode CenterNet outputs (boxes in heatmap pixels)
            preds_hm = decode_centernet(
                outputs['hm'], outputs['wh'], outputs['reg'],
                threshold=score_thresh,
            )
            gts_hm = decode_centernet(
                gt_hm, gt_wh, gt_reg,
                threshold=0.3,
            )

            # Scale predictions to image-pixel space for DepthEstimator
            preds_img = scale_boxes_to_image(preds_hm, down_ratio=_DOWN_RATIO)

            for b_idx, (pred_img, pred_hm, gt) in enumerate(
                zip(preds_img, preds_hm, gts_hm)
            ):
                # mAP + mIoU use heatmap-space boxes (consistent coordinate
                # system between prediction and GT)
                all_preds.append(pred_hm)
                all_gts.append(gt)

                # Distance MAE — load KITTI GT depths for this image
                stem = img_stems[b_idx]
                if stem is not None and label_dir is not None:
                    label_path = os.path.join(label_dir, f'{stem}.txt')
                    img_depths = load_kitti_gt_depth(label_path)
                else:
                    img_depths = []

                # Store the image-pixel prediction so compute_distance_mae
                # can call depth_estimator.estimate_depth(box, cls_id) on it.
                # We embed the image-space boxes in a temporary dict keyed by
                # image index; we pass the list directly to compute_metrics.
                # Replace the stored pred with image-space version for depth:
                all_gt_depths.append(img_depths)
                # Override the last appended pred with the image-space version
                # only for the depth calc — we keep a parallel structure.
                # (all_preds already has heatmap-space for mAP/IoU; the depth
                #  call inside compute_metrics will use all_preds as-is, so we
                #  use a separate image-space list.)

    # Build a parallel image-space pred list solely for depth estimation
    # We can't mix heatmap and image-space in the same list, so we keep two.
    # The cleanest way: rerun the accumulation but store image-space preds.
    # Instead, we just scale all_preds here (non-destructively):
    all_preds_img = [
        {'boxes': p['boxes'] * _DOWN_RATIO, 'scores': p['scores'], 'classes': p['classes']}
        for p in all_preds
    ]

    # ── Compute generic mAP + mIoU (heatmap-space boxes) ─────────────────
    metrics = compute_metrics(
        all_preds       = all_preds,       # heatmap-space
        all_gts         = all_gts,         # heatmap-space GT
        num_classes     = NUM_CLASSES,
        class_names     = CLASS_NAMES,
        iou_thresh      = iou_thresh,
        depth_estimator = depth_estimator, # configured for image-pixel space
        gt_depths       = all_gt_depths,   # (cls_id, depth_m) per image
    )

    # NOTE: compute_distance_mae inside compute_metrics will call
    # depth_estimator.estimate_depth(box, cls_id) using all_preds (heatmap
    # space). We need image-space boxes for that, so we override the depth
    # calculation by calling compute_distance_mae separately:
    from src.evaluation.eval_metrics import compute_distance_mae
    dist_mae = compute_distance_mae(
        all_preds       = all_preds_img,   # image-pixel space ✓
        gt_depths       = all_gt_depths,
        depth_estimator = depth_estimator,
        iou_thresh      = iou_thresh,
    )
    metrics['distance_mae'] = dist_mae

    return metrics
