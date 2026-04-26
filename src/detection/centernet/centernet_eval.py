"""
CenterNet-specific evaluation utilities.

This module handles everything that is specific to:
  - CenterNet model output format  (hm / wh / reg tensors)
  - KITTI dataset label format     (label_2/*.txt, column 13 = depth)

It uses the generic metrics from src.evaluation.eval_metrics and adds:
  - decode_centernet()          \u2014 heatmap \u2192 bounding boxes
  - scale_boxes_to_image()      \u2014 upscales boxes to 512x512 image space
  - load_kitti_gt_depth()       \u2014 parse KITTI label_2 for ground-truth depths
  - load_kitti_calib()          \u2014 configure per-image DepthEstimator
  - evaluate_centernet_model()  \u2014 full val-loop: mAP + mIoU + Distance MAE
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.eval_metrics import compute_iou, compute_metrics, compute_distance_mae
from src.utils.depth_estimator import DepthEstimator
from src.utils.constants import Calibration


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

# CenterNet down-ratio: heatmap is 4x smaller than the input image
_DOWN_RATIO: int = 4

# Model input size (dataset resizes every image to this before training)
_MODEL_H: int = 512
_MODEL_W: int = 512

# Original KITTI image dimensions (before resize to 512x512)
_KITTI_ORIG_H: int = 375
_KITTI_ORIG_W: int = 1242

# Camera height above ground for the KITTI acquisition vehicle (metres)
_KITTI_CAM_HEIGHT: float = 1.65

# Apparent-size real-world heights per class (metres)
# Keyed on float(class_id) to match DepthEstimator.obj_heights format.
_OBJ_HEIGHTS: dict = {
    0.0: 1.65,   # Car
    1.0: 2.10,   # Van
    2.0: 3.50,   # Truck
    3.0: 1.75,   # Pedestrian
    4.0: 1.75,   # Cyclist
    5.0: 1.65,   # Other (generic)
}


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
        hm        : Tensor [B, C, H, W] \u2014 class heatmap (after sigmoid)
        wh        : Tensor [B, 2, H, W] \u2014 predicted width & height
        reg       : Tensor [B, 2, H, W] \u2014 sub-pixel centre offset
        threshold : float \u2014 minimum score to keep a detection
        top_k     : int   \u2014 maximum detections per image before thresholding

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
    Scale decoded bounding boxes from heatmap-pixel space (e.g., 128x128)
    to image-pixel space (e.g., 512x512).

    Args:
        preds      : List of prediction dicts from `decode_centernet`.
        down_ratio : CenterNet downsampling ratio (typically 4).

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

    Field [13] is location_z \u2014 distance from the camera centre in metres.

    Args:
        label_path : str \u2014 absolute path to a *.txt KITTI label file

    Returns:
        List of (class_id: int, depth_m: float) for supported classes.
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
                # [4] [5] [6] [7] are x1, y1, x2, y2 in original image pixels
                orig_box = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
                depth = float(parts[13])
            except ValueError:
                continue
            if depth > 0:
                entries.append((CLASS_IDS[cls_name], orig_box, depth))

    return entries


# ---------------------------------------------------------------------------
# KITTI calibration loader
# ---------------------------------------------------------------------------

def load_kitti_calib(calib_path: str):
    """
    Load a KITTI calib file and return a DepthEstimator configured for the
    512x512 model-input space.

    The raw intrinsics (fy, cy, fx) are read from P2 of the calib file, which
    is calibrated for the *original* KITTI image (375x375 or similar).
    We scale them proportionally so they match the 512x512 resize used by
    the dataset.

    Args:
        calib_path : str \u2014 absolute path to a KITTI *.txt calib file

    Returns:
        DepthEstimator instance (already configured) or None if file missing /
        P2 unavailable.
    """
    if not os.path.exists(calib_path):
        return None

    try:
        calib = Calibration(calib_path)
        intrinsics = calib.get_camera_intrinsics(camera_id=2)
        if intrinsics is None:
            return None
    except Exception:
        return None

    fx_orig, fy_orig, cx_orig, cy_orig = intrinsics

    # Scale intrinsics from original KITTI resolution to 512x512.
    scale_h = _MODEL_H / _KITTI_ORIG_H
    scale_w = _MODEL_W / _KITTI_ORIG_W

    fy_512  = fy_orig * scale_h
    cy_512  = cy_orig * scale_h
    fx_512  = fx_orig * scale_w

    # Convert to ratio form expected by DepthEstimator.set_frame_size()
    fy_ratio      = fy_512 / _MODEL_H
    horizon_ratio = cy_512 / _MODEL_H
    fx_ratio      = fx_512 / _MODEL_W

    estimator = DepthEstimator(camera_height=_KITTI_CAM_HEIGHT)
    estimator.obj_heights = _OBJ_HEIGHTS
    estimator.set_frame_size(
        frame_height  = _MODEL_H,
        frame_width   = _MODEL_W,
        horizon_ratio = horizon_ratio,
        fy_ratio      = fy_ratio,
        fx_ratio      = fx_ratio,
    )
    return estimator


def _fallback_estimator() -> DepthEstimator:
    """Return a KITTI-average DepthEstimator for when calib is unavailable."""
    # KITTI average intrinsics scaled to 512x512
    est = DepthEstimator(camera_height=_KITTI_CAM_HEIGHT)
    est.obj_heights = _OBJ_HEIGHTS
    est.set_frame_size(
        frame_height  = _MODEL_H,
        frame_width   = _MODEL_W,
        horizon_ratio = 0.461,   # cy  = 172.8/375
        fy_ratio      = 1.924,   # fy  = 721.5 x (512/375) / 512
        fx_ratio      = 0.579,   # fx  = 718.9 / 1242
    )
    return est


# ---------------------------------------------------------------------------
# Full CenterNet validation evaluation
# ---------------------------------------------------------------------------

def evaluate_centernet_model(model,
                              val_loader,
                              label_dir: str,
                              device,
                              calib_dir: str = None,
                              iou_thresh: float = 0.5,
                              score_thresh: float = 0.3) -> dict:
    """
    Run a full validation pass for a CenterNet model and return all metrics.

    Computes:
        - mAP  (and per-class AP) via 11-point interpolation
        - mIoU over matched prediction-GT pairs
        - Distance MAE  (depth predicted by DepthEstimator vs. KITTI label_2)
    """
    model.eval()

    # Cache for calib-derived estimators (one per unique stem)
    _calib_cache: dict = {}

    def _get_estimator(stem: str):
        """Return a DepthEstimator for the given image stem."""
        if stem in _calib_cache:
            return _calib_cache[stem]
        if calib_dir is not None:
            calib_path = os.path.join(calib_dir, f'{stem}.txt')
            est = load_kitti_calib(calib_path)
        else:
            est = None
        if est is None:
            est = _fallback_estimator()
        _calib_cache[stem] = est
        return est

    all_preds:      list = []   # heatmap-space, for mAP / mIoU
    all_gts:        list = []   # heatmap-space
    all_preds_img:  list = []   # image-pixel-space, for Distance MAE
    all_gt_depths:  list = []   # [(cls_id, depth_m), ...] per image
    all_estimators: list = []   # DepthEstimator per image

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

            # Scale predictions to 512x512 image-pixel space for DepthEstimator
            preds_img = scale_boxes_to_image(preds_hm, down_ratio=_DOWN_RATIO)

            for b_idx, (pred_img, pred_hm, gt) in enumerate(
                zip(preds_img, preds_hm, gts_hm)
            ):
                stem = img_stems[b_idx]

                # mAP + mIoU use heatmap-space boxes
                all_preds.append(pred_hm)
                all_gts.append(gt)
                all_preds_img.append(pred_img)

                # Per-image DepthEstimator from real calib
                estimator = _get_estimator(stem) if stem else _fallback_estimator()
                all_estimators.append(estimator)

                # Ground-truth depths from label_2
                if stem is not None and label_dir is not None:
                    label_path = os.path.join(label_dir, f'{stem}.txt')
                    img_depths = load_kitti_gt_depth(label_path)
                else:
                    img_depths = []
                all_gt_depths.append(img_depths)

    # \u2500\u2500 Compute mAP + mIoU (heatmap-space boxes) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    # Use the first available estimator for the generic compute_metrics call
    shared_estimator = all_estimators[0] if all_estimators else _fallback_estimator()
    metrics = compute_metrics(
        all_preds       = all_preds,
        all_gts         = all_gts,
        num_classes     = NUM_CLASSES,
        class_names     = CLASS_NAMES,
        iou_thresh      = iou_thresh,
    )

    # \u2500\u2500 Compute Distance MAE using per-image calibrated estimators \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    # We must match predictions to GT boxes using IoU to calculate distance
    # errors correctly. GT boxes from text files are in original KITTI resolution.
    abs_errors = []
    
    # Pre-calculate scaling factors from 512x512 back to original KITTI size
    scale_x = _KITTI_ORIG_W / _MODEL_W
    scale_y = _KITTI_ORIG_H / _MODEL_H
    
    for pred_img, img_gt_list, est in zip(all_preds_img, all_gt_depths, all_estimators):
        if not img_gt_list or not pred_img['boxes'].shape[0]:
            continue
            
        # Scale all predicted boxes for this image back to original KITTI coords
        preds_orig_boxes = pred_img['boxes'].copy()
        preds_orig_boxes[:, [0, 2]] *= scale_x
        preds_orig_boxes[:, [1, 3]] *= scale_y
        
        for gt_cls_id, gt_box, gt_depth in img_gt_list:
            # Filter predictions to this class
            mask = pred_img['classes'] == gt_cls_id
            if not mask.any():
                continue
                
            cls_preds_orig = preds_orig_boxes[mask]
            cls_preds_512  = pred_img['boxes'][mask]
            
            # Find the best matching prediction by IoU
            best_iou = 0.0
            best_idx = -1
            
            for i, p_box in enumerate(cls_preds_orig):
                iou = compute_iou(gt_box, p_box.tolist())
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
                    
            if best_iou >= iou_thresh:
                # Estimate depth using the 512x512 box because DepthEstimator
                # was configured for the 512x512 space
                box_512 = cls_preds_512[best_idx]
                pred_depth = est.estimate_depth(box_512, gt_cls_id)
                if pred_depth > 0:
                    abs_errors.append(abs(pred_depth - gt_depth))

    metrics['distance_mae'] = float(np.mean(abs_errors)) if abs_errors else None

    return metrics

