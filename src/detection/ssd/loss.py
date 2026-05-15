"""
Anchor generation and MultiBox Loss for SSD300.

Anchor encoding follows the SSD paper:
  dx = (gt_cx - anc_cx) / (anc_w * 0.1)
  dy = (gt_cy - anc_cy) / (anc_h * 0.1)
  dw = log(gt_w / anc_w) / 0.2
  dh = log(gt_h / anc_h) / 0.2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List

from . import config as cfg


# ── Anchor Utilities ─────────────────────────────────────────────────────────

def generate_anchors(image_size: int = cfg.INPUT_SIZE) -> torch.Tensor:
    """
    Generate all default (anchor) boxes for SSD300.

    Returns:
        anchors: (8732, 4) in normalized [cx, cy, w, h]
    """
    anchors = []

    for k, f in enumerate(cfg.FEATURE_MAPS):
        s_k  = cfg.ANCHOR_SIZES[k]   / image_size
        s_k2 = cfg.ANCHOR_SIZES_2[k] / image_size

        for i in range(f):
            for j in range(f):
                cx = (j + 0.5) / f
                cy = (i + 0.5) / f

                # Aspect ratio 1:1, scale s_k
                anchors.append([cx, cy, s_k,  s_k])
                # Aspect ratio 1:1, geometric-mean scale
                anchors.append([cx, cy, (s_k * s_k2) ** 0.5, (s_k * s_k2) ** 0.5])

                for ar in cfg.ASPECT_RATIOS[k]:
                    anchors.append([cx, cy, s_k * (ar ** 0.5), s_k / (ar ** 0.5)])
                    anchors.append([cx, cy, s_k / (ar ** 0.5), s_k * (ar ** 0.5)])

    anchors = torch.tensor(anchors, dtype=torch.float32).clamp(0.0, 1.0)
    return anchors   # (N_anchors, 4)


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [cx, cy, w, h] → [x1, y1, x2, y2]."""
    return torch.stack([
        boxes[:, 0] - boxes[:, 2] / 2,
        boxes[:, 1] - boxes[:, 3] / 2,
        boxes[:, 0] + boxes[:, 2] / 2,
        boxes[:, 1] + boxes[:, 3] / 2,
    ], dim=1)


def compute_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """
    Pairwise IoU between two sets of boxes (xyxy format).

    Args:
        boxes_a: (N, 4)
        boxes_b: (M, 4)
    Returns:
        iou: (N, M)
    """
    ix1 = torch.max(boxes_a[:, 0].unsqueeze(1), boxes_b[:, 0].unsqueeze(0))
    iy1 = torch.max(boxes_a[:, 1].unsqueeze(1), boxes_b[:, 1].unsqueeze(0))
    ix2 = torch.min(boxes_a[:, 2].unsqueeze(1), boxes_b[:, 2].unsqueeze(0))
    iy2 = torch.min(boxes_a[:, 3].unsqueeze(1), boxes_b[:, 3].unsqueeze(0))

    inter  = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union  = area_a.unsqueeze(1) + area_b.unsqueeze(0) - inter

    return inter / union.clamp(min=1e-6)


def encode_offsets(
    gt_boxes_xyxy:  torch.Tensor,
    anchors_cxcywh: torch.Tensor,
) -> torch.Tensor:
    """
    Encode GT boxes relative to anchors using SSD encoding.

    Args:
        gt_boxes_xyxy:  (N, 4) normalized [x1,y1,x2,y2]
        anchors_cxcywh: (N, 4) normalized [cx,cy,w,h]
    Returns:
        offsets: (N, 4) encoded [dx, dy, dw, dh]
    """
    gt_cx = (gt_boxes_xyxy[:, 0] + gt_boxes_xyxy[:, 2]) / 2
    gt_cy = (gt_boxes_xyxy[:, 1] + gt_boxes_xyxy[:, 3]) / 2
    gt_w  =  gt_boxes_xyxy[:, 2] - gt_boxes_xyxy[:, 0]
    gt_h  =  gt_boxes_xyxy[:, 3] - gt_boxes_xyxy[:, 1]

    dx = (gt_cx - anchors_cxcywh[:, 0]) / (anchors_cxcywh[:, 2] * 0.1)
    dy = (gt_cy - anchors_cxcywh[:, 1]) / (anchors_cxcywh[:, 3] * 0.1)
    dw = torch.log(gt_w.clamp(min=1e-6) / anchors_cxcywh[:, 2]) / 0.2
    dh = torch.log(gt_h.clamp(min=1e-6) / anchors_cxcywh[:, 3]) / 0.2

    return torch.stack([dx, dy, dw, dh], dim=1)


# ── MultiBox Loss ────────────────────────────────────────────────────────────

class MultiBoxLoss(nn.Module):
    """
    SSD MultiBox Loss = Localization Loss + Confidence Loss.

    • Only positive anchors contribute to localization loss.
    • Hard negative mining: keeps top (neg_pos_ratio × num_positives) negatives.
    """

    def __init__(
        self,
        num_classes:    int,
        iou_threshold:  float = cfg.IOU_THRESHOLD,
        neg_pos_ratio:  int   = cfg.NEG_POS_RATIO,
        device:         str   = "cpu",
    ):
        super().__init__()
        self.num_classes   = num_classes
        self.iou_threshold = iou_threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.device        = device

        anchors_cxcywh     = generate_anchors()
        self.anchors_cx    = anchors_cxcywh.to(device)           # (A, 4) cx/cy/w/h
        self.anchors_xy    = cxcywh_to_xyxy(anchors_cxcywh).to(device)  # (A, 4) x1y1x2y2

        print(f"MultiBoxLoss ready | anchors: {len(self.anchors_cx)}")

    def forward(
        self, 
        predictions: Tuple[torch.Tensor, torch.Tensor], 
        gt_boxes_list: List[torch.Tensor], 
        gt_labels_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """Calculate MultiBoxLoss for a batch."""
        loc_pred, conf_pred = predictions
        B, A = loc_pred.shape[:2]

        loc_targets  = torch.zeros(B, A, 4,  device=self.device)
        conf_targets = torch.zeros(B, A,     device=self.device, dtype=torch.long)

        for i in range(B):
            gt_boxes  = gt_boxes_list[i].to(self.device)
            gt_labels = gt_labels_list[i].to(self.device)

            if len(gt_boxes) == 0:
                continue

            loc_targets[i], conf_targets[i] = self._match_anchors(gt_boxes, gt_labels)

        # ── Localization loss (positive anchors only) ─────────
        pos_mask = conf_targets > 0
        loc_loss = F.smooth_l1_loss(
            loc_pred[pos_mask],
            loc_targets[pos_mask],
            reduction="sum",
        )

        # ── Confidence loss + hard negative mining ────────────
        conf_loss_all = F.cross_entropy(
            conf_pred.view(-1, self.num_classes),
            conf_targets.view(-1),
            reduction="none",
        ).view(B, -1)

        neg_mask = self._hard_negative_mining(conf_loss_all, pos_mask)

        conf_loss = (
            conf_loss_all[pos_mask].sum() +
            conf_loss_all[neg_mask].sum()
        )

        total_pos = pos_mask.sum().float().clamp(min=1)
        return (loc_loss + conf_loss) / total_pos

    def _match_anchors(
        self, gt_boxes: torch.Tensor, gt_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Matches GT boxes to anchors and returns encoded targets."""
        iou_mat = compute_iou(self.anchors_xy, gt_boxes)  # (A, N)

        best_gt_iou, best_gt_idx = iou_mat.max(dim=1)     # per anchor

        # Ensure every GT is matched to at least one anchor
        _, best_anc_per_gt = iou_mat.max(dim=0)           # per GT
        best_gt_idx[best_anc_per_gt] = torch.arange(len(gt_boxes), device=self.device)
        best_gt_iou[best_anc_per_gt] = 1.0

        matched_labels = gt_labels[best_gt_idx]
        matched_labels[best_gt_iou < self.iou_threshold] = 0  # background

        matched_boxes = gt_boxes[best_gt_idx]
        loc_targets = encode_offsets(matched_boxes, self.anchors_cx)
        
        return loc_targets, matched_labels

    def _hard_negative_mining(
        self, conf_loss_all: torch.Tensor, pos_mask: torch.Tensor
    ) -> torch.Tensor:
        """Selects hard negatives to maintain pos:neg ratio."""
        B, A = pos_mask.shape
        num_pos = pos_mask.sum(dim=1, keepdim=True).clamp(min=1)
        num_neg = (self.neg_pos_ratio * num_pos).clamp(max=A - 1)

        # Zero-out positives then pick top-k loss negatives
        conf_loss_neg = conf_loss_all.clone()
        conf_loss_neg[pos_mask] = 0
        _, sort_idx = conf_loss_neg.sort(dim=1, descending=True)
        _, rank_idx = sort_idx.sort(dim=1)
        neg_mask = rank_idx < num_neg
        
        return neg_mask
