"""
Checkpoint format (saved by train_ssd.py):
    {
        "model_state_dict":       <state_dict>,
        "optimizer_state_dict":   ...,
        "epoch":                  int,
        "train_loss":             float,
        "val_loss":               float,
        "best_val_loss":          float,
        "num_classes":            int,
    }

Output of detect():
    np.ndarray of shape [N, 6] = [x1, y1, x2, y2, score, label]
"""

import sys
from pathlib import Path
from typing import Tuple, TypedDict, Union, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.ops as ops
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import ssd300_vgg16

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.base_detector import BaseDetector
from . import config as cfg
from .model import get_model
from .loss import generate_anchors, cxcywh_to_xyxy


class ResizeMeta(TypedDict):
    scale: float
    pad_x: int
    pad_y: int


def _decode_boxes(loc_pred: torch.Tensor, anchors_cx: torch.Tensor) -> torch.Tensor:
    """Decode SSD regression offsets -> xyxy normalized [0, 1]."""
    cx = loc_pred[:, 0] * 0.1 * anchors_cx[:, 2] + anchors_cx[:, 0]
    cy = loc_pred[:, 1] * 0.1 * anchors_cx[:, 3] + anchors_cx[:, 1]
    w  = torch.exp(loc_pred[:, 2] * 0.2) * anchors_cx[:, 2]
    h  = torch.exp(loc_pred[:, 3] * 0.2) * anchors_cx[:, 3]
    return cxcywh_to_xyxy(torch.stack([cx, cy, w, h], dim=1)).clamp(0.0, 1.0)


# ── Main class ───────────────────────────────────────────────────────────────

class SSDDetector(BaseDetector):
    DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "ssd" / "ssd_best.pth"
    DEFAULT_TORCHVISION_CKPT = PROJECT_ROOT / "checkpoints" / "ssd" / "ssd_torchvision_best.pth"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        conf_thr: float = 0.3,
        nms_thr: float = 0.45,
        device: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else self._resolve_default_checkpoint()
        self.conf_thr   = confidence_threshold if confidence_threshold is not None else conf_thr
        self.nms_thr    = nms_thr
        self.device     = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._meta: ResizeMeta = {"scale": 1.0, "pad_x": 0, "pad_y": 0}
        self.backend = "custom"
        self.load_model()

    @classmethod
    def _resolve_default_checkpoint(cls) -> Path:
        if cls.DEFAULT_TORCHVISION_CKPT.exists():
            return cls.DEFAULT_TORCHVISION_CKPT
        return cls.DEFAULT_CKPT

    # ── BaseDetector interface ────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load SSD300 architecture và weights từ checkpoint."""
        ckpt = None
        if self.model_path.exists():
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)

        if isinstance(ckpt, dict) and ckpt.get("architecture") == "torchvision_ssd300_vgg16":
            self.backend = "torchvision"
            num_classes = int(ckpt.get("num_classes", cfg.NUM_CLASSES))
            self.model = ssd300_vgg16(
                weights=None,
                weights_backbone=None,
                num_classes=num_classes,
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            metrics = ckpt.get("metrics", {})
            map_value = metrics.get("mAP")
            map_text = f", mAP {map_value:.4f}" if isinstance(map_value, (float, int)) else ""
            print(
                f"[SSD] Loaded torchvision checkpoint: {self.model_path}  "
                f"(epoch {ckpt.get('epoch', '?')}{map_text})"
            )
            self.model.eval()
            return

        self.backend = "custom"
        self.model = get_model(cfg.NUM_CLASSES).to(self.device)
        self.anchors_cx = generate_anchors(cfg.INPUT_SIZE).to(self.device)

        if isinstance(ckpt, dict):
            self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
            print(f"[SSD] Loaded checkpoint: {self.model_path}  "
                  f"(epoch {ckpt.get('epoch', '?')}, "
                  f"val_loss {ckpt.get('val_loss', float('nan')):.4f})")
        else:
            print(f"[SSD] Warning: checkpoint not found at {self.model_path}")

        self.model.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """LetterBox resize -> normalize -> batch tensor."""
        if isinstance(image, Image.Image):
            image = np.array(image)

        if self.backend == "torchvision":
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = TF.to_tensor(Image.fromarray(rgb)).to(self.device)
            return [tensor]

        orig_h, orig_w = image.shape[:2]

        scale = cfg.INPUT_SIZE / max(orig_w, orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        pad_x = (cfg.INPUT_SIZE - new_w) // 2
        pad_y = (cfg.INPUT_SIZE - new_h) // 2

        resized = cv2.resize(image, (new_w, new_h))
        padded  = cv2.copyMakeBorder(
            resized,
            pad_y, cfg.INPUT_SIZE - new_h - pad_y,
            pad_x, cfg.INPUT_SIZE - new_w - pad_x,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

        rgb    = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = TF.to_tensor(Image.fromarray(rgb))
        tensor = TF.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        # Lưu metadata để postprocess unscale về ảnh gốc
        self._meta = {"scale": scale, "pad_x": pad_x, "pad_y": pad_y}

        return tensor.unsqueeze(0).to(self.device)

    def inference(self, preprocessed_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of SSD."""
        with torch.no_grad():
            if self.backend == "torchvision":
                return self.model(preprocessed_input)[0]
            loc_preds, conf_preds = self.model(preprocessed_input)
        loc_pred  = loc_preds[0]                      # (8732, 4)
        conf_pred = F.softmax(conf_preds[0], dim=1)   # (8732, NUM_CLASSES)
        return loc_pred, conf_pred

    def postprocess(self, raw_output: Union[Tuple[torch.Tensor, torch.Tensor], dict]) -> np.ndarray:
        """Decode boxes, NMS, unscale to original pixels -> [N, 6]."""
        if self.backend == "torchvision":
            boxes = raw_output["boxes"].detach().cpu()
            scores = raw_output["scores"].detach().cpu()
            labels = raw_output["labels"].detach().cpu()

            keep_mask = (scores > self.conf_thr) & (labels > 0) & (labels < cfg.NUM_CLASSES)
            if not keep_mask.any():
                return np.empty((0, 6), dtype=np.float32)

            results = []
            for cls_id in range(1, cfg.NUM_CLASSES):
                cls_mask = keep_mask & (labels == cls_id)
                if not cls_mask.any():
                    continue
                cls_boxes = boxes[cls_mask]
                cls_scores = scores[cls_mask]
                keep = ops.nms(cls_boxes, cls_scores, self.nms_thr)
                for k in keep:
                    x1, y1, x2, y2 = cls_boxes[k].tolist()
                    results.append([x1, y1, x2, y2, cls_scores[k].item(), float(cls_id)])

            if not results:
                return np.empty((0, 6), dtype=np.float32)
            return np.array(results, dtype=np.float32)

        loc_pred, conf_pred = raw_output
        scale = self._meta["scale"]
        pad_x = self._meta["pad_x"]
        pad_y = self._meta["pad_y"]

        decoded = _decode_boxes(loc_pred, self.anchors_cx)  # [8732, 4] in [0,1]

        # Unpad + unscale → pixel gốc
        decoded *= cfg.INPUT_SIZE
        decoded[:, [0, 2]] = (decoded[:, [0, 2]] - pad_x) / scale
        decoded[:, [1, 3]] = (decoded[:, [1, 3]] - pad_y) / scale

        results = []
        for cls_id in range(1, cfg.NUM_CLASSES):      # bỏ background (0)
            scores = conf_pred[:, cls_id]
            mask   = scores > self.conf_thr
            if not mask.any():
                continue
            b    = decoded[mask]
            s    = scores[mask]
            keep = ops.nms(b, s, self.nms_thr)
            for k in keep:
                x1, y1, x2, y2 = b[k].tolist()
                results.append([x1, y1, x2, y2, s[k].item(), float(cls_id)])

        if not results:
            return np.empty((0, 6), dtype=np.float32)
        return np.array(results, dtype=np.float32)

if __name__ == '__main__':
    # Test script nhanh: Đọc một ảnh, detect và hiện lên màn hình
    import os
    import matplotlib.pyplot as plt
    
    # Tìm thử 1 ảnh kitti trong data/
    sample_img_path = str(PROJECT_ROOT / 'data/kitti/training/image_2/000000.png')
    
    if os.path.exists(sample_img_path):
        print(f'Testing SSD on {sample_img_path}...')
        detector = SSDDetector()
        img_bgr = cv2.imread(sample_img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Chạy dự đoán
        results = detector.detect(img_bgr)
        print(f'Found {len(results)} objects.')
        
        # Vẽ boxes
        plt.figure(figsize=(12, 4))
        plt.imshow(img_rgb)
        ax = plt.gca()
        
        for box in results:
            x1, y1, x2, y2, score, label_id = box
            w, h = x2 - x1, y2 - y1
            ax.add_patch(plt.Rectangle((x1, y1), w, h, fill=False, color='red', linewidth=2))
            ax.text(x1, y1 - 5, f'{cfg.CLASSES[int(label_id)]}: {score:.2f}', 
                    color='white', fontsize=10, bbox=dict(facecolor='red', alpha=0.5))
            
        plt.axis('off')
        plt.title('SSD Test Inference')
        plt.show()
    else:
        print('Test skipped: No sample image found at', sample_img_path)
