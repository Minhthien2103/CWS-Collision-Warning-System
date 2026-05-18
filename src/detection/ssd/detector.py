"""Torchvision SSD detector wrapper.

The project uses a fine-tuned ``torchvision_ssd300_vgg16`` checkpoint saved at
``checkpoints/ssd/ssd_torchvision_best.pth``. This wrapper converts the
Torchvision output into the common demo format:
``[x1, y1, x2, y2, score, label]``.
"""

import sys
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
import torchvision.ops as ops
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import ssd300_vgg16

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.base_detector import BaseDetector
from . import config as cfg


class SSDDetector(BaseDetector):
    DEFAULT_TORCHVISION_CKPT = PROJECT_ROOT / "checkpoints" / "ssd" / "ssd_torchvision_best.pth"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        conf_thr: float = 0.3,
        nms_thr: float = 0.45,
        device: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else self.DEFAULT_TORCHVISION_CKPT
        self.conf_thr = confidence_threshold if confidence_threshold is not None else conf_thr
        self.nms_thr = nms_thr
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backend = "torchvision"
        self.load_model()

    def load_model(self) -> None:
        """Load the fine-tuned Torchvision SSD300 checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                "SSD checkpoint not found. Place the fine-tuned checkpoint at "
                f"{self.model_path}"
            )

        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
        if not isinstance(ckpt, dict) or ckpt.get("architecture") != "torchvision_ssd300_vgg16":
            raise ValueError(
                "Unsupported SSD checkpoint format. Expected architecture="
                "'torchvision_ssd300_vgg16'."
            )

        num_classes = int(ckpt.get("num_classes", cfg.NUM_CLASSES))
        self.model = ssd300_vgg16(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        metrics = ckpt.get("metrics", {})
        map_value = metrics.get("mAP")
        map_text = f", mAP {map_value:.4f}" if isinstance(map_value, (float, int)) else ""
        print(
            f"[SSD] Loaded torchvision checkpoint: {self.model_path} "
            f"(epoch {ckpt.get('epoch', '?')}{map_text})"
        )

    def preprocess(self, image: Union[np.ndarray, Image.Image]) -> list[torch.Tensor]:
        """Convert a PIL RGB image or OpenCV BGR frame to Torchvision input."""
        if isinstance(image, Image.Image):
            rgb = np.array(image.convert("RGB"))
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return [TF.to_tensor(Image.fromarray(rgb)).to(self.device)]

    def inference(self, preprocessed_input: list[torch.Tensor]) -> dict:
        """Run Torchvision SSD inference."""
        with torch.no_grad():
            return self.model(preprocessed_input)[0]

    def postprocess(self, raw_output: dict) -> np.ndarray:
        """Apply score filtering/NMS and return [x1, y1, x2, y2, score, label]."""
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
