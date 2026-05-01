"""
Checkpoint format:
    {
        "model_state_dict":       <state_dict>,
        "optimizer_state_dict":   ...,
        "lr_scheduler_state_dict": ...,
        "epoch":        int,
        "train_loss":   float,
        "best_val_loss": float,
        "global_step":  int,
    }

Output of detect():
    np.ndarray of shape [N, 6] = [x1, y1, x2, y2, score, label]
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Allow absolute imports from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.base_detector import BaseDetector

KITTI_CLASSES = [
    "__background__",  # 0
    "Car",             # 1
    "Van",             # 2
    "Truck",           # 3
    "Pedestrian",      # 4
    "Cyclist",         # 5
]
NUM_CLASSES = len(KITTI_CLASSES)  # 6


class FRCNNDetector(BaseDetector):

    def __init__(self, model_path=None, score_threshold=0.7, device=None):
        if model_path is None:
            self.model_path = str(
                PROJECT_ROOT / "checkpoints" / "frcnn" / "frcnn_best.pth"
            )
        else:
            self.model_path = str(model_path)

        self.score_threshold = score_threshold

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.load_model()

    def load_model(self):
        print(f"[FRCNN] Loading model from: {self.model_path}")
        print(f"[FRCNN] Device: {self.device}")

        self.model = fasterrcnn_resnet50_fpn(weights=None)
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, NUM_CLASSES
        )

        # Load weights from checkpoint
        ckpt = torch.load(self.model_path, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.model.load_state_dict(state_dict)

        epoch = ckpt.get("epoch", "?")
        best_val = ckpt.get("best_val_loss", float("nan"))
        print(f"[FRCNN] Loaded checkpoint — epoch {epoch}, best_val_loss {best_val:.4f}")

        self.model.to(self.device)
        self.model.eval()
        print("[FRCNN] Model ready.")

    def preprocess(self, image):
        """
        Convert an image to a normalised float tensor on the target device.

        Parameters
        ----------
        image : np.ndarray (H,W,3 BGR or RGB) | PIL.Image

        Returns
        -------
        list[torch.Tensor] 
        """
        if isinstance(image, np.ndarray):
            # Assume BGR (OpenCV convention) → convert to RGB
            rgb = image[:, :, ::-1].copy()
            pil_img = Image.fromarray(rgb.astype(np.uint8))
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"[FRCNN] Unsupported image type: {type(image)}")

        # TF.to_tensor normalises uint8 [0,255] → float32 [0,1]
        tensor = TF.to_tensor(pil_img).to(self.device)
        return [tensor]

    @torch.no_grad()
    def inference(self, preprocessed_input):
        """
        Faster R-CNN forward pass.

        Parameters
        ----------
        preprocessed_input : list[torch.Tensor]

        Returns
        -------
        list[dict]  — raw torchvision detection output
        """
        return self.model(preprocessed_input)

    def postprocess(self, raw_output) -> np.ndarray:
        """
        Convert raw torchvision output to [N, 6] = [x1, y1, x2, y2, score, label].

        Parameters
        ----------
        raw_output : list[dict]
            Each dict has keys: "boxes" [M,4], "labels" [M], "scores" [M]

        Returns
        -------
        np.ndarray  shape [N, 6], dtype float32
        """
        pred = raw_output[0]  # a single image

        boxes  = pred["boxes"].cpu().numpy()    
        scores = pred["scores"].cpu().numpy()   
        labels = pred["labels"].cpu().numpy()  

        if len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        keep = (scores >= self.score_threshold) & (labels > 0)
        boxes  = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        if len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        detections = np.column_stack(
            (boxes, scores[:, np.newaxis], labels[:, np.newaxis])
        ).astype(np.float32)
        return detections
