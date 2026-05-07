import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.base_detector import BaseDetector
from src.detection.yolo.constants import DEFAULT_YOLO_BEST_PATH, YOLO_ID_TO_DEMO_ID, YOLO_BEST_IMGSZ


class YOLODetector(BaseDetector):
    """
    YOLO detector adapter for the common CWS pipeline.

    Output:
        np.ndarray [N, 6] = [x1, y1, x2, y2, score, demo_class_id]

    demo_class_id:
        1=Car, 2=Van, 3=Truck, 4=Pedestrian, 5=Cyclist
    """

    def __init__(
        self,
        model_path=None,
        confidence_threshold: float = 0.15,
        imgsz: int = YOLO_BEST_IMGSZ,
        device: str | int | None = "0",
    ):
        self.model_path = str(model_path or DEFAULT_YOLO_BEST_PATH)
        self.confidence_threshold = float(confidence_threshold)
        self.imgsz = int(imgsz)
        self.requested_device = device

        self.model = None
        self.device = "cuda:0" if device is not None and torch.cuda.is_available() else "cpu"

        self.load_model()

    def load_model(self):
        model_path = Path(self.model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"[YOLO] Model not found: {model_path}. "
                f"Copy best.pt to this path or pass a custom model_path."
            )

        self.model = YOLO(self.model_path)

    def preprocess(self, image: np.ndarray | Image.Image):
        return image

    def inference(self, preprocessed_input):
        kwargs = {
            "source": preprocessed_input,
            "conf": self.confidence_threshold,
            "imgsz": self.imgsz,
            "verbose": False,
        }

        if self.requested_device is not None:
            kwargs["device"] = self.requested_device

        return self.model.predict(**kwargs)[0]

    def postprocess(self, raw_output) -> np.ndarray:
        boxes_data = raw_output.boxes

        if boxes_data is None or len(boxes_data) == 0:
            return np.empty((0, 6), dtype=np.float32)

        boxes = boxes_data.xyxy.cpu().numpy().astype(np.float32)
        scores = boxes_data.conf.cpu().numpy().astype(np.float32)
        yolo_classes = boxes_data.cls.cpu().numpy().astype(np.int32)

        demo_classes = np.array(
            [YOLO_ID_TO_DEMO_ID.get(int(cls_id), -1) for cls_id in yolo_classes],
            dtype=np.float32,
        )

        valid = demo_classes > 0

        if not np.any(valid):
            return np.empty((0, 6), dtype=np.float32)

        prediction = np.column_stack(
            (
                boxes[valid],
                scores[valid],
                demo_classes[valid],
            )
        ).astype(np.float32)

        return prediction