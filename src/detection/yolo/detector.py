import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.base_detector import BaseDetector

class YOLODetector(BaseDetector):
    def __init__(self, model_path=None, confidence_threshold=0.5):
        if model_path is None:
            self.model_path = str(PROJECT_ROOT / "checkpoints" / "yolo" / "bestv1.pt")
        else:
            self.model_path = model_path
            
        self.confidence_threshold = confidence_threshold
        self.load_model()
        self.device = self.model.device.type

    def load_model(self):
        print(f"[YOLO] Đang tải mô hình từ: {self.model_path}...")
        self.model = YOLO(self.model_path)
        print("[YOLO] Tải thành công!")

    def preprocess(self, image: np.ndarray | Image.Image):
        return image

    def inference(self, preprocessed_input):
        return self.model.predict(source=preprocessed_input, conf=self.confidence_threshold, verbose=False)[0]

    def postprocess(self, raw_output) -> np.ndarray:
        boxes_data = raw_output.boxes
        if len(boxes_data) == 0:
            return np.empty((0, 6), dtype=np.float32)

        boxes = boxes_data.xyxy.cpu().numpy()   # [N, 4]
        scores = boxes_data.conf.cpu().numpy()  # [N]
        classes = boxes_data.cls.cpu().numpy()  # [N]

        valid_idx = classes > 0
        boxes = boxes[valid_idx]
        scores = scores[valid_idx]
        classes = classes[valid_idx]

        if len(boxes) > 0:
            prediction = np.column_stack((boxes, scores, classes)).astype(np.float32)
        else:
            prediction = np.empty((0, 6), dtype=np.float32)

        return prediction