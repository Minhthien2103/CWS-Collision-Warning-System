import numpy as np
from abc import ABC, abstractmethod

class BaseDetector(ABC):
    @abstractmethod
    def load_model(self):
        """Load model weights"""
        pass

    @abstractmethod
    def preprocess(self, image):
        """Prepare input image"""
        pass

    @abstractmethod
    def inference(self, preprocessed_input):
        """Run the actual model prediction"""
        pass

    @abstractmethod
    def postprocess(self, raw_output) -> np.ndarray:
        """Return [N,6] = [x1, y1, x2, y2, score, label]"""
        pass

    def detect(self, image) -> np.ndarray:
        inp = self.preprocess(image)
        raw = self.inference(inp)
        return self.postprocess(raw)