import cv2
import numpy as np
import joblib
import os
from skimage.feature import hog
from PIL import Image

# ── Cấu hình siêu tham số ──
HOG_CFG = {
    'orientations'    : 9,
    'pixels_per_cell' : (8, 8),
    'cells_per_block' : (2, 2),
    'block_norm'      : 'L2-Hys',
    'resize'          : (128, 64),
}

DETECT_CFG = {
    'window_w'  : 128,
    'window_h'  : 64,
    'step_size' : 16,
    'scales'    : [1.0, 0.75, 0.5],
    'conf_thr'  : 0.82,
    'nms_thr'   : 0.20,
}

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def _extract_hog(img_bgr: np.ndarray) -> np.ndarray:
    patch = cv2.resize(img_bgr, HOG_CFG['resize'])
    return hog(patch, orientations=HOG_CFG['orientations'],
               pixels_per_cell=HOG_CFG['pixels_per_cell'],
               cells_per_block=HOG_CFG['cells_per_block'],
               block_norm=HOG_CFG['block_norm'], channel_axis=-1)

def _is_valid_box(x, y, w, h, img_h, img_w) -> bool:
    ar = w / max(h, 1)
    return (1.1 < ar < 4.5) and (w * h > 1200) and (y > img_h * 0.30)

class HogSvmDetector:
    def __init__(self, model_path=None):
        """Khởi tạo Động cơ Suy luận và nạp trọng số mô hình."""
        if model_path is None:
            # Đường dẫn mặc định trỏ đến thư mục data ở gốc dự án
            model_path = os.path.join('data', 'kitti', 'svm_car_detector.pkl')
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"[Lỗi] Không tìm thấy tệp trọng số tại: {model_path}")
            
        self.model = joblib.load(model_path)
        self.device = "cpu" # Tương thích với lệnh in thiết bị tại demo_images.py
        self.cfg = DETECT_CFG

    def detect(self, img_input) -> np.ndarray:
        """
        Giao diện API chuẩn: Nhận ảnh PIL/Numpy, xuất ma trận [N, 6].
        Định dạng đầu ra: [xmin, ymin, xmax, ymax, confidence, class_id]
        """
        # 1. Chuyển đổi không gian màu: PIL (RGB) sang OpenCV (BGR)
        if isinstance(img_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(img_input), cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_input

        hf, wf = img_bgr.shape[:2]
        WW, WH  = self.cfg['window_w'], self.cfg['window_h']
        boxes_raw, confs_raw = [], []

        # 2. Thuật toán Cửa sổ trượt (Sliding Window)
        for scale in self.cfg['scales']:
            scaled = cv2.resize(img_bgr, (int(wf * scale), int(hf * scale)))
            hs, ws = scaled.shape[:2]
            ry0, ry1 = int(hs * 0.38), hs - WH
            
            if ry1 <= ry0: continue
            for y in range(ry0, ry1, self.cfg['step_size']):
                for x in range(0, ws - WW, self.cfg['step_size']):
                    win  = scaled[y:y + WH, x:x + WW]
                    feat = _extract_hog(win).reshape(1, -1)
                    conf = _sigmoid(self.model.decision_function(feat)[0])
                    
                    if conf > self.cfg['conf_thr']:
                        ox, oy = int(x / scale), int(y / scale)
                        ow, oh = int(WW / scale), int(WH / scale)
                        if _is_valid_box(ox, oy, ow, oh, hf, wf):
                            boxes_raw.append([ox, oy, ow, oh])
                            confs_raw.append(float(conf))

        # 3. Kỹ thuật triệt tiêu cực đại cục bộ (NMS)
        results = []
        if boxes_raw:
            idxs = cv2.dnn.NMSBoxes(boxes_raw, confs_raw, self.cfg['conf_thr'], self.cfg['nms_thr'])
            if len(idxs) > 0:
                for i in idxs.flatten():
                    bx, by, bw, bh = boxes_raw[i]
                    results.append([bx, by, bx + bw, by + bh, confs_raw[i], 0.0]) # Class 0 cho Car

        # 4. Trả về định dạng Tensor tương thích SORT Tracker
        if not results:
            return np.empty((0, 6), dtype=np.float32)
        return np.array(results, dtype=np.float32)