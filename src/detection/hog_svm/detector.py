import os
import cv2
import numpy as np
import joblib
from skimage.feature import hog

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from base_detector import BaseDetector


# ── Cấu hình Camera (KITTI — calib_cam_to_cam.txt, image_02 rectified) ──
CAMERA_PARAMS = {
    'f'    : 721.54,  # Tiêu cự (pixel)
    'c_x'  : 609.56,  # Tâm quang học ngang (pixel)
    'c_y'  : 172.85,  # Tâm quang học dọc (pixel)
    'H_cam': 1.65,    # Chiều cao camera so với mặt đường (mét)
}

# ── Cấu hình HOG ──
HOG_CFG = {
    'orientations'    : 9,
    'pixels_per_cell' : (8, 8),
    'cells_per_block' : (2, 2),
    'block_norm'      : 'L2-Hys',
    'resize'          : (128, 64),
}

# ── Cấu hình Sliding Window + NMS ──
DETECT_CFG = {
    'window_w'  : 128,
    'window_h'  : 64,
    'step_size' : 16,
    'scales'    : [1.0, 0.75, 0.5],
    'conf_thr'  : 0.82,
    'nms_thr'   : 0.20,
}

# ── Cấu hình FCW ──
FCW_CFG = {
    'lane_width_m' : 1.8,
    'ttc_warn_s'   : 2.5,
    'dist_warn_m'  : 3.0,
    'ema_alpha'    : 0.3,
    'dt'           : 0.1,
}


class HogSvmDetector(BaseDetector):
    """
    Detector HOG + LinearSVM ke thua BaseDetector.

    Pipeline:
        preprocess -> inference (Sliding Window + HOG + SVM + NMS)
                   -> postprocess -> np.ndarray [N, 6]

    Output chuan: np.ndarray shape [N, 6] = [x1, y1, x2, y2, score, label]
        label = 0 (Car)

    Ngoai ra cung cap ham detect_fcw() tra ve ket qua FCW day du
    (khoang cach Z, TTC, canh bao va cham).
    """

    def __init__(self, model_path: str):
        """
        Args:
            model_path: Duong dan toi file model SVM (.pkl)
                        VD: 'kitti_data/svm_car_detector.pkl'
        """
        self.model_path = model_path
        self.model = None
        self._Z_prev = None
        self.load_model()

    # ── 1. Load model ──
    def load_model(self):
        assert os.path.exists(self.model_path), \
            f"[HogSvmDetector] Khong tim thay model: {self.model_path}"
        self.model = joblib.load(self.model_path)
        print(f"[HogSvmDetector] Da tai model tu: {self.model_path}")

    # ── 2. Preprocess ──
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        assert image is not None and image.ndim == 3, \
            "[HogSvmDetector] Anh dau vao khong hop le!"
        return image

    # ── 3. Inference — Sliding Window + HOG + SVM + NMS ──
    def inference(self, preprocessed_input: np.ndarray) -> list:
        """
        Returns: list of (xmin, ymin, xmax, ymax, conf)
        Luu y: ymax = v_bottom = diem banh xe cham dat (dung cho IPM)
        """
        img = preprocessed_input
        hf, wf = img.shape[:2]
        WW, WH = DETECT_CFG['window_w'], DETECT_CFG['window_h']
        boxes_raw, confs_raw = [], []

        for scale in DETECT_CFG['scales']:
            scaled = cv2.resize(img, (int(wf * scale), int(hf * scale)))
            hs, ws = scaled.shape[:2]
            ry0 = int(hs * 0.38)
            ry1 = hs - WH
            if ry1 <= ry0:
                continue
            for y in range(ry0, ry1, DETECT_CFG['step_size']):
                for x in range(0, ws - WW, DETECT_CFG['step_size']):
                    win  = scaled[y:y + WH, x:x + WW]
                    feat = self._extract_hog(win).reshape(1, -1)
                    conf = self._sigmoid(self.model.decision_function(feat)[0])
                    if conf > DETECT_CFG['conf_thr']:
                        ox = int(x / scale)
                        oy = int(y / scale)
                        ow = int(WW / scale)
                        oh = int(WH / scale)
                        if self._is_valid_box(ox, oy, ow, oh, hf, wf):
                            boxes_raw.append([ox, oy, ow, oh])
                            confs_raw.append(float(conf))

        results = []
        if boxes_raw:
            idxs = cv2.dnn.NMSBoxes(
                boxes_raw, confs_raw,
                DETECT_CFG['conf_thr'],
                DETECT_CFG['nms_thr']
            )
            if len(idxs) > 0:
                for i in idxs.flatten():
                    bx, by, bw, bh = boxes_raw[i]
                    results.append((bx, by, bx + bw, by + bh, confs_raw[i]))

        return results

    # ── 4. Postprocess → [N, 6] chuan BaseDetector ──
    def postprocess(self, raw_output) -> np.ndarray:
        """
        Chuyen list (x1,y1,x2,y2,conf) -> np.ndarray [N, 6]
        Format: [x1, y1, x2, y2, score, label]  — label 0 = Car
        """
        if not raw_output:
            return np.zeros((0, 6), dtype=np.float32)
        out = []
        for (x1, y1, x2, y2, conf) in raw_output:
            out.append([x1, y1, x2, y2, conf, 0])
        return np.array(out, dtype=np.float32)

    # ── 5. detect_fcw() — Pipeline FCW day du ──
    def detect_fcw(self, image: np.ndarray, reset_state: bool = False) -> dict:
        """
        Pipeline FCW day du: detect -> IPM (Z, X) -> loc lan -> EMA -> TTC -> canh bao.

        Args:
            image      : anh BGR (np.ndarray)
            reset_state: True de reset EMA (bat dau video moi)

        Returns dict:
            {
              'boxes'   : [(xmin, ymin, xmax, ymax, conf), ...],
              'Z'       : float,   # Khoang cach EMA da loc (met)
              'warning' : bool,    # True neu nguy hiem
              'TTC'     : float,   # Thoi gian va cham (giay), None neu chua du data
              'in_lane' : list,    # Xe trong lan kem Z, X
            }
        """
        if reset_state:
            self._Z_prev = None

        f   = CAMERA_PARAMS['f']
        c_x = CAMERA_PARAMS['c_x']
        c_y = CAMERA_PARAMS['c_y']
        H_cam = CAMERA_PARAMS['H_cam']

        img = self.preprocess(image)
        raw_boxes = self.inference(img)

        # Pixel -> 3D (IPM)
        detections_3d = []
        for (xmin, ymin, xmax, ymax, conf) in raw_boxes:
            Z = self._calculate_Z(ymax, f, H_cam, c_y)
            if Z is None:
                continue
            X = self._calculate_X((xmin + xmax) / 2.0, Z, f, c_x)
            detections_3d.append({'box': (xmin, ymin, xmax, ymax, conf), 'Z': Z, 'X': X})

        # Loc xe khac lan (|X| > 1.8m)
        in_lane = [d for d in detections_3d
                   if abs(d['X']) <= FCW_CFG['lane_width_m']]

        # EMA + TTC + Canh bao
        Z_show, ttc, warning = 0.0, None, False

        if in_lane:
            best_Z       = min(in_lane, key=lambda d: d['Z'])['Z']
            Z_filtered   = self._ema_filter(best_Z, self._Z_prev)
            ttc          = self._calculate_ttc(Z_filtered, self._Z_prev)
            self._Z_prev = Z_filtered
            Z_show       = round(Z_filtered, 2)
            warning = (
                (ttc is not None and ttc < FCW_CFG['ttc_warn_s'] and Z_show < 20.0)
                or (Z_show < FCW_CFG['dist_warn_m'])
            )
        elif detections_3d:
            Z_show = min(detections_3d, key=lambda d: d['Z'])['Z']
            self._Z_prev = None
        else:
            self._Z_prev = None

        return {
            'boxes'  : raw_boxes,
            'Z'      : Z_show,
            'warning': warning,
            'TTC'    : ttc,
            'in_lane': in_lane,
        }

    # ── Private helpers ──
    def _extract_hog(self, img_bgr: np.ndarray) -> np.ndarray:
        patch = cv2.resize(img_bgr, HOG_CFG['resize'])
        return hog(
            patch,
            orientations    = HOG_CFG['orientations'],
            pixels_per_cell = HOG_CFG['pixels_per_cell'],
            cells_per_block = HOG_CFG['cells_per_block'],
            block_norm      = HOG_CFG['block_norm'],
            channel_axis    = -1,
        )

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _is_valid_box(x, y, w, h, img_h, img_w) -> bool:
        ar = w / max(h, 1)
        return (1.1 < ar < 4.5) and (w * h > 1200) and (y > img_h * 0.30)

    @staticmethod
    def _calculate_Z(v_bottom: float, f: float, H_cam: float, c_y: float):
        if (v_bottom - c_y) <= 0:
            return None
        return round((f * H_cam) / (v_bottom - c_y), 2)

    @staticmethod
    def _calculate_X(u_center: float, Z: float, f: float, c_x: float) -> float:
        return round((u_center - c_x) * Z / f, 2)

    @staticmethod
    def _ema_filter(Z_new: float, Z_prev, alpha: float = FCW_CFG['ema_alpha']) -> float:
        if Z_prev is None:
            return Z_new
        return alpha * Z_new + (1 - alpha) * Z_prev

    @staticmethod
    def _calculate_ttc(Z_current: float, Z_prev, dt: float = FCW_CFG['dt']):
        if Z_prev is None:
            return None
        V_rel = (Z_prev - Z_current) / dt
        if V_rel <= 0:
            return None
        return round(Z_current / max(V_rel, 1e-6), 2)
