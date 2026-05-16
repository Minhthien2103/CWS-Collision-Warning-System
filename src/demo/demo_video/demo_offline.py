import sys
import os
import cv2
import inspect
import importlib
import numpy as np
import time
from PIL import Image

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)

from src.utils.sort import Sort
from src.utils.depth_estimator import DepthEstimator
# DÙNG KINEMATICS V2 VÀ EGO MOTION CHO FILE NÀY
from src.utils.kinematics_2 import TTCCalculator
from src.utils.ego_motion import EgoMotionEstimator
from src.config import BASE_PATH

# ============================================================
# Camera / demo configuration
# ============================================================

CAMERA_HEIGHT = 1.65

HORIZON_RATIO = 0.45
FY_RATIO = 0.32
FX_RATIO = 0.16

SAFE_ZONE_LANE_WIDTH = 3.0
SAFE_ZONE_Z_NEAR = 1.0
SAFE_ZONE_Z_FAR = 12.0

FRAME_SKIP = 1

SHOW_TTC_MODE_TEXT = False
TTC_MODE_TEXT = "TTC Mode: Ego-Motion (Optical Flow)"

# ============================================================
# Model / class configuration
# ============================================================

SUPPORTED_MODELS = {
    "yolo",
    "centernet",
    "frcnn",
    "ssd",
    "hog_svm",
}

MODELS_RETURN_512_COORDS = {
    "centernet",
}

MODEL_CLASS_ID_OFFSET = {
    "yolo": 0,
    "centernet": 1,
    "frcnn": 0,
    "ssd": 0,
    "hog_svm": 0,
}

CLASS_NAMES = {
    1: "Car",
    2: "Van",
    3: "Truck",
    4: "Pedestrian",
    5: "Cyclist",
}

# ============================================================
# Display helpers (Giữ nguyên độ mượt của file anh)
# ============================================================

def get_display_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        root.destroy()
    except Exception:
        screen_w, screen_h = 1920, 1080

    max_w = int(screen_w * 0.90)
    max_h = int(screen_h * 0.88)
    disp_w = min(max_w, int(max_h * 16 / 9))
    disp_h = int(disp_w * 9 / 16)
    return disp_w, disp_h

def compute_safe_zone_contour(frame_shape, depth_est, lane_width=SAFE_ZONE_LANE_WIDTH, z_near=SAFE_ZONE_Z_NEAR, z_far=SAFE_ZONE_Z_FAR):
    h, w = frame_shape[:2]
    fy, cy, fx, cx = depth_est.fy, depth_est.cy, depth_est.fx, depth_est.cx
    cam_h = depth_est.camera_height
    half_lane = lane_width / 2.0

    def project(z_value):
        v = cy + (cam_h * fy) / z_value
        u_left = cx - (fx * half_lane) / z_value
        u_right = cx + (fx * half_lane) / z_value
        v = int(np.clip(v, 0, h))
        u_left = int(np.clip(u_left, 0, w))
        u_right = int(np.clip(u_right, 0, w))
        return v, u_left, u_right

    y_near, x_left_near, x_right_near = project(z_near)
    y_far, x_left_far, x_right_far = project(z_far)
    y_near = h

    contour = np.array([
        [x_left_near, y_near],
        [x_right_near, y_near],
        [x_right_far, y_far],
        [x_left_far, y_far],
    ], np.int32)
    return contour.reshape((-1, 1, 2))

def draw_safe_zone(img, contour):
    overlay = img.copy()
    cv2.fillPoly(overlay, [contour], (0, 100, 0))
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    cv2.polylines(img, [contour], isClosed=True, color=(0, 255, 0), thickness=2)

def box_in_zone(x1, y1, x2, y2, contour):
    bottom_center = (int((x1 + x2) / 2), int(y2))
    return cv2.pointPolygonTest(contour, (float(bottom_center[0]), float(bottom_center[1])), False) >= 0

def draw_label(img, text, x, y, bg_color, font_scale=0.6, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    y_top = max(0, y - text_h - baseline - pad * 2)
    cv2.rectangle(img, (x - pad, y_top), (x + text_w + pad * 2, y + pad), bg_color, -1)
    cv2.rectangle(img, (x - pad, y_top), (x + text_w + pad * 2, y + pad), (255, 255, 255), 1)
    cv2.putText(img, text, (x, y - baseline - pad), font, font_scale, (255, 255, 255), thickness)

def draw_status_text(display_frame, disp_w, fps_value, ego_speed=0.0):
    cv2.putText(display_frame, f"FPS: {fps_value:.1f}", (disp_w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    # Hiển thị thêm tốc độ xe Ego
    # speed_kmh = ego_speed * 3.6
    # cv2.putText(display_frame, f"Ego Speed: {speed_kmh:.0f} km/h", (disp_w - 300, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    
    if SHOW_TTC_MODE_TEXT:
        cv2.putText(display_frame, TTC_MODE_TEXT, (disp_w - 530, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

# ============================================================
# Detector factory
# ============================================================

def _instantiate_detector(detector_cls, model_path=None, imgsz=None, device=None, confidence_threshold=None):
    kwargs = {}
    try:
        sig = inspect.signature(detector_cls.__init__)
        params = sig.parameters
        if model_path is not None and "model_path" in params:
            kwargs["model_path"] = model_path
        if imgsz is not None and "imgsz" in params:
            kwargs["imgsz"] = imgsz
        if device is not None and "device" in params:
            kwargs["device"] = device
        if confidence_threshold is not None and "confidence_threshold" in params:
            kwargs["confidence_threshold"] = confidence_threshold
        detector = detector_cls(**kwargs)
        # FIX: Nếu constructor không nhận confidence_threshold (vd. CenterNet)
        # vẫn phải set sau khi construct để override SCORE_THRESH từ config
        if confidence_threshold is not None and "confidence_threshold" not in params:
            detector.confidence_threshold = confidence_threshold
        return detector
    except TypeError:
        return detector_cls()

def _import_detector(module_path, class_candidates):
    module = importlib.import_module(module_path)
    for cls_name in class_candidates:
        if hasattr(module, cls_name):
            return getattr(module, cls_name)
    raise ImportError(f"Detector class not found in {module_path}. Tried: {class_candidates}")

def get_detector(model_name, model_path=None, imgsz=None, device=None, confidence_threshold=None):
    model_key = model_name.lower()
    if model_key == "yolo":
        detector_cls = _import_detector("src.detection.yolo.detector", ["YOLODetector", "YoloDetector"])
    elif model_key == "centernet":
        detector_cls = _import_detector("src.detection.centernet.detector", ["CenterNetDetector", "CenternetDetector"])
    elif model_key == "frcnn":
        detector_cls = _import_detector("src.detection.frcnn.detector", ["FRCNNDetector", "FasterRCNNDetector", "FasterRcnnDetector"])
    elif model_key == "ssd":
        detector_cls = _import_detector("src.detection.ssd.detector", ["SSDDetector", "SsdDetector"])
    elif model_key == "hog_svm":
        detector_cls = _import_detector("src.detection.hog_svm.detector", ["HogSvmDetector", "HOGSVMDetector", "HogSVMDetector"])
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return _instantiate_detector(detector_cls, model_path=model_path, imgsz=imgsz, device=device, confidence_threshold=confidence_threshold)

# ============================================================
# Detection normalization
# ============================================================

def scale_detections(detections, frame_shape, detector_input_size=512):
    if detections is None or len(detections) == 0:
        return np.empty((0, 6), dtype=np.float32)
    frame_h, frame_w = frame_shape[:2]
    detections = np.asarray(detections, dtype=np.float32).copy()
    detections[:, 0] = np.maximum(detections[:, 0] * frame_w / detector_input_size, 0)
    detections[:, 1] = np.maximum(detections[:, 1] * frame_h / detector_input_size, 0)
    detections[:, 2] = np.minimum(detections[:, 2] * frame_w / detector_input_size, frame_w - 1)
    detections[:, 3] = np.minimum(detections[:, 3] * frame_h / detector_input_size, frame_h - 1)
    return detections

def normalize_detections_for_demo(model_name, detections, frame_shape):
    if detections is None or len(detections) == 0:
        return np.empty((0, 6), dtype=np.float32)

    detections = np.asarray(detections, dtype=np.float32)
    if detections.ndim != 2 or detections.shape[1] < 6:
        raise ValueError(f"{model_name} detector output has invalid shape.")

    detections = detections[:, :6].copy()
    model_key = model_name.lower()

    offset = MODEL_CLASS_ID_OFFSET.get(model_key, 0)
    if offset:
        detections[:, 5] = detections[:, 5] + offset

    if model_key in MODELS_RETURN_512_COORDS:
        detections = scale_detections(detections, frame_shape, detector_input_size=512)

    frame_h, frame_w = frame_shape[:2]
    detections[:, 0] = np.clip(detections[:, 0], 0, frame_w - 1)
    detections[:, 1] = np.clip(detections[:, 1], 0, frame_h - 1)
    detections[:, 2] = np.clip(detections[:, 2], 0, frame_w - 1)
    detections[:, 3] = np.clip(detections[:, 3], 0, frame_h - 1)

    valid_box = (detections[:, 2] > detections[:, 0]) & (detections[:, 3] > detections[:, 1])
    valid_class = np.isin(detections[:, 5].astype(int), [1, 2, 3, 4, 5])

    return detections[valid_box & valid_class].astype(np.float32)

# ============================================================
# Main video demo
# ============================================================

def run_video(model_name, input_path, output_path=None, model_path=None, imgsz=None, device=None, confidence_threshold=None):
    model_name = model_name.lower()

    # FIX: Mặc định confidence_threshold=0.3 nếu không được truyền vào
    # (đồng bộ với demo_offline_2, tránh dùng SCORE_THRESH cao từ config)
    if confidence_threshold is None:
        confidence_threshold = 0.3

    detector = get_detector(model_name=model_name, model_path=model_path, imgsz=imgsz, device=device, confidence_threshold=confidence_threshold)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {frame_width}x{frame_height} @ {fps:.2f} FPS | frames={frame_count}")
    print(f"Model: {model_name} | device={getattr(detector, 'device', 'unknown')}")

    disp_w, disp_h = get_display_size()

    video_writer = None
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # Ghi video theo kích thước hiển thị để tránh lỗi lẻ pixel
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (disp_w, disp_h))

    effective_fps = max(1.0, fps / FRAME_SKIP)

    depth_estimator = DepthEstimator(camera_height=CAMERA_HEIGHT, alpha=0.50, max_depth_jump=6.0)
    depth_estimator.set_frame_size(frame_height, frame_width, horizon_ratio=HORIZON_RATIO, fy_ratio=FY_RATIO, fx_ratio=FX_RATIO)

    # KHỞI TẠO KINEMATICS V2 VÀ EGO MOTION
    ttc_calculator = TTCCalculator(assumed_ego_speed_kmh=40.0, fps=effective_fps)
    ego_motion_estimator = EgoMotionEstimator(depth_estimator, fps=effective_fps)
    
    tracker = Sort(max_age=FRAME_SKIP * 3, min_hits=1, iou_threshold=0.35)

    color_map = {
        "Danger": (0, 0, 255),
        "Warning": (0, 165, 255),
        "Safe": (0, 255, 0),
        "Unknown": (0, 200, 200),
        "Cross-Traffic": (255, 200, 0), # Thêm màu cho xe cắt ngang
    }

    frame_idx = 0
    processed_count = 0
    fps_times = []
    last_display_time = time.time()
    last_overlay = {}
    current_ego_speed_ms = 0.0

    run_video._prev_ids = set()
    last_zone_contour = compute_safe_zone_contour((frame_height, frame_width, 3), depth_estimator)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx % FRAME_SKIP != 0:
            current_time = time.time()
            fps_times.append(current_time - last_display_time)
            last_display_time = current_time
            if len(fps_times) > 30:
                fps_times.pop(0)
            actual_fps = 1.0 / (np.mean(fps_times) if fps_times else 0.033)

            display_frame = cv2.resize(frame, (disp_w, disp_h))
            sx = disp_w / frame_width
            sy = disp_h / frame_height

            for entry in last_overlay.values():
                bx1, by1, bx2, by2 = entry["box"]
                color = entry["color"]
                dx1, dy1 = int(bx1 * sx), int(by1 * sy)
                dx2, dy2 = int(bx2 * sx), int(by2 * sy)

                cv2.rectangle(display_frame, (dx1, dy1), (dx2, dy2), color, entry["box_thick"])
                draw_label(display_frame, entry["label"], dx1, dy1 - 5, color, font_scale=entry["fs"], thickness=1)

            tracker.update(np.empty((0, 6), dtype=np.float32))
            scaled_contour = (last_zone_contour.astype(float) * np.array([sx, sy])).astype(np.int32)

            draw_safe_zone(display_frame, scaled_contour)
            draw_status_text(display_frame, disp_w, actual_fps, ego_speed=current_ego_speed_ms)

            cv2.imshow("CWS - Advanced Demo", display_frame)
            if video_writer:
                video_writer.write(display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        processed_count += 1

        # CẬP NHẬT EGO SPEED TRƯỚC KHI TÍNH TTC
        last_bboxes = [entry['box'] for entry in last_overlay.values()]
        cross_ids = ttc_calculator.get_cross_traffic_ids() if hasattr(ttc_calculator, 'get_cross_traffic_ids') else set()
        
        # Mẹo: Anh có thể resize frame trước khi nhét vào EgoMotion để nó tính nhanh hơn nếu muốn.
        current_ego_speed_ms = ego_motion_estimator.update(frame, bboxes=last_bboxes, cross_traffic_ids=cross_ids)
        ttc_calculator.set_ego_speed(current_ego_speed_ms)

        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        prediction = detector.detect(img_pil)

        prediction = normalize_detections_for_demo(model_name=model_name, detections=prediction, frame_shape=frame.shape)

        tracked_objects = tracker.update(prediction)

        active_ids = set(int(obj[4]) for obj in tracked_objects) if len(tracked_objects) else set()
        for dropped_id in run_video._prev_ids - active_ids:
            depth_estimator.remove_object(dropped_id)
            ttc_calculator.remove_object(dropped_id)
        run_video._prev_ids = active_ids

        last_zone_contour = compute_safe_zone_contour(frame.shape, depth_estimator, lane_width=SAFE_ZONE_LANE_WIDTH, z_near=SAFE_ZONE_Z_NEAR, z_far=SAFE_ZONE_Z_FAR)
        draw_safe_zone(frame, last_zone_contour)
        last_overlay.clear()

        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id, obj_class = obj
            bbox = [x1, y1, x2, y2]
            cls_name = CLASS_NAMES.get(int(obj_class), "Unknown")

            depth = depth_estimator.estimate_depth(bbox, obj_class, obj_id=obj_id)
            in_zone = box_in_zone(x1, y1, x2, y2, last_zone_contour)
            
            # Kinematics_2 tính ttc cần truyền bbox vào
            ttc, alert_level = ttc_calculator.update_and_calculate(obj_id=obj_id, current_depth=depth, bbox=bbox)

            if in_zone:
                draw_color = color_map.get(alert_level, (0, 200, 200))
                ttc_str = f"{ttc:.1f}s" if np.isfinite(ttc) else "--"
                level_str = alert_level if alert_level != "Unknown" else "--"
                text = f"#{int(obj_id)} {cls_name} | D:{depth:.1f}m | TTC:{ttc_str} | {level_str}"
                box_thick, fs = 2, 0.6
            else:
                draw_color = (120, 120, 120)
                text = f"#{int(obj_id)} {cls_name} | D:{depth:.1f}m | OUT"
                box_thick, fs = 1, 0.45

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), draw_color, box_thick)
            draw_label(frame, text, int(x1), int(y1) - 5, draw_color, font_scale=fs, thickness=1)

            last_overlay[int(obj_id)] = {
                "box": (x1, y1, x2, y2),
                "color": draw_color,
                "label": text,
                "box_thick": box_thick,
                "fs": fs,
            }

        display_frame = cv2.resize(frame, (disp_w, disp_h))

        current_time = time.time()
        fps_times.append(current_time - last_display_time)
        last_display_time = current_time

        if len(fps_times) > 30:
            fps_times.pop(0)
        actual_fps = 1.0 / (np.mean(fps_times) if fps_times else 0.033)

        draw_status_text(display_frame, disp_w, actual_fps, ego_speed=current_ego_speed_ms)
        cv2.imshow("CWS - Advanced Demo", display_frame)

        if video_writer:
            video_writer.write(display_frame)

        if processed_count % 50 == 0:
            print(f"Processed {frame_idx}/{frame_count} frames")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if video_writer:
        video_writer.release()
    cv2.destroyAllWindows()

    if output_path:
        print(f"Saved output: {output_path}")

if __name__ == "__main__":
    test_vid = os.path.join(BASE_PATH, "demo", "test_videos", "vid_2.mp4")

    # Model: "yolo", "centernet", "frcnn", "ssd", "hog_svm":
    if os.path.exists(test_vid):
        run_video("centernet", test_vid)
    
    else:
        print(f'path {test_vid} is not exist')