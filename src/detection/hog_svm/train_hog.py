import os
import sys
import glob
import random
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import joblib
from sklearn.svm import LinearSVC
from tqdm import tqdm

# ── Import môi trường hệ thống ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.hog_svm.detector import HogSvmDetector, _extract_hog, DETECT_CFG
from src.evaluation.eval_metrics import compute_metrics
from src.utils.depth_estimator import DepthEstimator

# IMPORT HÀM VẼ CỦA YOLO (Tách riêng từng ảnh mAP, mIoU, Latency...)
from src.detection.yolo.plot_yolo_results import plot_all_yolo

# ── Cấu hình Grid Search ──
HOG_GRID_CONFIGS = [
    {'name': 'Config_A_Baseline',      'C': 1.0,  'class_weight': None,       'desc': 'Baseline (C=1.0)'},
    {'name': 'Config_B_Conservative',  'C': 0.1,  'class_weight': None,       'desc': 'Ít FP, Precision cao (C=0.1)'},
    {'name': 'Config_C_Aggressive',    'C': 10.0, 'class_weight': 'balanced', 'desc': 'Bắt nhiều xe, Recall cao (C=10)'},
]

DATA_DIR = PROJECT_ROOT / "data" / "kitti" / "training"
VAL_MAX_IMAGES = 150  # Giới hạn số ảnh Val để chạy nhanh

def parse_kitti_label(label_path):
    car_boxes = []
    z_depths = []
    if not os.path.exists(label_path):
        return car_boxes, z_depths
    
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] == 'Car':
                xmin, ymin, xmax, ymax = map(float, data[4:8])
                z_depth = float(data[13])
                car_boxes.append([int(xmin), int(ymin), int(xmax), int(ymax)])
                z_depths.append((1, z_depth)) # 1 là ID của Car
    return car_boxes, z_depths

def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0: return 0.0
    aA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    aB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (aA + aB - inter)

def prepare_hog_data(train_files):
    print("\n[1/3] Trích xuất đặc trưng HOG từ tập Train...")
    hog_features, labels = [], []
    
    random.shuffle(train_files)
    sample_files = train_files[:1000] # Lấy 1000 ảnh để train
    
    for img_path in tqdm(sample_files, desc="Extracting HOG"):
        image = cv2.imread(img_path)
        if image is None: continue
        label_path = str(img_path).replace('image_2', 'label_2').replace('.png', '.txt')
        
        car_boxes, _ = parse_kitti_label(label_path)
        h, w = image.shape[:2]

        # Positive
        for box in car_boxes:
            xmin, ymin, xmax, ymax = box
            crop = image[ymin:ymax, xmin:xmax]
            if crop.shape[0] < 16 or crop.shape[1] < 16: continue
            hog_features.append(_extract_hog(crop))
            labels.append(1)

        # Negative
        neg_count = 0
        win_w, win_h = DETECT_CFG['window_w'], DETECT_CFG['window_h']
        for _ in range(20):
            if neg_count >= 3: break
            rx = random.randint(0, max(0, w - win_w))
            ry = random.randint(0, max(0, h - win_h))
            cand = [rx, ry, rx + win_w, ry + win_h]
            if any(compute_iou(cand, b) > 0.3 for b in car_boxes): continue
            
            crop = image[ry:ry + win_h, rx:rx + win_w]
            if crop.shape[0] != win_h or crop.shape[1] != win_w: continue
            hog_features.append(_extract_hog(crop))
            labels.append(0)
            neg_count += 1

    return np.array(hog_features), np.array(labels)

def evaluate_hog(model_path, val_files):
    detector = HogSvmDetector(model_path=model_path)
    de = DepthEstimator(camera_height=1.65)
    
    all_preds, all_gts, all_gt_depths = [], [], []
    val_subset = val_files[:VAL_MAX_IMAGES]
    total_time = 0.0
    
    for img_path in tqdm(val_subset, desc=f"Eval {Path(model_path).stem}"):
        img = cv2.imread(img_path)
        if img is None: continue
        
        label_path = str(img_path).replace('image_2', 'label_2').replace('.png', '.txt')
        gt_boxes, gt_depths = parse_kitti_label(label_path)
        gts_dict = {
            'boxes': np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.empty((0, 4)),
            'classes': np.ones(len(gt_boxes), dtype=int) 
        }
        
        start_time = time.perf_counter()
        preds_raw = detector.detect(img)
        total_time += (time.perf_counter() - start_time)
        
        if len(preds_raw) > 0:
            pred_dict = {
                'boxes': preds_raw[:, :4],
                'scores': preds_raw[:, 4],
                'classes': np.ones(len(preds_raw), dtype=int) 
            }
        else:
            pred_dict = {
                'boxes': np.empty((0, 4), dtype=np.float32),
                'scores': np.empty((0,), dtype=np.float32),
                'classes': np.empty((0,), dtype=int)
            }
            
        all_preds.append(pred_dict)
        all_gts.append(gts_dict)
        
        h, w = img.shape[:2]
        de.set_frame_size(h, w, horizon_ratio=0.45, fy_ratio=0.32, fx_ratio=0.16)
        all_gt_depths.append(gt_depths)

    metrics = compute_metrics(
        all_preds=all_preds,
        all_gts=all_gts,
        num_classes=2, 
        class_names={1: "Car"},
        iou_thresh=0.5,
        depth_estimator=de,
        gt_depths=all_gt_depths
    )
    
    # Bổ sung Latency để vẽ được biểu đồ Overall Score của YOLO
    metrics["latency_ms"] = (total_time / len(val_subset)) * 1000
    metrics["fps"] = len(val_subset) / total_time if total_time > 0 else 0
    
    return metrics

def main():
    print("\n" + "="*60)
    print("  HOG-SVM GRID SEARCH TRAINING")
    print("="*60)
    
    all_imgs = sorted(glob.glob(str(DATA_DIR / "image_2" / "*.png")))
    random.seed(42)
    shuffled = all_imgs[:]
    random.shuffle(shuffled)
    n_train = int(len(shuffled) * 0.8)
    train_files = shuffled[:n_train]
    val_files = shuffled[n_train:]
    
    X_train, y_train = prepare_hog_data(train_files)
    
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = PROJECT_ROOT / "experiments" / "detection" / f"hog_grid_search_{ts}"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    metric_results = {}
    
    print("\n[2/3] Bắt đầu Grid Search...")
    
    checkpoints_dir = PROJECT_ROOT / "checkpoints" / "hog_svm"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    
    for cfg in HOG_GRID_CONFIGS:
        print(f"\n▶ Đang huấn luyện: {cfg['name']} - {cfg['desc']}")
        svm_model = LinearSVC(C=cfg['C'], class_weight=cfg['class_weight'], max_iter=10000, dual=False)
        svm_model.fit(X_train, y_train)
        
        model_path = results_dir / f"{cfg['name']}.pkl"
        joblib.dump(svm_model, str(model_path))
        
        # Lưu thêm một bản vào thư mục checkpoints chung của team
        shutil.copy2(model_path, checkpoints_dir / f"{cfg['name']}.pkl")
        
        metrics = evaluate_hog(str(model_path), val_files)
        metric_results[cfg['name']] = metrics
        
        print(f"   mAP: {metrics['mAP']:.4f} | mIoU: {metrics['mIoU']:.4f} | Dist: {metrics['distance_mae']:.2f}m | Latency: {metrics['latency_ms']:.2f}ms")

    # Chọn cấu hình tốt nhất dựa trên mAP
    best_cfg = max(metric_results, key=lambda k: metric_results[k]['mAP'])
    best_model_path = results_dir / f"{best_cfg}.pkl"
    canonical_path = PROJECT_ROOT / "data" / "kitti" / "svm_car_detector.pkl"
    
    import shutil
    shutil.copy2(best_model_path, canonical_path)
    
    # --- LƯU THÔNG TIN BEST CONFIG ĐỂ TEAM THEO DÕI ---
    info_path = PROJECT_ROOT / "data" / "kitti" / "svm_car_detector_info.txt"
    best_metrics = metric_results[best_cfg]
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"=== HOG-SVM BEST MODEL INFO ===\n")
        f.write(f"Thời gian huấn luyện: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Config tốt nhất     : {best_cfg}\n")
        f.write(f"mAP đạt được        : {best_metrics['mAP']:.4f}\n")
        f.write(f"mIoU đạt được       : {best_metrics['mIoU']:.4f}\n")
        f.write(f"Latency             : {best_metrics['latency_ms']:.2f} ms\n")
        f.write(f"File trọng số       : {canonical_path.name}\n")

    print(f"\n[★] Config tốt nhất: {best_cfg}")
    print(f"[✓] Đã lưu model tốt nhất đè vào: {canonical_path}")
    print(f"[✓] Đã lưu thông tin log tại    : {info_path}")

    # 5. VẼ BIỂU ĐỒ (Dùng plotter của YOLO)
    print("\n[3/3] Tạo biểu đồ so sánh...")
    plot_dir = results_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    
    with open(results_dir / "metric_results.json", "w") as f:
        json.dump(metric_results, f, indent=2)

    # Gọi hàm vẽ YOLO
    plot_all_yolo(metric_results, str(plot_dir))
    
    print(f"[✓] Biểu đồ style đã lưu tại: {plot_dir}")
    print("="*60)

if __name__ == "__main__":
    main()