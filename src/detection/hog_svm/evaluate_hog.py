import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from tqdm import tqdm

from src.detection.hog_svm.detector import HogSvmDetector
from src.evaluation.eval_metrics import compute_metrics
from src.utils.depth_estimator import DepthEstimator

def parse_kitti_label(label_path):
    car_boxes = []
    z_depths = []
    if not Path(label_path).exists():
        return car_boxes, z_depths
    
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] == 'Car':
                xmin, ymin, xmax, ymax = map(float, data[4:8])
                z_depth = float(data[13])
                car_boxes.append([int(xmin), int(ymin), int(xmax), int(ymax)])
                z_depths.append((1, z_depth))
    return car_boxes, z_depths

def evaluate_hog_model(model_path=None):
    if model_path is None:
        model_path = PROJECT_ROOT / "checkpoints" / "hog_svm" / "Config_B_Conservative.pkl"
        
    print(f"\n[HOG Eval] Loading model from {model_path}...")
    detector = HogSvmDetector(model_path=str(model_path))
    
    # Đồng bộ danh sách ảnh Validation
    val_ids_file = PROJECT_ROOT / "data" / "kitti" / "global_splits" / "val_ids.txt"
    if not val_ids_file.exists():
        raise FileNotFoundError("Không tìm thấy file val_ids.txt. Hãy đảm bảo YOLO prepare_data đã chạy.")

    with open(val_ids_file, "r") as f:
        val_ids = [line.strip() for line in f.readlines() if line.strip()]
        
    img_dir = PROJECT_ROOT / "data" / "kitti" / "training" / "image_2"
    val_subset = [str(img_dir / f"{stem}.png") for stem in val_ids]
    
    print(f"[HOG Eval] Evaluating on {len(val_subset)} validation images (Đồng bộ toàn hệ thống)...")

    de = DepthEstimator(camera_height=1.65)
    all_preds, all_gts, all_gt_depths = [], [], []
    total_time = 0.0
    
    for img_path in tqdm(val_subset, desc="HOG Evaluation"):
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
    
    metrics["latency_ms"] = (total_time / len(val_subset)) * 1000
    metrics["fps"] = len(val_subset) / total_time if total_time > 0 else 0
    
    return metrics

if __name__ == "__main__":
    metrics = evaluate_hog_model()
    print("\n--- HOG-SVM Metrics ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")