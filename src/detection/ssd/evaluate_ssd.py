import sys
import time
import json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.ssd.detector import SSDDetector
from src.evaluation.eval_metrics import compute_metrics
from src.utils.depth_estimator import DepthEstimator
from src.detection.ssd.config import CLASSES, CHECKPOINT_DIR

# Bỏ qua ID 0 (Background)
CLASS_NAMES = {idx: name for idx, name in enumerate(CLASSES) if idx > 0}
NUM_EVAL_CLASSES = len(CLASS_NAMES)

def parse_kitti_label(label_path):
    boxes, depths = [], []
    if not Path(label_path).exists(): return boxes, depths
    class_name_to_id = {v: k for k, v in CLASS_NAMES.items()}
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            cls_name = parts[0]
            if cls_name in class_name_to_id:
                x1, y1, x2, y2 = map(float, parts[4:8])
                boxes.append([x1, y1, x2, y2])
                depths.append((class_name_to_id[cls_name], float(parts[13])))
    return boxes, depths

def evaluate_ssd():
    print("\n[SSD Eval] Bắt đầu đánh giá đồng bộ...")
    val_ids_file = PROJECT_ROOT / "data" / "kitti" / "global_splits" / "val_ids.txt"
    with open(val_ids_file, "r") as f:
        val_ids = [line.strip() for line in f.readlines() if line.strip()]

    detector = SSDDetector() 
    
    # ---------------------------------------------------------
    # CHỈNH NGƯỠNG CONFIDENCE CHO SSD TẠI ĐÂY
    # ---------------------------------------------------------
    CONF_THRESH = 0.3  # Anh đổi số này thành 0.5 nếu muốn
    
    if hasattr(detector, 'confidence_threshold'):
        detector.confidence_threshold = CONF_THRESH 
    
    de = DepthEstimator(camera_height=1.65)
    de.set_frame_size(375, 1242, horizon_ratio=0.45, fy_ratio=0.32, fx_ratio=0.16)
    
    all_preds, all_gts, all_gt_depths = [], [], []
    total_time = 0.0
    img_dir = PROJECT_ROOT / "data" / "kitti" / "training" / "image_2"
    lbl_dir = PROJECT_ROOT / "data" / "kitti" / "training" / "label_2"

    for stem in tqdm(val_ids, desc="Evaluating SSD"):
        img = cv2.imread(str(img_dir / f"{stem}.png"))
        if img is None: continue

        gt_boxes, gt_depths = parse_kitti_label(str(lbl_dir / f"{stem}.txt"))
        all_gts.append({
            'boxes': np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.empty((0, 4)),
            'classes': np.array([d[0] for d in gt_depths], dtype=int) if gt_depths else np.empty((0,), dtype=int)
        })
        all_gt_depths.append(gt_depths)

        start_time = time.perf_counter()
        preds_raw = detector.detect(img)
        total_time += (time.perf_counter() - start_time)

        if len(preds_raw) > 0:
            # Lọc theo ngưỡng
            valid_mask = preds_raw[:, 4] >= CONF_THRESH
            all_preds.append({
                'boxes': preds_raw[valid_mask, :4],
                'scores': preds_raw[valid_mask, 4],
                'classes': preds_raw[valid_mask, 5].astype(int)
            })
        else:
            all_preds.append({'boxes': np.empty((0, 4), dtype=np.float32), 'scores': np.empty((0,), dtype=np.float32), 'classes': np.empty((0,), dtype=int)})

    metrics = compute_metrics(
        all_preds=all_preds, all_gts=all_gts, num_classes=NUM_EVAL_CLASSES,
        class_names=CLASS_NAMES, iou_thresh=0.5, depth_estimator=de, gt_depths=all_gt_depths
    )
    metrics["latency_ms"] = (total_time / len(val_ids)) * 1000
    metrics["fps"] = len(val_ids) / total_time if total_time > 0 else 0

    print("\n" + "=" * 55)
    print("  SSD — KẾT QUẢ ĐÁNH GIÁ (TẬP CHUNG)")
    print("=" * 55)
    print(f"  mAP  (conf={CONF_THRESH}) : {metrics['mAP']:.4f}")
    print(f"  mIoU         : {metrics['mIoU']:.4f}")
    print(f"  Distance MAE : {metrics['distance_mae']:.2f} m")
    print(f"  Latency      : {metrics['latency_ms']:.2f} ms ({metrics['fps']:.1f} FPS)")
    
    with open(Path(CHECKPOINT_DIR) / "ssd_eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__": evaluate_ssd()