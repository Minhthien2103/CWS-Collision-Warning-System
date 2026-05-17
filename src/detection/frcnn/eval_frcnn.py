import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.frcnn.train_frcnn import KITTIDataset, collate_fn, build_model, NUM_CLASSES, KITTI_CLASSES
from src.evaluation.eval_metrics import compute_metrics
from src.utils.depth_estimator import DepthEstimator

_BG_OFFSET = 1
CLASS_NAMES: dict = {idx: name for idx, name in enumerate(KITTI_CLASSES[_BG_OFFSET:])}
NUM_EVAL_CLASSES = len(CLASS_NAMES)

def parse_kitti_label(label_path):
    boxes, depths = [], []
    if not os.path.exists(label_path): return boxes, depths
    name_to_id = {v: k for k, v in CLASS_NAMES.items()}
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] in name_to_id:
                boxes.append([float(data[4]), float(data[5]), float(data[6]), float(data[7])])
                depths.append((name_to_id[data[0]], float(data[13])))
    return boxes, depths

@torch.no_grad()
def run_evaluation():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/kitti")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/frcnn/frcnn_best.pth")
    parser.add_argument("--iou_thresh", type=float, default=0.5)
    
    # ---------------------------------------------------------
    # CHỈNH NGƯỠNG CONFIDENCE CHO FASTER R-CNN TẠI ĐÂY
    # Anh đổi default=0.05 thành default=0.5 nếu muốn
    # ---------------------------------------------------------
    parser.add_argument("--score_thresh", type=float, default=0.3) 
    
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = build_model(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device)["model_state_dict"])
    model.to(args.device).eval()

    val_ids_file = Path(args.data_root) / "global_splits" / "val_ids.txt"
    with open(val_ids_file, "r") as f: val_ids = [line.strip() for line in f.readlines() if line.strip()]

    val_dataset = KITTIDataset(args.data_root, split="val")
    val_dataset.image_files = [f"{sid}.png" for sid in val_ids]
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    de = DepthEstimator(camera_height=1.65)
    de.set_frame_size(375, 1242, horizon_ratio=0.45, fy_ratio=0.32, fx_ratio=0.16)
    # Ép hệ 0-based cho Distance MAE
    de.obj_heights = {0.0: 1.65, 1.0: 2.10, 2.0: 3.50, 3.0: 1.75, 4.0: 1.75}

    all_preds, all_gts, all_gt_depths = [], [], []
    total_time = 0.0

    for images, targets in tqdm(val_loader):
        images = [img.to(args.device) for img in images]
        start_time = time.perf_counter()
        outputs = model(images)
        total_time += (time.perf_counter() - start_time)

        for output, target in zip(outputs, targets):
            mask = (output["scores"].cpu().numpy() >= args.score_thresh) & (output["labels"].cpu().numpy() >= _BG_OFFSET)
            all_preds.append({
                "boxes": output["boxes"].cpu().numpy()[mask],
                "scores": output["scores"].cpu().numpy()[mask],
                "classes": (output["labels"].cpu().numpy()[mask] - _BG_OFFSET).astype(int)
            })
            all_gts.append({
                "boxes": target["boxes"].cpu().numpy(),
                "classes": (target["labels"].cpu().numpy() - _BG_OFFSET).astype(int)
            })

    for sid in val_ids:
        _, depths = parse_kitti_label(str(Path(args.data_root) / "training" / "label_2" / f"{sid}.txt"))
        all_gt_depths.append(depths)

    results = compute_metrics(all_preds, all_gts, NUM_EVAL_CLASSES, CLASS_NAMES, args.iou_thresh, de, all_gt_depths)
    
    print("\n" + "=" * 55)
    print("  FASTER R-CNN — KẾT QUẢ ĐÁNH GIÁ")
    print("=" * 55)
    print(f"  mAP  (conf={args.score_thresh:.2f}) : {results['mAP']:.4f}")
    print(f"  mIoU                  : {results['mIoU']:.4f}")
    dist_mae = results['distance_mae']
    dist_str = f"{dist_mae:.2f}" if dist_mae is not None else "N/A"
    print(f"  Distance MAE          : {dist_str} m")
    
    avg_latency = total_time / len(val_dataset)
    fps = 1.0 / avg_latency if avg_latency > 0 else 0.0
    print(f"  Avg Latency           : {avg_latency * 1000:.2f} ms/frame")
    print(f"  FPS                   : {fps:.2f}")

if __name__ == "__main__": run_evaluation()
