import json
import sys
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

# Bootstrap project root before local imports
_PROJECT_ROOT_BOOTSTRAP = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT_BOOTSTRAP) not in sys.path:
    sys.path.append(str(_PROJECT_ROOT_BOOTSTRAP))

from src.detection.yolo.constants import (
    CHECKPOINT_DIR,
    DEFAULT_YOLO_BEST_PATH,
    PROJECT_ROOT,
)
from src.detection.yolo.utils import read_user_config
from src.detection.yolo.prepare_kitti_data import get_kitti_train_config
from src.detection.yolo.evaluate_model import evaluate_yolo_model, measure_latency
from src.detection.yolo.plot_yolo_results import plot_all_yolo

# ── Import plotter để vẽ training curves trong lúc train ───────────────────
from src.evaluation.plotter import (
    plot_training_curves,
    plot_grid_search_comparison,
)


YOLO_GRID_CONFIGS = [
    {
       "name": "Config_A_Balanced",
       "description": "Baseline cân bằng tốc độ và độ chính xác",
       "imgsz": 640,
       "batch": 16,
       "lr0": 0.01,
       "optimizer": "SGD",
    },
    {
        "name": "Config_B_HighResolution",
        "description": "Tăng kích thước ảnh để cải thiện vật thể xa/nhỏ",
        "imgsz": 960,
        "batch": 8,
        "lr0": 0.005,
        "optimizer": "AdamW",
    },
    {
        "name": "Config_C_AugmentationFocused",
        "description": "Tăng robustness với augmentation màu, giảm geometric augmentation",
        "imgsz": 640,
        "batch": 16,
        "lr0": 0.005,
        "optimizer": "AdamW",
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "hsv_h": 0.1,
        "hsv_s": 0.8,
        "hsv_v": 0.8,
    },
]


def _optional_kwargs(cfg, keys):
    return {k: cfg[k] for k in keys if k in cfg}

def parse_ultralytics_history(run_dir: Path) -> dict:
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        print(f"[Plotter] results.csv not found at {csv_path}, skipping curve plot.")
        return {}

    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip() 

        history = {}

        # ── Train loss = tổng 3 thành phần ──
        train_cols = [c for c in ["train/box_loss", "train/cls_loss", "train/dfl_loss"] if c in df.columns]
        if train_cols:
            history["train_loss"] = df[train_cols].sum(axis=1).tolist()

        # ── Val loss = tổng 3 thành phần ──
        val_loss_cols = [c for c in ["val/box_loss", "val/cls_loss", "val/dfl_loss"] if c in df.columns]
        if val_loss_cols:
            history["val_loss"] = df[val_loss_cols].sum(axis=1).tolist()

        # ── Val mAP@50 ──
        map_col = next((c for c in df.columns if "mAP50" in c and "95" not in c), None)
        if map_col:
            history["val_map"] = df[map_col].tolist()

        # val_miou không có trong YOLO training CSV — plotter xử lý gracefully nếu thiếu key

        return history

    except Exception as e:
        print(f"[Plotter] Error parsing results.csv: {e}")
        return {}

# ---------------------------------------------------------------------------
# Parse Ultralytics results.csv → history dict cho plotter
# ---------------------------------------------------------------------------

def parse_ultralytics_history(run_dir: Path) -> dict:
    """
    Đọc results.csv do Ultralytics tự sinh ra trong run_dir,
    chuyển sang format history mà plotter.plot_training_curves() cần.

    Ultralytics CSV columns (ví dụ):
        epoch | train/box_loss | train/cls_loss | train/dfl_loss
              | val/box_loss   | val/cls_loss   | val/dfl_loss
              | metrics/mAP50(B) | metrics/mAP50-95(B) | ...

    Mapping sang history:
        train_loss : box + cls + dfl loss trên train set
        val_loss   : box + cls + dfl loss trên val set
        val_map    : metrics/mAP50(B)
        val_miou   : không có trong YOLO training → bỏ trống
                     (mIoU chỉ tính được qua evaluate_model.py custom)

    Returns:
        dict với keys: train_loss, val_loss, val_map
        Trả về dict rỗng nếu file không tồn tại hoặc lỗi parse.
    """
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        print(f"[Plotter] results.csv not found at {csv_path}, skipping curve plot.")
        return {}

    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()  # Ultralytics hay có khoảng trắng

        history = {}

        # ── Train loss = tổng 3 thành phần ──
        train_cols = [c for c in ["train/box_loss", "train/cls_loss", "train/dfl_loss"] if c in df.columns]
        if train_cols:
            history["train_loss"] = df[train_cols].sum(axis=1).tolist()

        # ── Val loss = tổng 3 thành phần ──
        val_loss_cols = [c for c in ["val/box_loss", "val/cls_loss", "val/dfl_loss"] if c in df.columns]
        if val_loss_cols:
            history["val_loss"] = df[val_loss_cols].sum(axis=1).tolist()

        # ── Val mAP@50 ──
        map_col = next((c for c in df.columns if "mAP50" in c and "95" not in c), None)
        if map_col:
            history["val_map"] = df[map_col].tolist()

        # val_miou không có trong YOLO training CSV — plotter xử lý gracefully nếu thiếu key

        return history

    except Exception as e:
        print(f"[Plotter] Error parsing results.csv: {e}")
        return {}


# ---------------------------------------------------------------------------
# Train một config, plot ngay sau khi xong
# ---------------------------------------------------------------------------

def train_one_config(cfg, user_config, data_yaml: Path, results_root: Path, plot_dir: Path):
    """
    Train một YOLO config, sau đó:
        1. Plot training curves ngay (loss + mAP theo epoch)
        2. Trả về (best_pt, run_dir, history) để dùng cho grid search comparison
    """
    print("\n" + "=" * 70)
    print(f"  {cfg['name']}")
    print(f"  {cfg['description']}")
    print(
        f"  weights={user_config.model_weights} | imgsz={cfg['imgsz']} | "
        f"batch={cfg['batch']} | lr0={cfg['lr0']} | optimizer={cfg['optimizer']}"
    )
    print("=" * 70)

    model = YOLO(user_config.model_weights)

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=user_config.n_epochs,
        patience=user_config.patience,
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        optimizer=cfg["optimizer"],
        project=str(results_root),
        name=cfg["name"],
        exist_ok=True,
        device=user_config.device,
        plots=True,
        save=True,
        save_period=2,
        val=True,
        seed=user_config.seed,
    )
    train_kwargs.update(_optional_kwargs(cfg, ["degrees", "translate", "scale", "hsv_h", "hsv_s", "hsv_v"]))

    results = model.train(**train_kwargs)
    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"

    if not best_pt.exists():
        raise FileNotFoundError(f"Ultralytics best checkpoint not found: {best_pt}")

    # ── Parse history từ results.csv và plot training curves ngay ──────────
    history = parse_ultralytics_history(run_dir)
    if history:
        plot_training_curves(
            history=history,
            config_name=cfg["name"],
            save_dir=str(plot_dir),
        )
        print(f"[Plotter] Training curves saved → {plot_dir}")
    else:
        print(f"[Plotter] No history to plot for {cfg['name']}")

    return best_pt, run_dir, history


# ---------------------------------------------------------------------------
# Overall score helper
# ---------------------------------------------------------------------------

def _overall_score(metrics: dict) -> float:
    dist = metrics.get("distance_mae")
    latency = metrics.get("latency_ms")

    return (
        float(metrics.get("mAP", 0.0))
        + float(metrics.get("mIoU", 0.0))
        - ((float(dist) if dist is not None else 100.0) / 100.0)
        - ((float(latency) if latency is not None else 100.0) / 1000.0)
    )


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def run_grid_search():
    user_config = read_user_config()

    kitti_config = get_kitti_train_config()
    data_yaml = kitti_config.processed_yolo_config_file_path
    val_images_dir = kitti_config.processed_yolo_valid_path / "images"
    raw_label_dir = kitti_config.raw_labels_path
    calib_dir = kitti_config.raw_calib_path

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Config not found: {data_yaml}. Run prepare_kitti_data.py first."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_root = user_config.experiment_path / f"yolo_grid_search_{timestamp}"
    results_root.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Tạo plot_dir sớm để từng config lưu vào ngay sau khi train xong
    plot_dir = results_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    metric_results = {}
    best_paths = {}
    all_histories = []    # để plot grid search comparison cuối cùng
    config_names = []     # tương ứng với all_histories

    for cfg in YOLO_GRID_CONFIGS:

        # ── Train + plot training curves ngay sau khi xong ─────────────────
        best_pt, run_dir, history = train_one_config(
            cfg=cfg,
            user_config=user_config,
            data_yaml=data_yaml,
            results_root=results_root,
            plot_dir=plot_dir,
        )

        if history:
            all_histories.append(history)
            config_names.append(cfg["name"])

        # ── Evaluate ────────────────────────────────────────────────────────
        metrics = evaluate_yolo_model(
            model_path=best_pt,
            data_yaml=data_yaml,
            val_images_dir=val_images_dir,
            raw_label_dir=raw_label_dir,
            calib_dir=calib_dir,
            conf_thresh=user_config.conf_thresh,
            iou_thresh=user_config.iou_thresh,
            imgsz=cfg["imgsz"],
            device=user_config.device,
            save_json_path=run_dir / "custom_metrics.json",
        )

        latency = measure_latency(
            model_path=best_pt,
            val_images_dir=val_images_dir,
            imgsz=cfg["imgsz"],
            device=user_config.device,
            conf_thresh=user_config.conf_thresh,
        )

        metric_results[cfg["name"]] = {
            **metrics,
            **latency,
            "best_pt": str(best_pt),
            "run_dir": str(run_dir),
            "imgsz": cfg["imgsz"],
            "batch": cfg["batch"],
            "lr0": cfg["lr0"],
            "optimizer": cfg["optimizer"],
            "description": cfg["description"],
            "overall_score": None,
        }
        metric_results[cfg["name"]]["overall_score"] = _overall_score(metric_results[cfg["name"]])
        best_paths[cfg["name"]] = best_pt

        print(f"\n── {cfg['name']} final metrics ──")
        print(f"mAP          : {metric_results[cfg['name']]['mAP']:.4f}")
        print(f"mIoU         : {metric_results[cfg['name']]['mIoU']:.4f}")
        mae = metric_results[cfg["name"]].get("distance_mae")
        print(f"Distance MAE : {mae:.2f} m" if mae is not None else "Distance MAE : N/A")
        print(f"Latency      : {metric_results[cfg['name']]['latency_ms']:.2f} ms/img")
        print(f"Overall score: {metric_results[cfg['name']]['overall_score']:.4f}")

    # ── Chọn best config ────────────────────────────────────────────────────
    best_cfg = max(metric_results, key=lambda k: metric_results[k]["overall_score"])
    canonical_path = DEFAULT_YOLO_BEST_PATH
    shutil.copy2(best_paths[best_cfg], canonical_path)

    # ── Lưu JSON ────────────────────────────────────────────────────────────
    metrics_path = results_root / "metric_results.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metric_results, f, indent=2)

    best_summary = {
        "best_config": best_cfg,
        "best_checkpoint": str(canonical_path),
        "source_checkpoint": str(best_paths[best_cfg]),
        "metrics": metric_results[best_cfg],
    }
    with open(results_root / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_summary, f, indent=2)

    # ── Plot sau khi tất cả config xong ─────────────────────────────────────
    # Grid search loss comparison (plotter) — cần đủ history của tất cả config
    if len(all_histories) > 1:
        plot_grid_search_comparison(
            all_histories=all_histories,
            config_names=config_names,
            save_dir=str(plot_dir),
        )

    # Bar charts so sánh metrics cuối + overall score (plot_yolo_results)
    plot_all_yolo(metric_results, plot_dir)

    print("\n" + "=" * 70)
    print(f"[★] Best YOLO config : {best_cfg}")
    print(f"[✓] Copied best checkpoint → {canonical_path}")
    print(f"[✓] Metrics saved          → {metrics_path}")
    print(f"[✓] Plots saved            → {plot_dir}")
    print("=" * 70)

    return metric_results


if __name__ == "__main__":
    run_grid_search()