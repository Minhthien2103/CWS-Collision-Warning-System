"""
YOLO-specific plotting utilities.

Dùng lại từ plotter.py:
    - plot_per_class_ap()        : grouped bar chart per-class AP (dùng trực tiếp)
    - plot_training_curves()     : loss/mAP/mIoU curves (dùng trực tiếp nếu cần)
    - plot_grid_search_comparison() : so sánh loss curves (dùng trực tiếp nếu cần)
    - _PALETTE, _GRID_STYLE, _ensure_dir : style chung cho consistency

Thêm riêng cho YOLO (không có trong plotter.py):
    - plot_metric_comparison()   : tạo file riêng từng metric (mAP, mIoU,
                                   distance_mae, latency_ms) thay vì 1 figure chung
    - plot_overall_score()       : composite score tổng hợp
    - plot_all_yolo()            : convenience wrapper + lưu manifest JSON
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Tái dùng từ plotter ─────────────────────────────────────────────────────
from src.evaluation.plotter import (
    plot_per_class_ap,           # dùng trực tiếp, không viết lại
    plot_training_curves,        # re-export để caller chỉ cần import file này
    plot_grid_search_comparison, # re-export
    _PALETTE,
    _GRID_STYLE,
    _ensure_dir,
)


# ---------------------------------------------------------------------------
# 1. Metric comparison — mỗi metric 1 file riêng (+ latency so với plotter)
# ---------------------------------------------------------------------------

def plot_metric_comparison(metric_results: dict, save_dir) -> list[str]:
    """
    Tạo 4 bar chart riêng biệt: mAP, mIoU, Distance MAE, Latency.

    Khác plotter.plot_metric_comparison():
        - plotter gộp mAP + mIoU + distance_mae vào 1 figure (3 subplots).
        - Hàm này tạo file PNG riêng cho từng metric → tiện nhúng vào report.
        - Thêm latency_ms (không có trong plotter).

    Args:
        metric_results : dict  {config_name: {metric_key: value, ...}}
        save_dir       : thư mục lưu ảnh

    Returns:
        list đường dẫn các file đã lưu
    """
    _ensure_dir(save_dir)
    save_dir = Path(save_dir)
    configs = list(metric_results.keys())
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(configs))]

    metric_specs = [
        ("mAP",          "mAP (↑ better)",                  "map_comparison.png",          "{:.3f}"),
        ("mIoU",         "mIoU (↑ better)",                 "miou_comparison.png",         "{:.3f}"),
        ("distance_mae", "Distance MAE, metres (↓ better)", "distance_mae_comparison.png", "{:.2f}"),
        ("latency_ms",   "Latency, ms/image (↓ better)",   "latency_comparison.png",      "{:.2f}"),
    ]

    paths = []
    for key, title, filename, fmt in metric_specs:
        values = [metric_results[c].get(key) or 0.0 for c in configs]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(configs))
        bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.8)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=15, ha="right")
        ax.grid(axis="y", **_GRID_STYLE)

        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9,
            )

        fig.tight_layout()
        out = save_dir / filename
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Plotter] Saved → {out}")
        paths.append(str(out))

    return paths


# ---------------------------------------------------------------------------
# 2. Overall score — composite metric, không có trong plotter.py
# ---------------------------------------------------------------------------

def plot_overall_score(metric_results: dict, save_dir) -> str:
    """
    Bar chart điểm tổng hợp = mAP + mIoU - MAE/100 - latency/1000.

    Hàm này chỉ có ở YOLO evaluation vì kết hợp cả latency benchmark.

    Args:
        metric_results : dict  {config_name: {metric_key: value, ...}}
        save_dir       : thư mục lưu ảnh

    Returns:
        đường dẫn file đã lưu
    """
    _ensure_dir(save_dir)
    save_dir = Path(save_dir)
    configs = list(metric_results.keys())
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(configs))]

    scores = []
    for cfg in configs:
        m = metric_results[cfg]
        dist = m.get("distance_mae")
        latency = m.get("latency_ms")
        score = (
            float(m.get("mAP", 0.0))
            + float(m.get("mIoU", 0.0))
            - ((float(dist) if dist is not None else 100.0) / 100.0)
            - ((float(latency) if latency is not None else 100.0) / 1000.0)
        )
        scores.append(score)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(configs))
    bars = ax.bar(x, scores, color=colors, edgecolor="white", linewidth=0.8)

    ax.set_title("Overall Score by YOLO Config\n(mAP + mIoU − MAE/100 − latency/1000)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right")
    ax.grid(axis="y", **_GRID_STYLE)

    for bar, v in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    out = save_dir / "overall_score_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plotter] Saved → {out}")
    return str(out)


# ---------------------------------------------------------------------------
# 3. Convenience wrapper — plot tất cả + lưu manifest JSON
# ---------------------------------------------------------------------------

def plot_all_yolo(metric_results: dict, save_dir) -> list[str]:
    """
    Gọi toàn bộ plot functions và lưu manifest JSON.

    Thứ tự:
        1. plot_metric_comparison()   (YOLO-specific: per-metric files + latency)
        2. plot_per_class_ap()        (tái dùng từ plotter — nhất quán style)
        3. plot_overall_score()       (YOLO-specific: composite score)

    Nếu cần plot training curves / grid search loss, dùng trực tiếp:
        from src.evaluation.plot_yolo_results import plot_training_curves
        from src.evaluation.plot_yolo_results import plot_grid_search_comparison

    Args:
        metric_results : dict  {config_name: metrics_dict}
        save_dir       : thư mục lưu toàn bộ ảnh

    Returns:
        list đường dẫn tất cả file đã lưu (bao gồm manifest)
    """
    paths: list[str] = []

    # ── Metric bar charts (YOLO-specific) ──
    paths.extend(plot_metric_comparison(metric_results, save_dir))

    # ── Per-class AP (tái dùng plotter — style nhất quán) ──
    per_class_path = plot_per_class_ap(metric_results, save_dir)
    if per_class_path:
        paths.append(per_class_path)

    # ── Overall score (YOLO-specific) ──
    paths.append(plot_overall_score(metric_results, save_dir))

    # ── Manifest JSON ──
    manifest_path = str(Path(save_dir) / "plot_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(paths, f, indent=2)
    paths.append(manifest_path)
    print(f"[Plotter] Manifest → {manifest_path}")

    return paths