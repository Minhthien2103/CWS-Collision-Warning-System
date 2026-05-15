"""
YOLO-specific plotting utilities.
"""

import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── 0. General Config ───────────────────────────────────────────────────────

_PALETTE = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2',
            '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']

_GRID_STYLE = dict(linestyle='--', linewidth=0.6, alpha=0.5)

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ── 1. Base Plotting Functions ──────────────────────────────────────────────

def plot_training_curves(history: dict, config_name: str, save_dir: str):
    """
    Plot train/val loss, mAP, and mIoU curves for one training run.
    """
    _ensure_dir(save_dir)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(f'Training Curves — {config_name}', fontsize=13, fontweight='bold')

    # ── Loss ──
    ax = axes[0]
    epochs = list(range(1, len(history['train_loss']) + 1))
    ax.plot(epochs, history['train_loss'], label='Train Loss',
            color=_PALETTE[0], linewidth=1.8)
    if history.get('val_loss'):
        val_ep = list(range(1, len(history['val_loss']) + 1))
        ax.plot(val_ep, history['val_loss'], label='Val Loss',
                color=_PALETTE[1], linewidth=1.8, linestyle='--')
    ax.set_title('Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(**_GRID_STYLE)

    # ── mAP ──
    ax = axes[1]
    if history.get('val_map'):
        val_ep = list(range(1, len(history['val_map']) + 1))
        ax.plot(val_ep, history['val_map'], color=_PALETTE[2], linewidth=1.8)
    ax.set_title('Validation mAP')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('mAP')
    ax.set_ylim(0, 1)
    ax.grid(**_GRID_STYLE)

    # ── mIoU ──
    ax = axes[2]
    if history.get('val_miou'):
        val_ep = list(range(1, len(history['val_miou']) + 1))
        ax.plot(val_ep, history['val_miou'], color=_PALETTE[4], linewidth=1.8)
    ax.set_title('Validation mIoU')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('mIoU')
    ax.set_ylim(0, 1)
    ax.grid(**_GRID_STYLE)

    fig.tight_layout()
    save_path = os.path.join(save_dir, f'training_curves_{config_name}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[Plotter] Saved → {save_path}')
    return save_path


def plot_grid_search_comparison(all_histories: list, config_names: list, save_dir: str):
    """
    Overlay train and val loss curves for all grid-search configs.
    """
    _ensure_dir(save_dir)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Grid Search — Loss Comparison', fontsize=13, fontweight='bold')

    for i, (hist, name) in enumerate(zip(all_histories, config_names)):
        col = _PALETTE[i % len(_PALETTE)]
        train_ep = list(range(1, len(hist['train_loss']) + 1))
        axes[0].plot(train_ep, hist['train_loss'], label=name,
                     color=col, linewidth=1.8)

        if hist.get('val_loss'):
            val_ep = list(range(1, len(hist['val_loss']) + 1))
            axes[1].plot(val_ep, hist['val_loss'], label=name,
                         color=col, linewidth=1.8, linestyle='--')

    for ax, title in zip(axes, ['Train Loss', 'Validation Loss']):
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(**_GRID_STYLE)

    fig.tight_layout()
    save_path = os.path.join(save_dir, 'grid_search_loss_comparison.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[Plotter] Saved → {save_path}')
    return save_path


def plot_per_class_ap(metric_results: dict, save_dir: str):
    """
    Grouped bar chart of per-class AP for each config.
    """
    _ensure_dir(save_dir)

    configs    = list(metric_results.keys())
    cls_names  = list(next(iter(metric_results.values()))['per_class_AP'].keys())
    n_configs  = len(configs)
    n_cls      = len(cls_names)

    x  = np.arange(n_cls)
    w  = 0.8 / n_configs

    fig, ax = plt.subplots(figsize=(max(10, n_cls * 1.8), 5))
    ax.set_title('Per-Class Average Precision by Config', fontsize=13,
                 fontweight='bold')

    for i, (cfg, color) in enumerate(zip(configs, _PALETTE)):
        ap_vals = [metric_results[cfg]['per_class_AP'].get(c, 0.0)
                   for c in cls_names]
        offset = (i - n_configs / 2 + 0.5) * w
        bars = ax.bar(x + offset, ap_vals, width=w, label=cfg,
                      color=color, edgecolor='white', linewidth=0.8)
        for bar, v in zip(bars, ap_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(cls_names, fontsize=10)
    ax.set_ylim(0, 1.10)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    ax.set_ylabel('Average Precision')
    ax.legend(title='Config', loc='upper right')
    ax.grid(axis='y', **_GRID_STYLE)

    fig.tight_layout()
    save_path = os.path.join(save_dir, 'per_class_ap_comparison.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[Plotter] Saved → {save_path}')
    return save_path


# ── 2. YOLO-Specific Metrics ────────────────────────────────────────────────

def plot_metric_comparison(metric_results: dict, save_dir) -> list[str]:
    """
    Create individual bar charts for mAP, mIoU, Distance MAE, and Latency.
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


def plot_overall_score(metric_results: dict, save_dir) -> str:
    """
    Bar chart for composite score: mAP + mIoU - MAE/100 - latency/1000.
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


def plot_all_yolo(metric_results: dict, save_dir) -> list[str]:
    """
    Generate all YOLO-specific plots and save a manifest JSON.
    """
    paths: list[str] = []

    # ── Metric bar charts ──
    paths.extend(plot_metric_comparison(metric_results, save_dir))

    # ── Per-class AP ──
    per_class_path = plot_per_class_ap(metric_results, save_dir)
    if per_class_path:
        paths.append(per_class_path)

    # ── Overall score ──
    paths.append(plot_overall_score(metric_results, save_dir))

    # ── Manifest JSON ──
    manifest_path = str(Path(save_dir) / "plot_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(paths, f, indent=2)
    paths.append(manifest_path)
    print(f"[Plotter] Manifest → {manifest_path}")

    return paths