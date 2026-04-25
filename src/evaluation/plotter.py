"""
Plotting utilities for CenterNet training and grid-search results.

Functions
---------
plot_training_curves(history, config_name, save_dir)
    Plot train/val loss curves for a single run.

plot_grid_search_comparison(all_histories, config_names, save_dir)
    Side-by-side loss curves for all grid-search configs.

plot_metric_comparison(metric_results, save_dir)
    Bar chart comparing mAP, mIoU, Distance MAE across configs.

plot_per_class_ap(metric_results, save_dir)
    Grouped bar chart of per-class AP for each config.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')           # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── colour palette ──────────────────────────────────────────────────────────
_PALETTE = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2',
            '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']

_GRID_STYLE = dict(linestyle='--', linewidth=0.6, alpha=0.5)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ── 1. Single-run training curves ───────────────────────────────────────────

def plot_training_curves(history: dict, config_name: str, save_dir: str):
    """
    Plot loss curves for one training run.

    Args:
        history     : dict from train_one_config(), keys include
                      'train_loss', 'val_loss', 'val_map', 'val_miou'
        config_name : human-readable label (e.g. 'Config_A')
        save_dir    : directory where the figure is saved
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


# ── 2. Multi-config loss comparison ─────────────────────────────────────────

def plot_grid_search_comparison(all_histories: list, config_names: list,
                                save_dir: str):
    """
    Overlay train and val loss curves for all grid-search configs.

    Args:
        all_histories : list of history dicts (one per config)
        config_names  : list of config labels (same order)
        save_dir      : output directory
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


# ── 3. Metric bar-chart comparison ──────────────────────────────────────────

def plot_metric_comparison(metric_results: dict, save_dir: str):
    """
    Bar chart comparing mAP, mIoU, and Distance MAE across configs.

    Args:
        metric_results : dict  {config_name: {'mAP': …, 'mIoU': …, 'distance_mae': …}}
        save_dir       : output directory
    """
    _ensure_dir(save_dir)

    configs   = list(metric_results.keys())
    maps      = [metric_results[c]['mAP']          for c in configs]
    mious     = [metric_results[c]['mIoU']         for c in configs]
    dist_maes = [metric_results[c].get('distance_mae') or 0.0 for c in configs]

    x    = np.arange(len(configs))
    w    = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Grid Search — Validation Metric Comparison',
                 fontsize=13, fontweight='bold')

    # ── mAP ──
    axes[0].bar(x, maps, width=0.55,
                color=[_PALETTE[i % len(_PALETTE)] for i in range(len(configs))],
                edgecolor='white', linewidth=0.8)
    axes[0].set_title('mAP (↑ better)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=15, ha='right')
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    axes[0].grid(axis='y', **_GRID_STYLE)
    for xi, v in zip(x, maps):
        axes[0].text(xi, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    # ── mIoU ──
    axes[1].bar(x, mious, width=0.55,
                color=[_PALETTE[i % len(_PALETTE)] for i in range(len(configs))],
                edgecolor='white', linewidth=0.8)
    axes[1].set_title('mIoU (↑ better)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=15, ha='right')
    axes[1].set_ylim(0, 1)
    axes[1].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    axes[1].grid(axis='y', **_GRID_STYLE)
    for xi, v in zip(x, mious):
        axes[1].text(xi, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    # ── Distance MAE ──
    axes[2].bar(x, dist_maes, width=0.55,
                color=[_PALETTE[i % len(_PALETTE)] for i in range(len(configs))],
                edgecolor='white', linewidth=0.8)
    axes[2].set_title('Distance MAE (↓ better, metres)')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(configs, rotation=15, ha='right')
    axes[2].grid(axis='y', **_GRID_STYLE)
    for xi, v in zip(x, dist_maes):
        axes[2].text(xi, v + 0.02, f'{v:.2f}m', ha='center', fontsize=9)

    fig.tight_layout()
    save_path = os.path.join(save_dir, 'metric_comparison.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[Plotter] Saved → {save_path}')
    return save_path


# ── 4. Per-class AP grouped bar chart ───────────────────────────────────────

def plot_per_class_ap(metric_results: dict, save_dir: str):
    """
    Grouped bar chart of per-class AP for each config.

    Args:
        metric_results : dict  {config_name: {'per_class_AP': {cls: AP, …}, …}}
        save_dir       : output directory
    """
    _ensure_dir(save_dir)

    configs    = list(metric_results.keys())
    # Collect class names (order is consistent)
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


# ── 5. Convenience: plot everything from a grid-search run ──────────────────

def plot_all(all_histories: list, config_names: list,
             metric_results: dict, save_dir: str):
    """
    Convenience wrapper — call all four plot functions in one shot.

    Args:
        all_histories  : list of history dicts
        config_names   : list of config labels
        metric_results : dict {config_name: metrics}
        save_dir       : output directory

    Returns:
        list of saved file paths
    """
    paths = []
    for hist, name in zip(all_histories, config_names):
        paths.append(plot_training_curves(hist, name, save_dir))
    paths.append(plot_grid_search_comparison(all_histories, config_names, save_dir))
    paths.append(plot_metric_comparison(metric_results, save_dir))
    paths.append(plot_per_class_ap(metric_results, save_dir))
    return paths
