from pathlib import Path
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_metric_comparison(metric_results: dict, save_dir):
    _ensure_dir(save_dir)
    save_dir = Path(save_dir)

    configs = list(metric_results.keys())

    metric_specs = [
        ("mAP", "mAP (↑ better)", "map_comparison.png"),
        ("mIoU", "mIoU (↑ better)", "miou_comparison.png"),
        ("distance_mae", "Distance MAE, metres (↓ better)", "distance_mae_comparison.png"),
        ("latency_ms", "Latency, ms/image (↓ better)", "latency_comparison.png"),
    ]

    paths = []
    for key, title, filename in metric_specs:
        values = [metric_results[c].get(key) or 0.0 for c in configs]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(configs))
        bars = ax.bar(x, values)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=15, ha="right")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)

        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{v:.3f}" if key not in ("distance_mae", "latency_ms") else f"{v:.2f}",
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


def plot_per_class_ap(metric_results: dict, save_dir):
    _ensure_dir(save_dir)
    save_dir = Path(save_dir)

    configs = list(metric_results.keys())
    first = next(iter(metric_results.values()))
    class_names = list(first.get("per_class_AP", {}).keys())

    if not class_names:
        return None

    x = np.arange(len(class_names))
    width = 0.8 / max(len(configs), 1)

    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 1.5), 5))

    for i, cfg in enumerate(configs):
        vals = [metric_results[cfg].get("per_class_AP", {}).get(cls, 0.0) for cls in class_names]
        offset = (i - len(configs) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width=width, label=cfg)

    ax.set_title("Per-class AP by YOLO config")
    ax.set_ylabel("AP")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)

    fig.tight_layout()
    out = save_dir / "per_class_ap_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plotter] Saved → {out}")
    return str(out)


def plot_overall_score(metric_results: dict, save_dir):
    _ensure_dir(save_dir)
    save_dir = Path(save_dir)

    configs = list(metric_results.keys())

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
    bars = ax.bar(x, scores)

    ax.set_title("Overall score by YOLO config")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)

    for bar, v in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.3f}", ha="center", va="bottom")

    fig.tight_layout()
    out = save_dir / "overall_score_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plotter] Saved → {out}")
    return str(out)


def plot_all_yolo(metric_results: dict, save_dir):
    paths = []
    paths.extend(plot_metric_comparison(metric_results, save_dir))
    p = plot_per_class_ap(metric_results, save_dir)
    if p:
        paths.append(p)
    paths.append(plot_overall_score(metric_results, save_dir))

    with open(Path(save_dir) / "plot_manifest.json", "w", encoding="utf-8") as f:
        json.dump(paths, f, indent=2)

    return paths
