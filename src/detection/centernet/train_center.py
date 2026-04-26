"""
CenterNet training script with:
  - Random 80/20 train/val split of the training folder
  - Grid search over 3 configs
  - Validation with mAP, mIoU, and Distance MAE
  - Plots via src.evaluation.plotter

Grid search configs
-------------------
Config A — Balanced baseline
    lr=1.25e-4, batch=4, focal_w=1.0, wh_w=0.1, reg_w=1.0

Config B — Detection-focused (higher heatmap weight, larger batch)
    lr=2e-4, batch=8, focal_w=2.0, wh_w=0.1, reg_w=0.5

Config C — Regression-focused (lower lr, heavier size/offset penalty)
    lr=5e-5, batch=4, focal_w=1.0, wh_w=0.5, reg_w=2.0

Rationale
---------
A gives a solid, stable baseline.
B pushes the heatmap quality so the model detects more objects (better mAP/IoU).
C shifts weight toward wh/reg so the predicted box dimensions are accurate,
  which directly improves the monocular Distance MAE.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import sys

# ── Make project root importable regardless of how the script is launched ──
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import random
import json
import glob
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

# ── local imports ────────────────────────────────────────────────────────────
from model import get_model
from src.detection.centernet.dataset_preprocess import KittiCenterNetDataset
from src.detection.centernet.centernet_eval import evaluate_centernet_model
from src.evaluation.plotter import plot_all
from config import (
    DATA_DIR, CHECKPOINT_DIR, NUM_CLASSES, NUM_EPOCHS, NUM_WORKERS,
    VAL_INTERVAL, EARLY_STOPPING_PATIENCE, ES_METRIC,
    CLASS_NAMES, CALIB_DIR
)


# ═══════════════════════════════════════════════════════════════════════════
# GRID SEARCH CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════════════════
GRID_CONFIGS = [
    {
        'name':         'Config_A_Balanced',
        'lr':           1.25e-4,
        'batch_size':   4,
        'focal_w':      1.0,
        'wh_w':         0.1,
        'reg_w':        1.0,
        'description':  'Balanced baseline — good starting point for all metrics',
    },
    {
        'name':         'Config_B_DetectionFocused',
        'lr':           2e-4,
        'batch_size':   8,
        'focal_w':      2.0,
        'wh_w':         0.1,
        'reg_w':        0.5,
        'description':  'Higher focal weight + larger lr → better mAP & mIoU',
    },
    {
        'name':         'Config_C_RegressionFocused',
        'lr':           5e-5,
        'batch_size':   4,
        'focal_w':      1.0,
        'wh_w':         0.5,
        'reg_w':        2.0,
        'description':  'Heavier wh/reg weights + low lr → lower Distance MAE',
    },
]


# ═══════════════════════════════════════════════════════════════════════════
# EARLY STOPPING
# ═══════════════════════════════════════════════════════════════════════════
class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=7, metric_name='val_loss', mode='min'):
        self.patience         = patience
        self.metric_name      = metric_name
        self.mode             = mode
        self.best_value       = float('inf') if mode == 'min' else float('-inf')
        self.epochs_no_improve = 0
        self.should_stop      = False
        self.best_epoch       = 0
        self.best_weights     = None

    def step(self, current_value, epoch, model):
        is_improvement = (
            current_value < self.best_value if self.mode == 'min'
            else current_value > self.best_value
        )
        if is_improvement:
            self.best_value        = current_value
            self.epochs_no_improve = 0
            self.best_epoch        = epoch + 1
            self.best_weights      = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
            print(f'    [ES] ✓ Improvement → {self.metric_name} = {current_value:.4f}')
        else:
            self.epochs_no_improve += 1
            print(f'    [ES] No improvement '
                  f'({self.epochs_no_improve}/{self.patience})')
            if self.epochs_no_improve >= self.patience:
                self.should_stop = True
                print(f'    [ES] ✗ Early stopping at epoch {epoch + 1}')

    def restore_best_weights(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            print(f'    [ES] Restored best weights from epoch {self.best_epoch}')


# ═══════════════════════════════════════════════════════════════════════════
# LOSS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════
def focal_loss(pred, gt):
    pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)
    pos_inds     = gt.eq(1).float()
    neg_inds     = gt.lt(1).float()
    neg_weights  = torch.pow(1 - gt, 4)
    pos_loss     = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss     = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
    num_pos      = pos_inds.float().sum()
    if num_pos == 0:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def reg_l1_loss(pred, target, mask):
    mask = mask.expand_as(pred)
    return F.l1_loss(pred * mask, target * mask, reduction='sum') / (mask.sum() + 1e-4)


# ═══════════════════════════════════════════════════════════════════════════
# DATA SPLIT (random 80/20 on the training folder)
# ═══════════════════════════════════════════════════════════════════════════
def build_split_datasets(data_dir, seed=42):
    """
    Load the full KITTI training folder, shuffle, and split 80/20.

    Returns:
        (train_dataset, val_dataset, val_stems)
        val_stems : list of file-stem strings (e.g. '000001') for metric matching
    """
    # Temporarily use split='train' to load ALL files; we override the file list
    full_dataset = KittiCenterNetDataset(root_dir=data_dir, split='train')

    all_files = sorted(
        glob.glob(os.path.join(data_dir, 'image_2', '*.png'))
    )
    random.seed(seed)
    shuffled = all_files[:]
    random.shuffle(shuffled)

    n_train = int(len(shuffled) * 0.8)
    train_files = shuffled[:n_train]
    val_files   = shuffled[n_train:]

    # Build two separate dataset objects with overridden file lists
    train_ds = KittiCenterNetDataset(root_dir=data_dir, split='train')
    train_ds.image_files = train_files

    val_ds = KittiCenterNetDataset(root_dir=data_dir, split='val')
    val_ds.image_files   = val_files

    val_stems = [os.path.splitext(os.path.basename(f))[0] for f in val_files]

    print(f'[Split] Total: {len(all_files)} | '
          f'Train: {len(train_files)} (80%) | '
          f'Val:   {len(val_files)} (20%) | seed={seed}')

    return train_ds, val_ds, val_stems


# ═══════════════════════════════════════════════════════════════════════════
# DATASET WITH img_stem FIELD (needed for Distance MAE)
# ═══════════════════════════════════════════════════════════════════════════
class KittiWithStem(KittiCenterNetDataset):
    """
    Thin wrapper that adds 'img_stem' to each returned dict so that
    eval_metrics can match predictions to label files.
    """
    def __getitem__(self, idx):
        sample      = super().__getitem__(idx)
        img_path    = self.image_files[idx]
        sample['img_stem'] = os.path.splitext(os.path.basename(img_path))[0]
        return sample


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE TRAINING RUN
# ═══════════════════════════════════════════════════════════════════════════
def train_one_config(cfg, train_dataset, val_dataset, label_dir, device,
                     num_epochs=None, val_interval=None,
                     early_stopping_patience=None, es_metric=None):
    """
    Train CenterNet with a single hyper-parameter config.

    Returns:
        (model, history_dict)
    """
    num_epochs            = num_epochs            or NUM_EPOCHS
    val_interval          = val_interval          or VAL_INTERVAL
    early_stopping_patience = early_stopping_patience or EARLY_STOPPING_PATIENCE
    es_metric             = es_metric             or ES_METRIC

    print(f'\n{"=" * 70}')
    print(f'  {cfg["name"]}')
    print(f'  {cfg["description"]}')
    print(f'  lr={cfg["lr"]}  batch={cfg["batch_size"]}  '
          f'focal_w={cfg["focal_w"]}  wh_w={cfg["wh_w"]}  reg_w={cfg["reg_w"]}')
    print(f'{"=" * 70}\n')

    # ── data loaders ────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg['batch_size'],
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # ── model & optimizer ───────────────────────────────────────────────────
    model     = get_model(num_classes=NUM_CLASSES, device=device)
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    es_mode = 'min' if es_metric == 'val_loss' else 'max'
    es = EarlyStopping(
        patience=early_stopping_patience,
        metric_name=es_metric,
        mode=es_mode,
    )

    history = {
        'train_loss': [], 'train_hm_loss': [],
        'train_wh_loss': [], 'train_reg_loss': [],
        'val_loss': [], 'val_map': [], 'val_miou': [],
    }

    best_val_loss = float('inf')
    best_map      = 0.0

    for epoch in range(num_epochs):
        # ── TRAIN ────────────────────────────────────────────────────────────
        model.train()
        e_loss = e_hm = e_wh = e_reg = 0.0

        loop = tqdm(train_loader,
                    desc=f'[{cfg["name"]}] Epoch {epoch+1}/{num_epochs} TRAIN',
                    leave=True)

        for batch in loop:
            imgs     = batch['image'].to(device)
            gt_hm    = batch['hm'].to(device)
            gt_wh    = batch['wh'].to(device)
            gt_reg   = batch['reg'].to(device)
            gt_mask  = batch['reg_mask'].to(device)

            optimizer.zero_grad()
            out = model(imgs)

            hm_l  = focal_loss(out['hm'], gt_hm)
            wh_l  = cfg['wh_w']    * reg_l1_loss(out['wh'],  gt_wh,  gt_mask)
            reg_l = cfg['reg_w']   * reg_l1_loss(out['reg'], gt_reg, gt_mask)
            loss  = cfg['focal_w'] * hm_l + wh_l + reg_l

            loss.backward()
            optimizer.step()

            e_loss += loss.item()
            e_hm   += hm_l.item()
            e_wh   += wh_l.item()
            e_reg  += reg_l.item()
            loop.set_postfix(
                loss=f'{loss.item():.4f}',
                hm=f'{hm_l.item():.4f}',
                wh=f'{wh_l.item():.4f}',
                reg=f'{reg_l.item():.4f}',
            )

        n = len(train_loader)
        history['train_loss'].append(e_loss / n)
        history['train_hm_loss'].append(e_hm / n)
        history['train_wh_loss'].append(e_wh / n)
        history['train_reg_loss'].append(e_reg / n)

        # ── VALIDATION ───────────────────────────────────────────────────────
        should_val = (
            (epoch + 1) % val_interval == 0 or epoch == num_epochs - 1
        )

        if should_val:
            model.eval()
            val_loss_acc = 0.0

            with torch.no_grad():
                for batch in tqdm(val_loader,
                                  desc=f'  VAL Epoch {epoch+1}', leave=False):
                    imgs    = batch['image'].to(device)
                    gt_hm   = batch['hm'].to(device)
                    gt_wh   = batch['wh'].to(device)
                    gt_reg  = batch['reg'].to(device)
                    gt_mask = batch['reg_mask'].to(device)

                    out = model(imgs)
                    hm_l  = focal_loss(out['hm'], gt_hm)
                    wh_l  = cfg['wh_w']    * reg_l1_loss(out['wh'],  gt_wh,  gt_mask)
                    reg_l = cfg['reg_w']   * reg_l1_loss(out['reg'], gt_reg, gt_mask)
                    val_loss_acc += (cfg['focal_w'] * hm_l + wh_l + reg_l).item()

            avg_val_loss = val_loss_acc / len(val_loader)
            scheduler.step(avg_val_loss)

            # Full metric eval (mAP, mIoU, Distance MAE)
            full_metrics = evaluate_centernet_model(
                model, val_loader, label_dir, device,
                calib_dir=CALIB_DIR,
                iou_thresh=0.5, score_thresh=0.3,
            )
            avg_map  = full_metrics['mAP']
            avg_miou = full_metrics['mIoU']
            dist_mae = full_metrics['distance_mae']

            history['val_loss'].append(avg_val_loss)
            history['val_map'].append(avg_map)
            history['val_miou'].append(avg_miou)

            print(f'\n  ── Epoch {epoch+1} ──')
            print(f'     Train Loss : {history["train_loss"][-1]:.4f}')
            print(f'     Val Loss   : {avg_val_loss:.4f}')
            print(f'     mAP        : {avg_map:.4f}')
            print(f'     mIoU       : {avg_miou:.4f}')
            mae_str = f'{dist_mae:.2f} m' if dist_mae is not None else 'N/A'
            print(f'     Dist MAE   : {mae_str}')

            # ── save best checkpoints ────────────────────────────────────────
            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                p = os.path.join(CHECKPOINT_DIR,
                                 f'{cfg["name"]}_best_loss.pth')
                torch.save(model.state_dict(), p)
                print(f'     [✓] Saved best loss → {p}')

            if avg_map > best_map:
                best_map = avg_map
                p = os.path.join(CHECKPOINT_DIR,
                                 f'{cfg["name"]}_best_map.pth')
                torch.save(model.state_dict(), p)
                print(f'     [✓] Saved best mAP  → {p}')

            es_val = {'val_loss': avg_val_loss,
                      'val_map': avg_map,
                      'val_miou': avg_miou}[es_metric]
            es.step(es_val, epoch, model)
            if es.should_stop:
                break
        else:
            print(f'  Epoch {epoch+1}: training only (no validation this epoch)')

        # ── periodic checkpoint ──────────────────────────────────────────────
        if (epoch + 1) % 5 == 0:
            p = os.path.join(CHECKPOINT_DIR,
                             f'{cfg["name"]}_epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), p)

    # ── restore & save best weights ──────────────────────────────────────────
    es.restore_best_weights(model)
    p = os.path.join(CHECKPOINT_DIR, f'{cfg["name"]}_best_weights.pth')
    torch.save(model.state_dict(), p)
    print(f'\n  [✓] Final best weights → {p}')

    return model, history


# ═══════════════════════════════════════════════════════════════════════════
# GRID SEARCH ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def run_grid_search(data_dir=None, num_epochs=None, seed=42,
                    val_interval=None, early_stopping_patience=None,
                    es_metric=None):
    """
    Run the full grid search: train 3 configs, evaluate, compare, plot.

    Args:
        data_dir    : str  path to KITTI training folder (image_2, label_2)
        num_epochs  : int  epochs per config (defaults to config.py value)
        seed        : int  RNG seed for 80/20 split
    """
    data_dir  = data_dir  or DATA_DIR
    label_dir = os.path.join(data_dir, 'label_2')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n[*] Device : {device}')
    print(f'[*] Data   : {data_dir}')

    # ── 80/20 random split ───────────────────────────────────────────────────
    # Discover ALL png files first, then shuffle-split, then build datasets.
    # We pass split='train' just to skip the internal auto-split; we override
    # image_files immediately after so the DataLoader sees the right count.
    all_files = sorted(
        glob.glob(os.path.join(data_dir, 'image_2', '*.png'))
    )
    if len(all_files) == 0:
        raise FileNotFoundError(
            f'[ERROR] No PNG files found in {os.path.join(data_dir, "image_2")}\n'
            f'        Please check that DATA_DIR in config.py points to the '
            f'KITTI training folder that contains image_2/ and label_2/.'
        )

    random.seed(seed)
    shuffled  = all_files[:]
    random.shuffle(shuffled)
    n_train   = int(len(shuffled) * 0.8)
    train_files = shuffled[:n_train]
    val_files   = shuffled[n_train:]

    # Build two dataset objects, then immediately override their file lists
    # BEFORE any DataLoader touches them (DataLoader reads len() at __init__).
    base_train = KittiWithStem(root_dir=data_dir, split='train')
    base_train.image_files = train_files   # override the auto-split list

    base_val = KittiWithStem(root_dir=data_dir, split='train')
    base_val.image_files = val_files       # same here — split='train' avoids
                                           # the constructor cutting the list again

    print(f'[*] Split  : {len(train_files)} train | {len(val_files)} val '
          f'(seed={seed})')

    # ── train each config ────────────────────────────────────────────────────
    all_histories   = []
    all_models      = []
    config_names    = [c['name'] for c in GRID_CONFIGS]
    metric_results  = {}

    for cfg in GRID_CONFIGS:
        model, history = train_one_config(
            cfg         = cfg,
            train_dataset = base_train,
            val_dataset   = base_val,
            label_dir     = label_dir,
            device        = device,
            num_epochs    = num_epochs,
            val_interval  = val_interval,
            early_stopping_patience = early_stopping_patience,
            es_metric     = es_metric,
        )
        all_histories.append(history)
        all_models.append(model)

    # ── final validation evaluation for each config ──────────────────────────
    print('\n\n' + '=' * 70)
    print('  FINAL GRID-SEARCH EVALUATION')
    print('=' * 70)

    # Shared val loader for final eval
    final_val_loader = DataLoader(
        base_val,
        batch_size=4,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    for cfg, model in zip(GRID_CONFIGS, all_models):
        metrics = evaluate_centernet_model(
            model, final_val_loader, label_dir, device,
            iou_thresh=0.5, score_thresh=0.3,
        )
        metric_results[cfg['name']] = metrics

        print(f'\n  ── {cfg["name"]} ──')
        print(f'     mAP          : {metrics["mAP"]:.4f}')
        for cls, ap in metrics['per_class_AP'].items():
            print(f'       {cls:<12}: {ap:.4f}')
        print(f'     mIoU         : {metrics["mIoU"]:.4f}')
        mae = metrics['distance_mae']
        print(f'     Distance MAE : {f"{mae:.2f} m" if mae is not None else "N/A"}')

    # ── pick the winner ──────────────────────────────────────────────────────
    best_cfg = max(
        metric_results,
        key=lambda k: (
            metric_results[k]['mAP']
            + metric_results[k]['mIoU']
            - (metric_results[k]['distance_mae'] or 100) / 100
        )
    )
    print(f'\n[★] Best overall config: {best_cfg}')

    # Save best weights as canonical checkpoint
    best_idx   = config_names.index(best_cfg)
    best_model = all_models[best_idx]
    best_path  = os.path.join(CHECKPOINT_DIR, 'centernet_best_weights.pth')
    torch.save(best_model.state_dict(), best_path)
    print(f'[✓] Saved best overall model → {best_path}')

    # ── save history & metrics to JSON ──────────────────────────────────────
    ts          = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = os.path.join(CHECKPOINT_DIR, f'grid_search_{ts}')
    os.makedirs(results_dir, exist_ok=True)

    for cfg, hist in zip(GRID_CONFIGS, all_histories):
        hist_path = os.path.join(results_dir, f'{cfg["name"]}_history.json')
        with open(hist_path, 'w') as f:
            json.dump(hist, f, indent=2)

    metrics_path = os.path.join(results_dir, 'metric_results.json')
    with open(metrics_path, 'w') as f:
        json.dump(metric_results, f, indent=2)
    print(f'[✓] Results saved → {results_dir}')

    # ── plots ────────────────────────────────────────────────────────────────
    plot_dir = os.path.join(results_dir, 'plots')
    plot_all(all_histories, config_names, metric_results, plot_dir)
    print(f'[✓] Plots saved   → {plot_dir}')

    return all_histories, metric_results


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n' + '=' * 70)
    print('  CENTERNET GRID SEARCH TRAINING')
    print('  Classes: Car, Van, Truck, Pedestrian, Cyclist')
    print('  Split  : random 80% train / 20% val')
    print('  Configs: 3 (Balanced, Detection-focused, Regression-focused)')
    print('=' * 70)

    run_grid_search(
        data_dir              = DATA_DIR,
        num_epochs            = NUM_EPOCHS,
        seed                  = 42,
        val_interval          = VAL_INTERVAL,
        early_stopping_patience = EARLY_STOPPING_PATIENCE,
        es_metric             = ES_METRIC,
    )